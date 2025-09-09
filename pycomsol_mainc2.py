import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from scipy.interpolate import griddata, LinearNDInterpolator
from scipy import linalg
import multiprocessing as mp
from multiprocessing import Pool
import os
from tqdm import tqdm
import warnings
import mph


warnings.filterwarnings('ignore')

def ini_config():
    """Parameters of BLG continue model"""
    config = {}
    config['chi'] = 0.34
    config['v'] = 5.253
    config['v3'] = 0.335
    config['k_c'] = 9
    config['numk'] = 25
    config['aG_list'] = [60]#np.arange(50, 130, 40)
    config['V_list'] = [0.5]#np.arange(0.1, 1.1, 0.4)
    config['model_name'] = 'kagome'
    return config

def get_spectrum(a_val, f1, f2):
    """Compute scattering matrix"""
    print(f'Processing entry: a = {a_val:.4f}')
    # layer1
    scattering_matrix1, v_offset1 = processPotential(a_val, f1)
    # layer2
    scattering_matrix2, _ = processPotential(a_val, f2, v_offset1)
    return scattering_matrix1, scattering_matrix2

def processPotential(a_val, filename, v_ref=None):
    """Compute scattering matrix"""
    # Read potential
    data = np.loadtxt(filename, delimiter=',', skiprows=10)
    data = data[:, [0, 1, 3]]  # Select columns 1, 2, 4 (0-indexed: 0, 1, 3)
    x = data[:, 0]
    y = data[:, 1]
    pot = data[:, 2]
    
    v_offset = (np.max(pot) + np.min(pot)) / 2
    pot_norm = pot - v_offset
    N = int(np.round(np.sqrt(len(pot_norm))))
    
    a_mat = np.array([[0, a_val * np.sqrt(3)/2], 
                      [a_val, a_val/2]])
    a_inv = np.linalg.inv(a_mat)
    XY = a_inv @ np.vstack([x, y])
    x_t = XY[0, :]
    y_t = XY[1, :]
    
    # Interpolation
    xi = np.linspace(np.min(x_t), np.max(x_t), N)
    yi = np.linspace(np.min(y_t), np.max(y_t), N)
    Xq, Yq = np.meshgrid(xi, yi)
    
    # Linear interpolation
    points = np.column_stack((x_t, y_t))
    V_lin = griddata(points, pot_norm, (Xq, Yq), method='linear')
    maskNaN = np.isnan(V_lin)
    
    # Nearest neighbor interpolation for NaN values
    Vq_nearest1 = griddata(points, pot_norm, (Xq, Yq), method='nearest')
    Vq = V_lin.copy()
    Vq[maskNaN] = Vq_nearest1[maskNaN]
    
    # FFT and reconstruction
    F = np.fft.fft2(Vq)
    F_shift = np.fft.fftshift(F)
    center = N // 2
    Vrec = np.real(np.fft.ifft2(F))
    
    if v_ref is not None:
        F_shift[center, center] = F_shift[center, center] + (v_offset - v_ref) * N**2
    
    # Save frequency spectrum block
    F_crop = F_shift[center-2:center+3, center-2:center+3] / N**2
    
    return F_crop, v_offset

def fftfreq(n, d):
    """Generate frequency coordinates"""
    if n % 2 == 0:
        f = np.arange(-n/2, n/2) / (n * d)
    else:
        f = np.arange(-(n-1)/2, (n-1)/2+1) / (n * d)
    return f

def Band(config, a_G, S1, S2, lam):
    k_c = config['k_c']
    numk = config['numk']
    
    k_Gx = np.array([-2*np.pi/a_G/np.sqrt(3), 2*np.pi/a_G])
    k_Gy = np.array([4*np.pi/a_G/np.sqrt(3), 0])
    Gamma = np.array([0, 0])
    M = k_Gx / 2
    K = (k_Gx - k_Gy) / 3
    Kbar = K.copy()
    Kbar[1] = Kbar[1] - 4*np.pi/a_G/3
    
    pathPts = [Gamma, M, K, Gamma, Kbar]
    labels = ['Γ', 'M', 'K', 'Γ', 'K′']
    nk = 81
    
    kPts, kDist, segIdx = buildKPath(pathPts, nk)
    print('Calculating band energies...')
    
    numBands = 10
    dim = 4 * k_c**2
    mid = dim // 2
    band_width = 0
    bandgap = 0
    
    startIdx = mid - numBands//2
    endIdx = mid + numBands//2
    
    for muVal in [1, -1]:
        lsCurrent = '-' if muVal == 1 else '--'
        bandgap = -1
        
        E = calculateBandEnergies(config, kPts, muVal, k_Gx, k_Gy, S1, S2, lam)
        maxE = -1e5
        minE = 1e5
        
        for bandIdx in range(startIdx, endIdx+1):
            if bandIdx == mid:
                colorCurrent = 'r'
                maxE = np.max(E[:, bandIdx])
                minE = np.min(E[:, bandIdx])
                
                bandgap1 = np.min(E[:, bandIdx+1] - E[:, bandIdx])
                bandgap2 = np.min(E[:, bandIdx] - E[:, bandIdx-1])
                bandgap = min(bandgap1, bandgap2)
            else:
                colorCurrent = 'b'
        
        if muVal == 1:
            band_width = maxE - minE
    
    return band_width, bandgap

def buildContinuumHamiltonian(config, k, mu):
    v_const = config['v']
    v3_const = config['v3']
    chi_const = config['chi']
    
    kp = k
    H = np.zeros((4, 4), dtype=complex)
    
    H[0, 1] = -v_const * (mu * kp[0] - 1j * kp[1])
    H[1, 0] = -v_const * (mu * kp[0] + 1j * kp[1])
    H[2, 3] = H[0, 1]
    H[3, 2] = H[1, 0]
    H[2, 1] = chi_const
    H[3, 0] = v3_const * (mu * kp[0] - 1j * kp[1])
    H[2, 0] = v3_const * (mu * kp[0] + 1j * kp[1])
    H[3, 1] = v3_const * (mu * kp[0] + 1j * kp[1])
    
    H = (H + H.conj().T) / 2
    return H

def buildHkagome(config, k, mu, k_c, k_Gx, k_Gy, S1, S2, lam):
    dim = 4 * k_c**2
    Hbig = np.zeros((dim, dim), dtype=complex)
    
    # Continuum part
    idx = 0
    for sx in range(k_c):
        for sy in range(k_c):
            kshift = k + (sx - k_c//2) * k_Gx + (sy - k_c//2) * k_Gy
            start_idx = idx * 4
            end_idx = (idx + 1) * 4
            Hbig[start_idx:end_idx, start_idx:end_idx] = buildContinuumHamiltonian(config, kshift, mu)
            idx += 1
    
    # Scattering matrices
    temp = S1.shape[0]
    half_temp = temp // 2
    
    # For iVal = 1:2
    for iVal in range(1, 3):  # 1 and 2
        for ix in range(1, k_c+1):
            for iy in range(1, k_c+1):
                for ox in range(1, k_c+1):
                    for oy in range(1, k_c+1):
                        if abs(ox - ix) <= half_temp and abs(oy - iy) <= half_temp:
                            idx1 = (ix-1) * 4 * k_c + (iy-1) * 4 + iVal - 1
                            idx2 = (ox-1) * 4 * k_c + (oy-1) * 4 + iVal - 1
                            Hbig[idx2, idx1] += lam * S1[ox-ix+half_temp, oy-iy+half_temp]
    
    # For iVal = 3:4
    for iVal in range(3, 5):  # 3 and 4
        for ix in range(1, k_c+1):
            for iy in range(1, k_c+1):
                for ox in range(1, k_c+1):
                    for oy in range(1, k_c+1):
                        if abs(ox - ix) <= half_temp and abs(oy - iy) <= half_temp:
                            idx1 = (ix-1) * 4 * k_c + (iy-1) * 4 + iVal - 1
                            idx2 = (ox-1) * 4 * k_c + (oy-1) * 4 + iVal - 1
                            Hbig[idx2, idx1] += lam * S2[ox-ix+half_temp, oy-iy+half_temp]
    
    return Hbig

def calculateBandEnergies(config, kPts, mu, k_Gx, k_Gy, S1, S2, lam):
    k_c = config['k_c']
    N = kPts.shape[0]
    dim = 4 * k_c**2
    E = np.zeros((N, dim))
    
    for i in range(N):
        Hk = buildHkagome(config, kPts[i, :], mu, k_c, k_Gx, k_Gy, S1, S2, lam)
        eigenvalues = np.linalg.eigvalsh(Hk)  # Using eigh for Hermitian matrices
        E[i, :] = np.sort(eigenvalues)
    
    return E

def sorted_eig(A):
    eigenvalues, eigenvectors = np.linalg.eigh(A)  # For Hermitian matrices
    idx = np.argsort(eigenvalues)
    return eigenvectors[:, idx], np.diag(eigenvalues[idx])

def computeAllEigenvectorsGPU(config, mu, ind, k_Gx, k_Gy, S1, S2, lam):
    k_c = config['k_c']
    numk = config['numk']
    M = numk**2
    dim = 4 * k_c**2
    
    percent_1 = np.linspace(0, 1, numk)
    percent_2 = np.linspace(0, 1, numk)
    position = np.zeros((numk, numk, 2))
    
    for i in range(numk):
        for j in range(numk):
            position[i, j, :] = percent_1[i] * k_Gx + percent_2[j] * k_Gy
    
    xxx = position[:, :, 0]
    yyy = position[:, :, 1]
    
    # Prepare for parallel processing
    k_points = []
    for i in range(numk):
        for j in range(numk):
            k_points.append([xxx[i, j], yyy[i, j]])
    
    # Function to compute eigenvectors for a single k-point
    def compute_eigenvectors(k_point):
        Hk = buildHkagome(config, k_point, mu, k_c, k_Gx, k_Gy, S1, S2, lam)
        V, _ = sorted_eig(Hk)
        return V[:, ind-1]  # ind is 1-indexed
    
    # Use multiprocessing for parallel computation
    print('Building Hamiltonian matrices...')
    print('Starting parallel computation...')
    
    with Pool(processes=mp.cpu_count()) as pool:
        results = list(tqdm(pool.imap(compute_eigenvectors, k_points), total=M))
    
    Vsel_parallel = np.array(results).T
    
    print('Parallel computation completed.')
    
    vectors = np.reshape(Vsel_parallel, (dim, numk, numk), order='F')
    return vectors

def enforcePG(config, vectors, k_Gx, k_Gy, k_G):
    k_c = config['k_c']
    numk = config['numk']
    a_G = 2 * np.pi * np.linalg.inv(k_G.T)
    
    percent_1 = np.linspace(0, 1, k_c+1)
    percent_2 = np.linspace(0, 1, k_c+1)
    position = np.zeros((k_c, k_c, 2))
    
    for i in range(k_c):
        for j in range(k_c):
            position[i, j, :] = percent_1[i] * a_G[:, 0] + percent_2[j] * a_G[:, 1]
    
    aaa = position[:, :, 0]
    bbb = position[:, :, 1]
    
    vectors_r = np.zeros((4*k_c**2, numk, numk), dtype=complex)
    
    for ir in range(k_c):
        for jr in range(k_c):
            for ik in range(k_c):
                for jk in range(k_c):
                    idxr = ir * k_c * 4 + jr * 4
                    idxk = ik * k_c * 4 + jk * 4
                    kpt = (ik - k_c//2) * k_Gx + (jk - k_c//2) * k_Gy
                    rpt = np.array([aaa[ir, jr], bbb[ir, jr]])
                    phase = np.exp(1j * np.dot(kpt, rpt))
                    vectors_r[idxr:idxr+4, :, :] += vectors[idxk:idxk+4, :, :] * phase / k_c**2
    
    for i in range(numk):
        for ir in range(k_c):
            for jr in range(k_c):
                idxr = ir * k_c * 4 + jr * 4
                rpt = np.array([aaa[ir, jr], bbb[ir, jr]])
                phase = np.exp(-1j * np.dot(k_Gx, rpt))
                vectors_r[idxr:idxr+4, numk-1, i] = vectors_r[idxr:idxr+4, 0, i] * phase
    
    for i in range(numk):
        for ir in range(k_c):
            for jr in range(k_c):
                idxr = ir * k_c * 4 + jr * 4
                rpt = np.array([aaa[ir, jr], bbb[ir, jr]])
                phase = np.exp(-1j * np.dot(k_Gy, rpt))
                vectors_r[idxr:idxr+4, i, numk-1] = vectors_r[idxr:idxr+4, i, 0] * phase
    
    for ir in range(k_c):
        for jr in range(k_c):
            idxr = ir * k_c * 4 + jr * 4
            rpt = np.array([aaa[ir, jr], bbb[ir, jr]])
            phase = np.exp(-1j * (np.dot(k_Gy, rpt) + np.dot(k_Gx, rpt)))
            vectors_r[idxr:idxr+4, numk-1, numk-1] = vectors_r[idxr:idxr+4, 0, 0] * phase
    
    vectors_k = np.zeros((4*k_c**2, numk, numk), dtype=complex)
    
    for ir in range(k_c):
        for jr in range(k_c):
            for ik in range(k_c):
                for jk in range(k_c):
                    idxr = ir * k_c * 4 + jr * 4
                    idxk = ik * k_c * 4 + jk * 4
                    kpt = (ik - k_c//2) * k_Gx + (jk - k_c//2) * k_Gy
                    rpt = np.array([aaa[ir, jr], bbb[ir, jr]])
                    phase = np.exp(-1j * np.dot(kpt, rpt))
                    vectors_k[idxk:idxk+4, :, :] += vectors_r[idxr:idxr+4, :, :] * phase
    
    return vectors_k

def calculate_wmesh(config, a_G, mu, S1, S2, lam):
    k_Gx = np.array([-2*np.pi/a_G/np.sqrt(3), 2*np.pi/a_G])
    k_Gy = np.array([4*np.pi/a_G/np.sqrt(3), 0])
    k_c = config['k_c']
    numk = config['numk']
    
    percent_1 = np.linspace(0, 1, numk)
    percent_2 = np.linspace(0, 1, numk)
    position = np.zeros((numk, numk, 2))
    
    for i in range(numk):
        for j in range(numk):
            position[i, j, :] = percent_1[i] * k_Gx + percent_2[j] * k_Gy
    
    k_G = np.column_stack([k_Gx, k_Gy])
    ind = 2 * k_c**2
    
    print('Calculating Wilson loop...')
    
    filename = f"eigenvectors/Ls={a_G},lam={lam:.2f}.mat"
    filename = os.path.join('data', config['model_name'], filename)
    
    if os.path.exists(filename):
        data = sio.loadmat(filename)
        vectors = data['vectors']
        print('Loaded eigenvectors')
    else:
        vectors = computeAllEigenvectorsGPU(config, mu, ind, k_Gx, k_Gy, S1, S2, lam)
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        sio.savemat(filename, {'vectors': vectors})
    
    # vectors = enforcePG(config, vectors, k_Gx, k_Gy, k_G)
    return vectors

def calculateWilsonLoop(vectors):
    numk = vectors.shape[1]
    fmap = np.zeros((numk, numk))
    Cw = 0.00
    
    for i in range(numk-1):
        for j in range(numk-1):
            psi = vectors[:, i, j]
            psi_x = vectors[:, i+1, j]
            psi_y = vectors[:, i, j+1]
            psi_xy = vectors[:, i+1, j+1]
            
            U1 = np.dot(psi.conj().T, psi_x)
            U2 = np.dot(psi_x.conj().T, psi_xy)
            U3 = np.dot(psi_xy.conj().T, psi_y)
            U4 = np.dot(psi_y.conj().T, psi)
            
            fmap[i, j] = np.angle(U1 * U2 * U3 * U4)
            Cw += np.angle(U1 * U2 * U3 * U4)
    
    print(f'Wilson Loop Result: {Cw/(2*np.pi):.9f}')
    return Cw, fmap

def calculateQGT(vectors):
    numk = vectors.shape[1]
    g = np.zeros((numk, numk, 2, 2), dtype=complex)
    trg = 0
    
    for i in range(numk-1):
        for j in range(numk-1):
            psi = vectors[:, i, j]
            psi_x = vectors[:, i+1, j]
            psi_y = vectors[:, i, j+1]
            psi_xy = vectors[:, i+1, j+1]
            
            dx = psi_x - psi
            dy = psi_y - psi
            
            Gxx = np.dot(dx.conj().T, dx) - np.dot(np.dot(dx.conj().T, psi), np.dot(psi.conj().T, dx))
            Gxy = np.dot(dx.conj().T, dy) - np.dot(np.dot(dx.conj().T, psi), np.dot(psi.conj().T, dy))
            Gyx = np.dot(dy.conj().T, dx) - np.dot(np.dot(dy.conj().T, psi), np.dot(psi.conj().T, dx))
            Gyy = np.dot(dy.conj().T, dy) - np.dot(np.dot(dy.conj().T, psi), np.dot(psi.conj().T, dy))
            
            g[i, j, :, :] = np.array([[Gxx, Gxy], [Gyx, Gyy]])
    
    return g

def buildKPath(pathPts, nk):
    kPts = np.empty((0, 2))
    for p in range(len(pathPts)-1):
        start = pathPts[p]
        endp = pathPts[p+1]
        
        for t in range(nk+1):
            if p > 0 and t == 0:
                continue
            kPts = np.vstack([kPts, start + (endp - start) * t / nk])
    
    # Distances
    kDist = np.zeros(len(kPts))
    kDist[1:] = np.cumsum(np.sqrt(np.sum(np.diff(kPts, axis=0)**2, axis=1)))
    
    # Segment boundaries
    segIdx = [0]
    for p in range(len(pathPts)-1):
        segIdx.append(segIdx[-1] + nk)
    
    return kPts, kDist, segIdx


# 连接到 COMSOL Server（默认端口 2036）
client = mph.start()  # 或者 mph.Client('localhost', 2036)
config = ini_config()

# Note: mphopen is COMSOL specific and doesn't have a direct Python equivalent
# You'll need to handle COMSOL integration separately
# model = mphopen(['model/', config['model_name'], '.mph'])

# Check if GPU is available (using PyTorch or TensorFlow would be better for GPU support)
try:
    import cupy as cp
    gpuEnabled = True
    print(f'GPU device: {cp.cuda.Device().name}')
except ImportError:
    gpuEnabled = False
    print('No GPU available')

aG_list = config['aG_list']
V_list = config['V_list']
chern_map = np.zeros((len(V_list), len(aG_list)))
trace_dev = np.zeros((len(V_list), len(aG_list)))
band_gap = np.zeros((len(V_list), len(aG_list)))

model = client.load('model/kagome2.mph')

for i, a_G_nm in enumerate(aG_list):
    for j, lambda_val in enumerate(V_list):
        filename1 = f'Dcutplane_data_a{a_G_nm}nm.csv'
        filename2 = f'Ucutplane_data_a{a_G_nm}nm.csv'
        model.parameter('a_G_nm', f'{a_G_nm}[nm]')
        rhole = 0.15*a_G_nm
        model.parameter('rhole', f'{rhole}[nm]')
        model.solve('std1')
        model.export('data1', filename1)
        model.export('data2', filename2)
        filename1 = os.path.join('model', filename1)
        filename2 = os.path.join('model', filename2)
        
        
        print(f'Computing scattering matrix for a= {a_G_nm} nm')
        scattering_matrix1, scattering_matrix2 = get_spectrum(a_G_nm, filename1, filename2)
        
        band_width1, bandgap_val = Band(config, a_G_nm * 10, scattering_matrix1, scattering_matrix2, lambda_val)
        
        vectors = calculate_wmesh(config, a_G_nm * 10, 1, scattering_matrix1, scattering_matrix2, lambda_val)
        
        Chern, wmap = calculateWilsonLoop(vectors)
        
        chern_map[j, i] = Chern / (2 * np.pi)
        band_gap[j, i] = bandgap_val

# Single run
config = ini_config()
config['numk'] = 64
a_G_nm = 60
lambda_val = 0.5



# 加载模型

# model = client.load('model/honeycomb_2.mph')

model = client.load('model/kagome2.mph')



## mph models 
model.parameter('a_G_nm', f'{a_G_nm}[nm]')
rhole = 0.15*a_G_nm
model.parameter('rhole', f'{rhole}[nm]')

model.parameter('pos_a', '0.3')
model.parameter('pos_a')
model.solve('std1')
model.exports()

# 
filename1 = f'Dcutplane_data_a{a_G_nm}nm.csv'
filename2 = f'Ucutplane_data_a{a_G_nm}nm.csv'
model.export('data1', filename1)
model.export('data2', filename2)
filename1 = os.path.join('model', filename1)
filename2 = os.path.join('model', filename2)



scattering_matrix1, scattering_matrix2 = get_spectrum(a_G_nm, filename1, filename2)

# Calculate band structure
band_width1, bandgap_val = Band(config, a_G_nm * 10, scattering_matrix1, scattering_matrix2, lambda_val)
print(f'Band width: {band_width1}, Bandgap: {bandgap_val}')

# Calculate eigenvectors
vectors = calculate_wmesh(config, a_G_nm * 10, 1, scattering_matrix1, scattering_matrix2, lambda_val)

# Calculate Chern number and Berry curvature
vectors1 = vectors.copy()
Chern, wmap = calculateWilsonLoop(vectors1)
print(f'Chern number: {Chern/(2*np.pi)}')

# Plotting
plt.figure(figsize=(15, 5))

# Berry curvature
plt.subplot(131)
plt.imshow(wmap)
plt.colorbar()
plt.title('Berry Curvature')
plt.axis('square')

# QGT
fmap = calculateQGT(vectors1)

plt.subplot(132)
plt.imshow(np.abs(fmap[:, :, 0, 0] + fmap[:, :, 1, 1]))
plt.colorbar()
plt.title('QGT')
plt.axis('square')

plt.subplot(133)
plt.imshow(np.abs(fmap[:, :, 0, 0] + fmap[:, :, 1, 1]) - wmap)
plt.colorbar()
plt.title('Difference')
plt.axis('square')

plt.tight_layout()
plt.show()

# Phase diagram
plt.figure(figsize=(12, 5))

plt.subplot(121)
plt.imshow(band_gap * 1000, extent=[aG_list[0], aG_list[-1], V_list[0]*20, V_list[-1]*20], 
            origin='lower', aspect='auto', cmap='viridis')
plt.colorbar()
plt.title('Band Gap (meV)')
plt.xlabel('a_G')
plt.ylabel('V')
plt.axis('square')

plt.subplot(122)
plt.imshow(chern_map, extent=[aG_list[0], aG_list[-1], V_list[0]*20, V_list[-1]*20], 
            origin='lower', aspect='auto', cmap='viridis')
plt.colorbar()
plt.title('Chern Number')
plt.xlabel('a_G')
plt.ylabel('V')
plt.axis('square')

# Add text annotations
for i in range(len(aG_list)):
    for j in range(len(V_list)):
        x = aG_list[i]
        y = V_list[j] * 20
        val = abs(chern_map[j, i] - round(chern_map[j, i]))
        plt.text(x, y, f'{val:.2f}', ha='center', va='center', 
                    fontsize=10, color='black', fontweight='bold')

plt.tight_layout()
plt.show()

