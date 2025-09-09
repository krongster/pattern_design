function config=ini_config()
    %parameters of BLG continue model
    config.chi=0.34;
    config.v=5.253;
    config.v3=0.335;
    config.k_c=9;
    config.numk=25;
    config.aG_list=50:10:120;
    config.V_list=0.1:0.1:1.0;
    config.model_name='kagome';
end  

function [scattering_matrix1,scattering_matrix2]=get_spectrum(a_val,f1,f2)  %compute scattering matrix
        fprintf('Processing entry: a = %.4f\n', a_val);
        % layer1
        [scattering_matrix1, v_offset1] = processPotential(a_val, f1);
        % layer2
        [scattering_matrix2, ~] = processPotential(a_val, f2, v_offset1);
end


function [F_crop, v_offset] = processPotential(a_val, filename, v_ref) %compute scattering matrix
    disp(filename)
    data = readmatrix(filename);%read potential
    data = data(10:end, [1,2,4]);
    x = data(:,1);
    y = data(:,2);
    pot = data(:,3);
    v_offset = (max(pot) + min(pot)) / 2;
    pot_norm = pot - v_offset;
    N = round(sqrt(length(pot_norm)));

    a_mat = [0, a_val*sqrt(3)/2; a_val, a_val/2];
    a_inv = inv(a_mat);
    XY = a_inv * [x.'; y.'];
    x_t = XY(1,:).';
    y_t = XY(2,:).';

    % 插值
    xi = linspace(min(x_t), max(x_t), N);
    yi = linspace(min(y_t), max(y_t), N);
    [Xq, Yq] = meshgrid(xi, yi);
    F_lin = scatteredInterpolant(x_t, y_t, pot_norm, 'linear', 'none');
    V_lin = F_lin(Xq, Yq);
    maskNaN = isnan(V_lin);
    Vq_nearest1 = griddata(x_t, y_t, pot_norm, Xq, Yq, 'nearest');
    Vq = V_lin;
    Vq(maskNaN) = Vq_nearest1(maskNaN);

    % FFT 与重构
    F = fft2(Vq);
    F_shift = fftshift(F);
    center=floor(N/2)+1;
    Vrec = real(ifft2(F));
    if exist('v_ref','var') && ~isempty(v_ref)
        F_shift(center,center) = F_shift(center,center) + (v_offset - v_ref)*N^2;
    end

    % ----- 保存频谱分块 -----
    F_crop = F_shift(center-2:center+2, center-2:center+2) / N^2;
end

function f = fftfreq(n, d)
% FFTFREQ 生成频率坐标
    if mod(n,2)==0
        f = (-n/2:n/2-1)/(n*d);
    else
        f = (-(n-1)/2:(n-1)/2)/(n*d);
    end
end
%---------------------------------------------------

function [band_width,bandgap]=Band(config,a_G,S1,S2,lam)
    k_c=config.k_c;
    numk=config.numk;
    k_Gx = [-2*pi/a_G/sqrt(3),  2*pi/a_G];
    k_Gy = [ 4*pi/a_G/sqrt(3),  0        ];
    Gamma = [0, 0];
    M = k_Gx/2;
    K = (k_Gx - k_Gy)/3;
    Kbar = K; Kbar(2) = Kbar(2) - 4*pi/a_G/3;
    pathPts = {Gamma, M, K, Gamma, Kbar};
    labels = {'\Gamma','M','K','\Gamma','K'''};
    nk = 50;
    [kPts, kDist, segIdx] = buildKPath(pathPts, nk);
    fprintf('Calculating band energies...\n');
    numBands = 10;
    dim = 4*k_c^2;
    mid = dim/2;
    band_width=0;
    bandgap=0;
    startIdx = mid - numBands/2 + 1;
    endIdx   = mid + numBands/2;
    for muVal = [1, -1]
        if muVal == 1
            lsCurrent = '-';
        else
            lsCurrent = '--';
        end
        bandgap=-1;
        E = calculateBandEnergies(config,kPts, muVal, k_Gx, k_Gy, S1, S2, lam);
        maxE=-1e5;
        minE=1e5;
        % figure('Position',[100 100 800 600]); hold on;
        for bandIdx = startIdx:endIdx
            if bandIdx == mid
                colorCurrent = 'r';
                maxE=max(E(:,bandIdx));
                minE=min(E(:,bandIdx));
                bandgap=min(E(:,bandIdx+1)-E(:,bandIdx));
                if min(E(:,bandIdx)-E(:,bandIdx-1))<bandgap
                    bandgap=min(E(:,bandIdx)-E(:,bandIdx-1));
                end
                bandgap=bandgap*1000;
            else
                colorCurrent = 'b';
            end
            % plot(kDist, E(:,bandIdx), 'LineStyle', lsCurrent, 'Color', colorCurrent);
        end
        if muVal==1
            band_width=maxE-minE;
        end
    end
    % xticks(kDist(segIdx));  
    % xticklabels(labels);
    % xlabel('High‑symmetry k‑path');
    % ylabel('Energy (eV)');
    % title('Kagome Band Structure %g',a_G);
    % grid on;
    % for xc = kDist(segIdx), xline(xc,'--','LineWidth',0.5); end
    % hold off;
end

function H = buildContinuumHamiltonian(config,k, mu)
    v_const=config.v;
    v3_const=config.v3;
    chi_const=config.chi;
    kp = k;
    H = zeros(4,4);
    H(1,2) = -v_const*(mu*kp(1) - 1i*kp(2));
    H(2,1) = -v_const*(mu*kp(1) + 1i*kp(2));
    H(3,4) = H(1,2); H(4,3) = H(2,1);
    H(3,2) = chi_const;
    H(4,1) = v3_const*(mu*kp(1) - 1i*kp(2));
    H(3,1) = v3_const*(mu*kp(1) + 1i*kp(2));
    H(4,2) = v3_const*(mu*kp(1) + 1i*kp(2));
    
    H = (H + H')/2;
end

function Hbig = buildHkagome(config,k, mu, k_c, k_Gx, k_Gy,S1, S2, lam)
    dim = 4*k_c^2; Hbig = complex(zeros(dim));
    % continuum part
    idx = 0;
    for sx=0:k_c-1
      for sy=0:k_c-1
        idx = idx + 1;
        kshift = k + (sx - floor(k_c/2))*k_Gx + (sy - floor(k_c/2))*k_Gy;
        Hbig((idx-1)*4+1:idx*4,(idx-1)*4+1:idx*4) = buildContinuumHamiltonian(config,kshift, mu);
      end
    end
    % scattering matrices
    temp = size(S1,1);
    for iVal = 1:2
      for ix=1:k_c
          for iy=1:k_c
              for ox=1:k_c
                  for oy=1:k_c
                    if abs(ox-ix)<=temp/2 && abs(oy-iy)<=temp/2
                        idx1 = (ix-1)*4*k_c + (iy-1)*4 + iVal;
                        idx2 = (ox-1)*4*k_c + (oy-1)*4 + iVal;
                        Hbig(idx2,idx1) = Hbig(idx2,idx1) + lam * S1(ox-ix+floor(temp/2)+1, oy-iy+floor(temp/2)+1);
                    end
                  end
              end 
          end 
      end
    end
    for iVal = 3:4
      for ix=1:k_c
          for iy=1:k_c
              for ox=1:k_c
                  for oy=1:k_c
                    if abs(ox-ix)<=temp/2 && abs(oy-iy)<=temp/2
                        idx1 = (ix-1)*4*k_c + (iy-1)*4 + iVal;
                        idx2 = (ox-1)*4*k_c + (oy-1)*4 + iVal;
                        Hbig(idx2,idx1) = Hbig(idx2,idx1) + lam * S2(ox-ix+floor(temp/2)+1, oy-iy+floor(temp/2)+1);
                    end
                  end
              end
          end
      end
    end
end

function E = calculateBandEnergies(config,kPts, mu, k_Gx, k_Gy, S1, S2, lam)
    k_c=config.k_c;
    N = size(kPts,1); dim=4*k_c^2;
    E = zeros(N,dim);
    for i=1:N
        Hk = buildHkagome(config,kPts(i,:), mu, k_c, k_Gx, k_Gy,S1, S2, lam);
        E(i,:) = sort(real(eig(Hk)));
    end
end



function [vectors, E] = sorted_eig(A)
    [vectors, D] = eig(A);
    eigenvalues = diag(D);
    [eigenvalues_sorted, idx] = sort(eigenvalues, 'ascend');
    vectors = vectors(:, idx);
    E = diag(eigenvalues_sorted);
end
function vectors = computeAllEigenvectorsGPU(config, mu, ind, k_Gx, k_Gy, S1, S2, lam)
    k_c = config.k_c;
    numk = config.numk;
    M = numk^2;
    dim = 4 * k_c^2;
    
    percent_1 = linspace(0,1,numk);
    percent_2 = linspace(0,1,numk);
    position = zeros(numk,numk,2);
    
    for i=1:numk
        for j=1:numk
            position(i,j,:) = percent_1(i)*k_Gx + percent_2(j)*k_Gy;
        end
    end
    
    xxx = position(:,:,1);
    yyy = position(:,:,2);
    Hstack = complex(zeros(dim, dim, M, 'single'), zeros(dim, dim, M, 'single'));
    
    fprintf('构建哈密顿量矩阵...\n');
    idx = 0;
    for i = 1:numk
        for j = 1:numk
            idx = idx + 1;
            Hstack(:,:,idx) = buildHkagome(config,[xxx(i,j),yyy(i,j)], mu, k_c, k_Gx, k_Gy, S1, S2, lam);
        end
    end
    fprintf('数据准备完成。\n\n');
    
    fprintf('开始进行并行计算 (parfor)...\n');
    Vsel_parallel = zeros(dim, M);
    
    tic;
    parfor idx = 1:M
        Hk = Hstack(:,:,idx);  
        [V, ~] = sorted_eig(Hk);
        Vsel_parallel(:,idx) = V(:,ind); 
    end
    parallel_time = toc;
    
    fprintf('并行计算完成。耗时: %.4f 秒。\n\n', parallel_time);
    vectors = reshape(Vsel_parallel, [dim, numk, numk]);
end

function vectors=enforcePG(config,vectors,k_Gx,k_Gy,k_G)
    k_c=config.k_c;
    numk=config.numk;
    a_G=2*pi*inv(k_G)';
    percent_1 = linspace(0,1,k_c+1);
    percent_2 = linspace(0,1,k_c+1);
    position=zeros(k_c,k_c,2);
    for i=1:k_c
        for j=1:k_c
            position(i,j,:)=percent_1(i)*a_G(:,1)+percent_2(j)*a_G(:,2);
        end
    end
    aaa = position(:,:,1);
    bbb = position(:,:,2);
    vectors_r=complex(zeros(4*k_c^2,numk,numk));
    for ir=1:k_c
        for jr=1:k_c
            for ik=1:k_c
                for jk=1:k_c
                    idxr=(ir-1)*k_c*4+(jr-1)*4;
                    idxk=(ik-1)*k_c*4+(jk-1)*4;
                    kpt=(ik-1 - floor(k_c/2))*k_Gx + (jk-1 - floor(k_c/2))*k_Gy;
                    rpt=[aaa(ir,jr),bbb(ir,jr)];
                    vectors_r(idxr+1:idxr+4,:,:)=vectors_r(idxr+1:idxr+4,:,:)+vectors(idxk+1:idxk+4,:,:)*exp(1i*dot(kpt,rpt))/k_c^2;
                end
            end
        end
    end
    for i=1:numk
        for ir=1:k_c
            for jr=1:k_c
                idxr=(ir-1)*k_c*4+(jr-1)*4;           
                rpt=[aaa(ir,jr),bbb(ir,jr)];
                vectors_r(idxr+1:idxr+4,numk,i)=vectors_r(idxr+1:idxr+4,1,i)*exp(-1i*dot(k_Gx,rpt));
            end
        end
    end
    for i=1:numk
        for ir=1:k_c
            for jr=1:k_c
                idxr=(ir-1)*k_c*4+(jr-1)*4;           
                rpt=[aaa(ir,jr),bbb(ir,jr)];
                vectors_r(idxr+1:idxr+4,i,numk)=vectors_r(idxr+1:idxr+4,i,1)*exp(-1i*dot(k_Gy,rpt));
            end
        end
    end
    for ir=1:k_c
            for jr=1:k_c
                idxr=(ir-1)*k_c*4+(jr-1)*4;           
                rpt=[aaa(ir,jr),bbb(ir,jr)];
                vectors_r(idxr+1:idxr+4,numk,numk)=vectors_r(idxr+1:idxr+4,1,1)*exp(-1i*(dot(k_Gy,rpt)+dot(k_Gx,rpt)));
            end
    end
    vectors_k=complex(zeros(4*k_c^2,numk,numk));
    for ir=1:k_c
        for jr=1:k_c
            for ik=1:k_c
                for jk=1:k_c
                    idxr=(ir-1)*k_c*4+(jr-1)*4;
                    idxk=(ik-1)*k_c*4+(jk-1)*4;
                    kpt=(ik-1 - floor(k_c/2))*k_Gx + (jk-1 - floor(k_c/2))*k_Gy;
                    rpt=[aaa(ir,jr),bbb(ir,jr)];
                    vectors_k(idxk+1:idxk+4,:,:)=vectors_k(idxk+1:idxk+4,:,:)+vectors_r(idxr+1:idxr+4,:,:)*exp(-1i*dot(kpt,rpt));
                end
            end
        end
    end
    vectors=vectors_k;
end

function Cw = calculateWilsonLoop(config,a_G, mu, S1, S2, lam)
    % 
    k_Gx = [-2*pi/a_G/sqrt(3),  2*pi/a_G];
    k_Gy = [ 4*pi/a_G/sqrt(3),  0        ];
    Cw = 0;
    k_c=config.k_c;
    numk=config.numk;
    percent_1 = linspace(0,1,numk);
    percent_2 = linspace(0,1,numk);
    position=zeros(numk,numk,2);
    for i=1:numk
        for j=1:numk
            position(i,j,:)=percent_1(i)*k_Gx+percent_2(j)*k_Gy;
        end
    end
    xxx = position(:,:,1);
    yyy = position(:,:,2);
    k_G=[k_Gx',k_Gy'];
    ind = 2*k_c^2;


    fprintf('Calculating Wilson loop...\n');
    filename = sprintf('eigenvectors/Ls=%g,lam=%.2f.mat',a_G,lam);
    filename = ['data/',config.model_name,'/',filename];
    if exist(filename, 'file') == 2  
        data = load(filename,'vectors');
        vectors=data.vectors;
        disp('load eigenvectors');
    else
        vectors =  computeAllEigenvectorsGPU(config, mu, ind, k_Gx, k_Gy, S1, S2, lam);
        save(filename,'vectors');
    end
    % vectors=enforcePG(config,vectors,k_Gx,k_Gy,k_G);
    for i=1:numk-1
      for j=1:numk-1
        psi   = vectors(:,i,j);
        psi_x = vectors(:,i+1,j);
        psi_y = vectors(:,i,j+1);
        psi_xy= vectors(:,i+1,j+1);
        U1 = psi' * psi_x;
        U2 = psi_x'* psi_xy;
        U3 = psi_xy'*psi_y;
        U4 = psi_y'* psi;
        Cw=Cw+angle(U1*U2*U3*U4);
      end
    end
    fprintf('Wilson Loop Result: %.9f\n', Cw/(2*pi));
end


% function [g,trg] = calculateQGT()
% 
% end



function [kPts, kDist, segIdx] = buildKPath(pathPts, nk)
    kPts = [];
    for p=1:length(pathPts)-1
        start = pathPts{p}; endp = pathPts{p+1};
        for t=0:nk
            if p>1 && t==0, continue; end
            kPts = [kPts; start + (endp-start)*t/nk];
        end
    end
    % distances
    kDist = [0; cumsum(sqrt(sum(diff(kPts).^2,2)))];
    % segment boundaries
    segIdx = 1;
    for p=1:length(pathPts)-1, segIdx(end+1) = segIdx(end)+nk; end
    segIdx = segIdx(1:length(pathPts));
end




config=ini_config();
model=mphopen(['model\',config.model_name,'.mph']);
gpuEnabled = gpuDeviceCount > 0;
fprintf('GPU device: %s\n', gpuDevice().Name); 
aG_list = config.aG_list;
V_list = config.V_list;
chern_map = zeros(length(V_list), length(aG_list));
trace_dev = zeros(length(V_list), length(aG_list));
band_gap=zeros(length(V_list), length(aG_list));
for i = 1:length(aG_list)
    for j = 1:length(V_list)
        a_G_nm = aG_list(i);
        lambda = V_list(j);
        filename1 = sprintf('Dcutplane_data_a%gnm.csv', a_G_nm);
        filename2 = sprintf('Ucutplane_data_a%gnm.csv', a_G_nm);
        filename1=['data/',config.model_name,'/potential/',filename1];
        filename2=['data/',config.model_name,'/potential/',filename2];
        if ~isfile(filename1) || ~isfile(filename2)
            fprintf('Computing new a= %g nm\n',a_G_nm);
            model.param.set('a', sprintf('%g[nm]', a_G_nm));
            model.param.set('rhole', sprintf('%g[nm]', 0.15*a_G_nm));
            model.study('std1').run;
            exportTag = 'data1'; 
            filename3=['../',filename1];
            filename4=['../',filename2];
            model.result.export(exportTag).set('filename', filename3);
            model.result.export(exportTag).run;
            exportTag = 'data2';  
            model.result.export(exportTag).set('filename', filename4);
            model.result.export(exportTag).run;
            fprintf('Finished simulation for a = %g nm\n', a_G_nm);
        end
        fprintf('computing scattering matrix for a= %g nm\n',a_G_nm);
        [scattering_matrix1,scattering_matrix2]=get_spectrum(a_G_nm,filename1,filename2);
        [band_width1,bandgap]=Band(config,a_G_nm*10,scattering_matrix1,scattering_matrix2,lambda);
        Chern=calculateWilsonLoop(config,a_G_nm*10, 1, scattering_matrix1, scattering_matrix2, lambda);
        chern_map(j, i) = Chern/(2*pi);
        % [g,trg]=calculateQGT();
        band_gap(j,i)=bandgap;
    end
end

imagesc(aG_list, V_list*20, round(chern_map));
set(gca, 'YDir', 'normal'); % 正常坐标轴方向
xlabel('a_G'); ylabel('V');
title('Chern number phase diagram');
colorbar;
colormap jet;

% 在每个格子中心添加文字
for i = 1:length(aG_list)
    for j = 1:length(V_list)
        x = aG_list(i);
        y = V_list(j)*20;
        % val = real(trace_dev(j,i));
        % val=abs(chern_map(j,i)-round(chern_map(j,i)));
        % text(x, y, num2str(val, '%.2f'), ...
        %     'HorizontalAlignment', 'center', ...
        %     'VerticalAlignment', 'middle', ...
        %     'FontSize', 10, ...
        %     'Color', 'black', ...
        %     'FontWeight', 'bold');
    end
end