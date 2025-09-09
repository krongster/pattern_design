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

from pycomsol import *


def cal_loss_01():
    band_width1, bandgap_val,vectors = singlepoint_comsol(model,config)
    Chern, wmap = calculateWilsonLoop(vectors);
    fmap = calculateQGT(vectors);

    trgf = sum( sum( abs( fmap[:,:,1,1] +fmap[:,:,0,0]  )-wmap ) );
    C = sum(sum( abs(np.imag(fmap[:,:,1,0] ) )*2  ));
    loss0 = trgf*(band_width1/bandgap_val)/(C+1);
    opta = [loss0, config['aG'],lhole,trgf,bandgap_val,band_width1]
    print(loss0)
    return opta

# %% initialize model
client = mph.start()  
config = ini_config()
model = client.load('model/kagome2.mph')

config['aG'] = 60


d0 = 0.002
lhole = 0.2
v_loss = 0.1

# %% 

for i1 in range(10):
    tune_parameter(model,
                ['rhole'],
                [f'{lhole*config['aG']}[nm]'  ])

    # for (name, value) in model.parameters().items():
    #     description = model.description(name)
    #     print(f'{description:20} {name} = {value}')
    loss0 = cal_loss_01()
    print(loss0)

    tune_parameter(model,
                ['rhole'],
                [f'{(lhole+d0)*config['aG']}[nm]'  ])

    # for (name, value) in model.parameters().items():
    #     description = model.description(name)
    #     print(f'{description:20} {name} = {value}')
    loss1 = cal_loss_01()

    lhole = lhole - (loss1[0]-loss0[0])*v_loss


