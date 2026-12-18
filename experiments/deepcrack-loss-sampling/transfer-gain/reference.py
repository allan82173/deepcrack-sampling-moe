"""Generate independent difficulty rankings and the matched random schedule for each new seed."""
import json,sys
from pathlib import Path
import numpy as np
import torch
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
import study
STORAGE=OUT/'runs'
SEEDS=(6101,8863,12011)
if __name__=='__main__':
    study.RUNS=STORAGE
    STORAGE.mkdir(exist_ok=True)
    for seed in SEEDS:
        torch.manual_seed(seed);study.run(seed,'guided',60)
        path=STORAGE/f'{seed}-hard';path.mkdir(exist_ok=True)
        ft=np.load(study.CACHE/'features.npy')
        for ep in range(2,61):
            _,_,rec=study.schedule('hard',seed,ep,None,None,None,ft,None,None,None)
            np.savez_compressed(path/f'select-{ep:02}.npz',**rec)
        print('reference complete',seed,flush=True)
