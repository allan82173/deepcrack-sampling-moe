"""Secondary control: the same five-input ranker, using only luminance-derived measurements."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from layer import Ranker
import run

def describe(rgb):
    g=(rgb[:,:,0]*.299+rgb[:,:,1]*.587+rgb[:,:,2]*.114).astype(np.float32)/255.
    sm=gaussian_filter(g,1.0)
    residual=g-gaussian_filter(g,3.)
    dx=sobel(sm,axis=1)/8;dy=sobel(sm,axis=0)/8
    xx=gaussian_filter(dx*dx,2.);yy=gaussian_filter(dy*dy,2.);xy=gaussian_filter(dx*dy,2.)
    tr=xx+yy
    coherent=np.sqrt((xx-yy)**2+4*xy**2)/(tr+1e-8)
    return [g.mean(),g.std(),np.sqrt(np.mean(residual**2)),np.quantile(-residual,.99),
            np.mean(coherent[tr>=np.quantile(tr,.95)])]

def prepare():
    for split in ('train','val'):
        rgb=np.load(run.ASSETS/f'{split}-x.npy',mmap_mode='r')
        meta=np.load(run.ASSETS/f'{split}-meta.npz')
        # Membership in the positive-tile stratum is shared by all sampling arms.
        pos=np.flatnonzero(meta['counts']>0)
        feat=np.full((len(rgb),5),np.nan)
        start=time.perf_counter()
        for i in pos:feat[i]=describe(rgb[i])
        np.save(run.CACHE/f'rgb-{split}.npy',feat)
        print(split,len(pos),time.perf_counter()-start,flush=True)

def predict():
    tr=np.load(run.CACHE/'rgb-train.npy');va=np.load(run.CACHE/'rgb-val.npy')
    for seed in run.SEEDS:
        rec=np.load(run.ROOT/f'predict-{seed}.npz')
        i,j=rec['donors'],rec['ids']
        model=Ranker().fit(tr[i],rec['donor_loss'],i//16)
        np.savez(run.ROOT/f'rgb-predict-{seed}.npz',scores=model.predict(va[j]),ids=j,loss=rec['loss'],area=rec['area'],beta=model.beta)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare();predict()
    elif sys.argv[1]=='train':run.phase2(image_only=True)
    elif sys.argv[1]=='evaluate':run.evaluate(('rgb',))
