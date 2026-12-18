"""Descriptive held-out permutation importance; does not tune the layer."""
import json
import os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from layer import Ranker
ROOT=Path(__file__).resolve().parent
assets=Path(os.environ.get('CRACK_ASSETS','/tmp/crack-sampling-assets'))
out={}
for mode in ('annotated','rgb'):
    feat=(lambda part:np.load(assets/f'{part}-meta.npz')['features']) if mode=='annotated' else (lambda part:np.load(assets/'loss-layer'/f'rgb-{part}.npy'))
    dt,dv=feat('train'),feat('val')
    rows=[]
    for seed in (127,139,151,163,179):
        data=np.load(ROOT/f'predict-{seed}.npz')
        ds=data['donors'];ids=data['ids']
        model=Ranker().fit(dt[ds],data['donor_loss'],ds//16)
        labels=np.zeros(len(ids),bool)
        k=int(np.ceil(len(ids)/4))
        labels[np.argsort(-data['loss'])[:k]]=True
        def auc(x):return (rankdata(model.predict(x))[labels].sum()-k*(k+1)/2)/(k*(len(ids)-k))
        x=dv[ids];base=auc(x)
        rng=np.random.default_rng(seed)
        effects=[]
        for j in range(5):
            perm=x.copy()
            vals=[]
            for _ in range(50):
                perm[:,j]=rng.permutation(x[:,j])
                vals.append(base-auc(perm))
            effects.append(np.mean(vals))
        rows.append(effects)
    out[mode]=np.mean(rows,axis=0).tolist()
(ROOT/'feature-permutation.json').write_text(json.dumps(out,indent=2))
print(out)
