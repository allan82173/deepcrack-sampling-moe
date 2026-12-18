import json,csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
results={}; table=[]
for d,n,p in [('CFD',81,3),('Aigle',20,3),('ESAR',10,1)]:
    raw=[json.loads((root/'points'/f'{d}-{s}-{i}.json').read_text()) for s in (17,29,43) for i in range(p)]
    groups=np.arange(n) if d!='Aigle' else np.arange(n)//2
    draws=np.random.default_rng(9901).integers(0,max(groups)+1,(4999,max(groups)+1))
    means={}
    for policy in raw[0]:
        for mode in ('diagnostic','operational'):
            v=np.array([r[policy][mode] for r in raw]).sum(1)
            t,fg,fp,bg,c,k=v.T
            rec=(100*c/k).mean(); fpr=(100*fp/bg).mean()
            means[policy+'-'+mode]=rec
            table.append([d,policy,mode,rec,fpr,(100*t/fg).mean()])
    pairs={}
    for a,b in [('rank','target'),('rank','bce'),('rank','frozen'),('target','source'),('target','frozen'),('bce','target')]:
        A=np.array([r[a]['diagnostic'] for r in raw]);B=np.array([r[b]['diagnostic'] for r in raw])
        diff=A[:,:,4]-B[:,:,4];den=A[0,:,5]
        gt=np.array([diff.mean(0)[groups==g].sum() for g in range(max(groups)+1)])
        gn=np.array([den[groups==g].sum() for g in range(max(groups)+1)])
        eff=100*diff.sum(1)/den.sum()
        pairs[a+'-'+b]=dict(delta=eff.mean(),ci=np.quantile(100*gt[draws].sum(1)/gn[draws].sum(1),[.025,.975]).tolist(),seeds=eff.reshape(3,p).mean(1).tolist())
    results[d]=dict(means=means,pairs=pairs)
(root/'points-summary.json').write_text(json.dumps(results,indent=2))
with (root/'points.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['domain','policy','mode','thin_pct','fpr_pct','all_pct']);w.writerows(table)
