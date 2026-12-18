"""Image/group-level paired intervals; checkpoints and diagnostic thresholds held fixed."""
import csv,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def rates(x):
    t,n,f,b,c,k=np.moveaxis(x,-1,0)
    return np.stack((100*c/k,100*t/n,100*f/b),axis=-1)
table=[]; contrasts=[]
for domain,n in [('CFD',81),('Aigle',20)]:
    groups=np.arange(n) if domain=='CFD' else np.repeat(np.arange(n//2),2)
    k=len(set(groups));draw=np.random.default_rng(739).integers(0,k,(4999,k))
    both={}
    for stage in ('early','mature'):
        files=[[json.loads((root/'measurements'/f'{domain}-{s}-{stage}-{p}.json').read_text()) for p in range(3)] for s in (17,29,43)]
        for policy in files[0][0]:
            for mode in ('diagnostic','operational'):
                raw=np.array([[f[policy][mode] for f in row] for row in files])
                both[stage,policy,mode]=raw
                values=rates(raw.sum(2)); means=values.mean((0,1))
                table.append(dict(domain=domain,stage=stage,policy=policy,mode=mode,thin=means[0],all=means[1],fpr=means[2],budget_pass=int((values[:,:,2]<=1.5).sum())))
    for stage in ('early','mature','interaction'):
        pairs=[('target','frozen'),('target','source'),('source','frozen')]
        if stage=='mature': pairs += [('aligned','target'),('aligned','shuffled'),('shuffled','target')]
        for a,b in pairs:
            current='mature' if stage=='interaction' else stage
            for mode in ('diagnostic','operational'):
                A=both[current,a,mode]; B=both[current,b,mode]
                assert np.array_equal(A[:,:,:,5],B[:,:,:,5]) and np.all(A[:,:,:,5]==A[0,0,:,5])
                d=A[:,:,:,4]-B[:,:,:,4]
                if stage=='interaction': d-=both['early',a,mode][:,:,:,4]-both['early',b,mode][:,:,:,4]
                denom=A[0,0,:,5]
                D=100*d.sum(2)/denom.sum()
                gt=np.array([d.mean((0,1))[groups==g].sum() for g in range(k)])
                gn=np.array([denom[groups==g].sum() for g in range(k)])
                ci=np.quantile(100*gt[draw].sum(1)/gn[draw].sum(1),[.025,.975])
                contrasts.append(dict(domain=domain,stage=stage,mode=mode,pair=a+'-'+b,delta=D.mean(),ci=ci.tolist(),seeds=D.mean(1).tolist(),panels=D.mean(0).tolist(),positive=int((D>0).sum())))
(root/'contrasts.json').write_text(json.dumps(contrasts,indent=1))
with (root/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
for v in contrasts:
    if v['mode']=='diagnostic': print(v['domain'],v['stage'],v['pair'],'%.2f'%v['delta'],np.round(v['ci'],2),np.round(v['seeds'],2),np.round(v['panels'],2),v['positive'])
