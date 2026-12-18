import csv,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
rows=[]
for d,n,p in [('CFD',81,3),('Aigle',20,3),('ESAR',10,1)]:
    grp=np.arange(n) if d!='Aigle' else np.arange(n)//2
    k=max(grp)+1;draw=np.random.default_rng(9901).integers(0,k,(4999,k))
    def load(folder,tail=''):
        return [json.loads((root/folder/f'{d}-{s}-{i}{tail}.json').read_text()) for s in (17,29,43) for i in range(p)]
    orig=load('points')
    tgt=np.array([r['target']['diagnostic'] for r in orig])
    den=tgt[0,:,5]
    for dose in (2,8,32):
        data=orig if dose==2 else load('dose','-'+str(dose))
        for method in ('bce','rank'):
            a=np.array([r[method]['diagnostic'] for r in data])
            delta=(a[:,:,4]-tgt[:,:,4]).mean(0)
            gt=np.array([delta[grp==j].sum() for j in range(k)])
            gn=np.array([den[grp==j].sum() for j in range(k)])
            lo,hi=np.quantile(100*gt[draw].sum(1)/gn[draw].sum(1),[.025,.975])
            rows.append([d,dose,method,100*a[:,:,4].sum(1).mean()/den.sum(),100*delta.sum()/den.sum(),lo,hi])
with (root/'dose.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['domain','pairs_per_positive_image','method','thin_pct','delta_vs_full_pp','ci_low','ci_high']);w.writerows(rows)
