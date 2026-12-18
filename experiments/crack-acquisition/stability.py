"""Exploratory: can panel rankings be replicated under other initializations/models?"""
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
root=Path(__file__).resolve().parent
def corr(x,y):
    return float(spearmanr(x,y).statistic) if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
def ranks(seed,domain,pool,model):
    with (root/f'scores-{seed}.csv').open() as f:
        rows=sorted((r for r in csv.DictReader(f) if r['domain']==domain and r['pool']==str(pool) and r['arch']==model and r['policy'].startswith('random')),key=lambda r:r['policy'])
    return np.array([float(r['thin_recall_at_1pct']) for r in rows])
audit={}
for d in ('Edmonton','GAPs'):
    cross=[];arch=[];gap=[];pct=[]
    for p in range(4):
        a,b=[np.stack([ranks(s,d,p,m) for m in ('CNN','UNet')]) for s in (29,43)]
        for k in range(2):cross.append(corr(a[k],b[k]))
        for arr in (a,b):arch.append(corr(arr[0],arr[1]))
        src=a.mean(0);dst=b.mean(0);idx=np.argsort(src)
        gap.append(dst[idx[-4:]].mean()-dst[idx[:4]].mean())
        pct.append(np.ptp(src))
    audit[d]=dict(seed_rho_median=float(np.nanmedian(cross)),seed_valid=int(np.isfinite(cross).sum()),arch_rho_median=float(np.nanmedian(arch)),arch_valid=int(np.isfinite(arch).sum()),transfer_top_bottom_gap=gap,random_panel_range=pct)
(root/'stability.json').write_text(json.dumps(audit,indent=1))
