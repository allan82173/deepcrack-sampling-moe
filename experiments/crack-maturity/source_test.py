"""Independent check of source checkpoint selection on the official source test split."""
import json,zipfile,sys
import numpy as np
import torch
from evaluate import ROOT, CK, SEEDS, thin, predict, counts, r
unet='--unet' in sys.argv
if unet:
    from unet_model import SmallUNet
    model=SmallUNet
    CK=ROOT/'unet'/'checkpoints'
else:
    model=r.sm.model
z=zipfile.ZipFile('/tmp/deepcrack-study.zip')
paths=json.loads((ROOT/'split.json').read_text())
rows=[(r.image(z,k),r.image(z,k.replace('test_img/','test_lab/').replace('.jpg','.png'))>127,k) for k in paths['test']]
centers=[thin(m) for x,m,k in rows]
result=[]
for seed in SEEDS:
    for stage in ('early','mature'):
        net=model().to(r.device)
        net.load_state_dict(torch.load(CK/f'{seed}-{stage}.pt'));net.eval()
        logits=predict(net,rows)
        thr=float(np.quantile(np.concatenate([a[~m] for a,(_,m,k) in zip(logits,rows)]),.99))
        sums=np.sum(counts(logits,rows,centers,thr),axis=0)
        result.append(dict(seed=seed,stage=stage,n=len(rows),all=100*sums[0]/sums[1],thin=100*sums[4]/sums[5]))
((ROOT/'unet' if unet else ROOT)/'source-test.json').write_text(json.dumps(result,indent=1))
