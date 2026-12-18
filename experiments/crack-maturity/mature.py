"""Continue exactly the eight-epoch source trajectory; choose models on source validation only."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import run as r

ROOT=Path(__file__).resolve().parent
CK=ROOT/'checkpoints'
CK.mkdir(exist_ok=True)
SEEDS=(17,29,43)
def checkpoint(seed, data):
    rows=data['train']; val=data['val']
    x=r.tensor([t[0] for t in rows])/255
    y=r.tensor([t[2] for t in rows])
    vx=r.tensor([t[0] for t in val])/255
    vm=np.stack([t[2] for t in val]); thin=np.stack([t[6] for t in val])
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    net=r.sm.model().to(r.device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.,device=r.device))
    best=-1; anchor=-1; stage=0; history=[]
    for ep in range(1,241):
        for ids in np.array_split(rng.permutation(len(rows)),int(np.ceil(len(rows)/24))):
            opt.zero_grad(); loss(net(x[ids]),y[ids]).backward(); opt.step()
        if ep%2: continue
        with torch.no_grad():
            scores=np.concatenate([net(b)[:,0].cpu().numpy() for b in vx.split(24)])
        thr=np.quantile(scores[~vm],.99)
        a=(scores[vm]>thr).mean()*100; b=(scores[thin]>thr).mean()*100
        score=(a+b)/2
        history.append(dict(epoch=ep,all=a,thin=b,metric=score,lr=opt.param_groups[0]['lr']))
        if ep==8: torch.save(net.state_dict(),CK/f'{seed}-early.pt')
        if score>best:
            best=score; torch.save(net.state_dict(),CK/f'{seed}-mature.pt')
        if score>anchor+.25:
            anchor=score; since=ep
        if ep>=24 and ep-since>=12:
            if stage==2: break
            stage+=1; opt.param_groups[0]['lr']*=.25; since=ep
    (CK/f'{seed}-curve.json').write_text(json.dumps(history,indent=1))
    print(seed,ep,max(history,key=lambda v:v['metric']),flush=True)
if __name__=='__main__':
    d=r.sm.prepare(False)
    for seed in SEEDS: checkpoint(seed,d)
