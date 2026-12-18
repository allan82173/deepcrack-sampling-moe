"""Replay recorded, paired warm-start swaps against the actual thin/ring reference objective on validation photos."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from study import BS, N, LOSS_SCALE, RUNS, UNet, data, batch, loss_terms, rng


@torch.no_grad()
def objective(model, panel):
    x,y,t=panel
    ring=(F.max_pool2d(y[:,None],7,1,3)[:,0]-y).clamp_min(0)
    model.eval()
    with torch.autocast('mps',dtype=torch.float16):
        z,_=model(x)
    z=z.float()
    return float(.5*((F.softplus(-z)*t).sum()/t.sum().clamp_min(1)+(F.softplus(z)*ring).sum()/ring.sum().clamp_min(1)))


def run():
    records=json.loads((OUT.parent/'one-step.json').read_text())
    train,val=data('train'),data('val')
    out={}
    for key,rows in records.items():
        seed=int(key)
        ck=torch.load(RUNS/f'{seed}-warm.pt',weights_only=False,map_location='cpu')
        m=UNet().to('mps')
        ids=rng(seed,2,9).permutation(N)
        scored=[]
        for row in rows:
            loc=int(np.flatnonzero(ids==row['tiles'][0])[0])
            order=ids[loc//BS*BS:loc//BS*BS+BS].copy()
            panel=batch(val,np.array(row['val']),True)
            results=[]
            for j,tile in enumerate(row['tiles']):
                m.load_state_dict(ck['model']);m.train()
                opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
                opt.load_state_dict(copy.deepcopy(ck['opt']))
                opt.param_groups[0]['lr']=.001*(1+np.cos(np.pi*36/8000))/2
                order[loc%BS]=tile
                x,y=batch(train,order)
                with torch.autocast('mps',dtype=torch.float16):
                    z,_=m(x)
                loss=loss_terms(z.float(),y)[0]
                assert abs(float(loss[loc%BS].detach())-row['loss'][j])<.0001
                (loss.mean()*LOSS_SCALE).backward()
                torch._foreach_mul_([p.grad for p in m.parameters()],1/LOSS_SCALE)
                opt.step()
                live=objective(m,panel)
                for n,b in m.named_buffers(): b.copy_(ck['model'][n])
                results.append([live,objective(m,panel)])
            scored.append(dict(tiles=row['tiles'],gain=min(row['gain']),objective=results))
        losses=np.array([x['objective'] for x in scored])
        delta=losses[:,0]-losses[:,2]
        div=losses[:,1]-losses[:,2]
        out[key]=dict(records=scored, wins_vs_original=(delta>0).sum(0).tolist(),wins_vs_hard=(div>0).sum(0).tolist(),
                    mean_loss_reduction_vs_original=delta.mean(0).tolist(),mean_loss_reduction_vs_hard=div.mean(0).tolist(),
                    rho=[float(spearmanr([x['gain'] for x in scored],d).statistic) for d in delta.T])
        print(key,{k:v for k,v in out[key].items() if k!='records'},flush=True)
    (OUT/'objective-probe.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
