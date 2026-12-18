import sys
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import uniform_filter
R = Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
import train_moe_v2 as v
from followup_metrics import recall, top, val_f1_thr, REFERENCE
from model import CrackMoE
E1 = R.parent/'followup/1201-e1-w6-uniform'

def score(h, base):
    m = h.sum(0)
    result = recall(m)
    change = result - recall(base.sum(0))
    loo = recall(m-h) - recall(base.sum(0)-base)
    return dict(recall=result.tolist(), delta=change.tolist(),
                loo_median=np.median(loo,axis=0).tolist(),
                without_11168=loo[14].tolist(), score=float((change[0]+np.median(loo[:,0]))/2),
                eligible=bool(min(change[1:])>=-.5))

@torch.inference_mode()
def details(m, part='val'):
    x,y,t,c,n=v.load(part,('x','y','thin','centre','near'))
    m.eval()
    a=[]
    for i in range(0,len(x),4):
        xb=torch.from_numpy(np.array(x[i:i+4],copy=True)).to('mps').permute(0,3,1,2).float()/255
        with torch.autocast('mps',dtype=torch.float16):
            z=m(xb)
        a.append((z.float().sigmoid()*2047).round().int().cpu().numpy().astype('uint16'))
    return np.concatenate(a)

def group(q):
    x,y,t,c,n=v.load('val',('x','y','thin','centre','near'))
    gray=x.mean(-1).astype('f')
    diff=uniform_filter(gray,(1,11,11))-gray
    t=t.astype(bool)
    h=np.bincount(q[y==0],minlength=2048)
    cut=int((top(h)>h.sum()*.006).sum())
    return dict(cut=cut,weak=float(100*(q[t & (diff<10)]>=cut).mean()),strong=float(100*(q[t & (diff>=10)]>=cut).mean()),fp_near=float((n & (q>=cut)).sum()/((q>=cut)&(y==0)).sum()))
