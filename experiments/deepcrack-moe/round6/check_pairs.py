from common import R,v
from model import CrackMoE
from pairs import local_rank
import torch, numpy as np
torch.set_num_threads(2)
x,y,t=v.load('train')
idx=v.rng(1201,1,9).permutation(v.N)[:16]
x=torch.tensor(x[idx],device='mps').permute(0,3,1,2).contiguous().float()/255
y,t=[torch.tensor(a[idx],device='mps').float() for a in (y,t)]
m=CrackMoE().to('mps')
m.load_state_dict(torch.load(R/'1201-six-A/final.pt',weights_only=True,map_location='mps'))
with torch.autocast('mps',dtype=torch.float16): z,za,zb,g,gl=m(x,True)
zb=zb.float()
r,mask=local_rank(zb,y,t)
grad,=torch.autograd.grad(r,zb,retain_graph=True)
assert (grad[y>t]==0).all()
assert (grad[mask]<=0).all() and (grad[y==0]>=0).all()
assert grad[mask].abs().sum()>0 and torch.isfinite(grad).all()
assert torch.allclose(grad[mask].sum(),-grad[y==0].sum(),rtol=1e-4,atol=1e-7)
(z.float().mean()*128).backward(retain_graph=True)
a={n:p.grad.clone() for n,p in m.named_parameters()}
torch.autograd.backward(128*r,inputs=tuple(m.experts[1].parameters())+tuple(m.detail.parameters()))
changed=[n for n,p in m.named_parameters() if not torch.equal(a[n],p.grad)]
assert changed and all(n.startswith(('experts.1.','detail.')) for n in changed)
print('training batch',idx,'pairs',int(mask.sum()),'loss',float(r.detach()),'abs',float(grad[mask].abs().sum()),float(grad[y==0].abs().sum()),'changes',changed)
