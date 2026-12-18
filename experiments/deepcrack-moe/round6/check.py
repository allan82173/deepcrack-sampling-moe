from common import R,v
from model import CrackMoE
from followup_train import profile
import torch
torch.set_num_threads(2)
torch.manual_seed(1201)
a=v.HighResMoEUNet()
torch.manual_seed(1201)
b=CrackMoE()
for k,w in a.state_dict().items():
    assert torch.equal(w,b.state_dict()[k]),k
x=torch.rand(2,3,64,96)
out=a(x);ref=b(x)
print('identical initial prediction',torch.equal(out,ref))
assert torch.equal(out,ref)
ref.square().mean().backward()
print('new parameter gradients',[(k,p.grad.norm().item()) for k,p in b.named_parameters() if k not in a.state_dict()])
for mod in [v.HighResMoEUNet,CrackMoE]: print(mod.__name__,profile(mod))
