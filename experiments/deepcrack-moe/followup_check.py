"""Check identical predictions at initialization, trainable gradients and convolution counts."""
import sys
import torch
from followup_train import ARMS, profile, v2

torch.set_num_threads(2)
cls = ARMS[sys.argv[1]][0]
torch.manual_seed(1201)
base = v2.HighResMoEUNet()
torch.manual_seed(1201)
candidate = cls()
extra = set(candidate.state_dict()) - set(base.state_dict())
for k, v in base.state_dict().items():
    assert torch.equal(v, candidate.state_dict()[k]), k
x = torch.rand(2, 3, 32, 32)
a, b = base(x), candidate(x)
assert torch.equal(a, b), (a-b).abs().max()
b.square().mean().backward()
# Two zero residuals initially give the gate zero gradient. Check it after one update.
if any('.gate.' in name for name in extra):
    torch.optim.AdamW(candidate.parameters(), lr=1e-3).step()
    candidate.zero_grad()
    candidate(x).square().mean().backward()
for k, p in candidate.named_parameters():
    if k in extra:
        assert p.grad.isfinite().all() and p.grad.abs().sum().item() > 0, k
print('Same initial predictions, gradients present', sorted(extra), profile(cls))
