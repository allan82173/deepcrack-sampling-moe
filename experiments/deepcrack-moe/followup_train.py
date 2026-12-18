"""Follow-up runs use the presentation training loop without evaluating test images."""
from pathlib import Path
import argparse
import torch
from torch import nn
import train_moe_v2 as v2

ROOT = Path(__file__).resolve().parent / 'followup'

def profile(cls):
    """Multiply-accumulates of convolutions only, per training crop in the forward pass."""
    macs = []
    def count(conv, inputs, out):
        spatial = inputs[0] if isinstance(conv, nn.ConvTranspose2d) else out
        macs.append(conv.weight.numel() * spatial.size(-2) * spatial.size(-1))
    with torch.device('meta'):
        model = cls(16).eval()
        for op in model.modules():
            if isinstance(op, (nn.Conv2d, nn.ConvTranspose2d)):
                op.register_forward_hook(count)
        model(torch.empty(1, 3, 256, 256))
    return sum(p.numel() for p in model.parameters()), sum(macs)


class Decoder64(v2.HighResMoEUNet):
    """Give A and B separate, initially identity spatial filters at dec1."""
    def __init__(self, w=16):
        super().__init__(w)
        self.dec_filters = nn.ModuleList([
            nn.Conv2d(4*w, 4*w, 3, padding=1, groups=4*w, bias=False) for _ in range(2)])
        for layer in self.dec_filters:
            nn.init.zeros_(layer.weight)

    def expert_inputs(self, x, skip):
        return [torch.cat([self.up2(x + layer(x)), skip], 1) for layer in self.dec_filters]


class SpatialMix(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.a = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.b = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.gate = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.a.weight)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        g = self.gate(x).sigmoid()
        return x + ((1 - g) * self.a(x) + g * self.b(x))


class Encoder128(v2.HighResMoEUNet):
    def __init__(self, w=16):
        super().__init__(w)
        self.enc[1].append(SpatialMix(2*w))


ARMS = {
    'e1-w6-uniform': (v2.HighResMoEUNet, dict(v2.ARMS['v2-moe-w6-thinsamp4x'], sampler=None)),
    'e2-dec64-w6-sample': (Decoder64, v2.ARMS['v2-moe-w6-thinsamp4x']),
    'e3-enc128-w6-sample': (Encoder128, v2.ARMS['v2-moe-w6-thinsamp4x']),
    'e4-enc128-w6-uniform': (Encoder128, dict(v2.ARMS['v2-moe-w6-thinsamp4x'], sampler=None)),
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, cfg = ARMS[args.arm]
    v2.ARMS[args.arm] = cfg
    v2.RUNS = ROOT
    steps = v2.EPOCHS * (v2.N // v2.BS)
    matched = steps * profile(v2.HighResMoEUNet)[1] // profile(model)[1]
    print(f'Forward MAC budget at step {matched}/{steps}')
    v2.run(1201, args.arm, 60, model_cls=model, validation_only=True,
           budget_step=matched if matched < steps else None)
