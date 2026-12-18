"""Binary crack segmentation. Input Bx3xHxW in [0,1], H and W divisible by 16. Returns logits."""
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Sequential):
    def __init__(self, inc, ch):
        super().__init__(
            nn.Conv2d(inc, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
        )


class CrackMoE(nn.Module):
    """Shared U-Net trunk and two spatially mixed high-resolution experts."""
    def __init__(self, w=16):
        super().__init__()
        c = [w, 2 * w, 4 * w, 8 * w, 16 * w]  # [16, 32, 64, 128, 256]
        # Exact baseline encoder (5 blocks)
        self.enc = nn.ModuleList(Block(a, b) for a, b in zip([3] + c[:-1], c))
        # Shared low/mid-res decoder: dec0 (32x32, 256->128) and dec1 (64x64, 128->64)
        self.up0 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2)
        self.dec0 = Block(c[4], c[3])
        self.up1 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.dec1 = Block(c[3], c[2])

        # Shared upsample into 128x128 high-res entry
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)

        # Two parallel high-resolution experts (128x128 -> 256x256 -> 1)
        self.experts = nn.ModuleList([
            nn.ModuleDict(dict(
                dec2=Block(c[2], c[1]),                         # 64 -> 32 at 128x128
                up3=nn.ConvTranspose2d(c[1], c[0], 2, stride=2),
                dec3=Block(c[1], c[0]),                         # 32 -> 16 at 256x256
                out=nn.Conv2d(c[0], 1, 1),
            ))
            for _ in range(2)
        ])

        # High-resolution pixel-wise spatial router (sees fine edge skip0 + both experts' 256x256 features)
        self.router = nn.Sequential(
            nn.Conv2d(3 * c[0], c[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(c[0]),
            nn.ReLU(),
            nn.Conv2d(c[0], 2, 1),
        )

        self.detail = nn.Conv2d(4, 2*w, 3, padding=1, bias=False)
        nn.init.zeros_(self.detail.weight)

    def forward(self, x, return_aux=False):
        gray = x.mean(1, keepdim=True)
        contrast = F.avg_pool2d(gray,9,1,4,count_include_pad=False) - gray
        scale = F.avg_pool2d(contrast.abs(),9,1,4,count_include_pad=False)
        phase = F.pixel_unshuffle(contrast / (scale + 0.04), 2)
        detail = self.detail(phase)
        skips = []
        for enc in self.enc[:-1]:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.enc[-1](x)

        x = self.dec0(torch.cat([self.up0(x), skips[3]], 1))
        x = self.dec1(torch.cat([self.up1(x), skips[2]], 1))
        up = self.up2(x)
        inputs = (torch.cat([up, skips[1]], 1), torch.cat([up, skips[1] + detail], 1))

        feats, logits = [], []
        for exp, h128 in zip(self.experts, inputs):
            h = exp['dec2'](h128)
            h = exp['dec3'](torch.cat([exp['up3'](h), skips[0]], 1))  # (B, 16, 256, 256)
            feats.append(h)
            logits.append(exp['out'](h)[:, 0])  # (B, 256, 256)

        gate_logits = self.router(torch.cat([skips[0], feats[0], feats[1]], 1))
        gates = F.softmax(gate_logits, dim=1)
        fused = gates[:, 0] * logits[0] + gates[:, 1] * logits[1]

        if return_aux:
            return fused, logits[0], logits[1], gates, gate_logits
        return fused
