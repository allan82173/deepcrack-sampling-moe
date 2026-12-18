"""A two-scale encoder-decoder; independent inductive bias from the dilated baseline."""
from torch import nn
import torch
class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.Conv2d(8,8,3,padding=1),nn.ReLU())
        self.context=nn.Sequential(nn.MaxPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU())
        self.decoder=nn.Sequential(nn.Conv2d(24,8,3,padding=1),nn.ReLU(),nn.Conv2d(8,1,1))
    def forward(self,x):
        high=self.encoder(x);low=self.context(high)
        low=nn.functional.interpolate(low,size=high.shape[-2:],mode='nearest')
        return self.decoder(torch.cat((high,low),dim=1))
if __name__=='__main__':
    import mature
    mature.CK=mature.ROOT/'unet'/'checkpoints'
    mature.CK.mkdir(exist_ok=True,parents=True)
    mature.r.sm.model=SmallUNet
    data=mature.r.sm.prepare(False)
    for seed in mature.SEEDS:mature.checkpoint(seed,data)
