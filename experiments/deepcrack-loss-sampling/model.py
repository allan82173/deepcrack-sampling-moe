import torch
from torch import nn
from torch.nn import functional as F
class Block(nn.Sequential):
    def __init__(self,inc,ch):
        super().__init__(nn.Conv2d(inc,ch,3,padding=1,bias=False),nn.BatchNorm2d(ch),nn.ReLU(),
                         nn.Conv2d(ch,ch,3,padding=1,bias=False),nn.BatchNorm2d(ch),nn.ReLU())
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList(Block(a,b) for a,b in [(3,16),(16,32),(32,64),(64,128),(128,256)])
        self.up=nn.ModuleList(nn.ConvTranspose2d(c,c//2,2,stride=2) for c in (256,128,64,32))
        self.dec=nn.ModuleList(Block(c,c//2) for c in (256,128,64,32))
        self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        skips=[]
        for enc in self.enc[:-1]:
            x=enc(x);skips.append(x);x=F.max_pool2d(x,2)
        x=self.enc[-1](x)
        for t,block,skip in zip(self.up,self.dec,reversed(skips)):
            x=block(torch.cat([t(x),skip],1))
        return self.out(x)[:,0], x
