import torch
from torch.nn import functional as F

def local_rank(z, y, t):
    thin_only = (t > 0) & (F.max_pool2d((y-t)[:,None], 7,1,3)[:,0] == 0)
    bg = z.masked_fill(y>0,-1e4)
    best = F.max_pool2d(bg[:,None],5,1,2)[:,0]
    mask = thin_only & (best > -9999)
    return 3.6 * (mask * torch.sigmoid(best-z)).mean(), mask
