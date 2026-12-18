"""Throughput microbenchmark on identical tiles; excludes timing of test evaluation."""
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from run import ROOT, DEV, Tiles, create, step, save

def run():
    winner=json.loads((ROOT/'selection.json').read_text())['winner']
    arms=list(dict.fromkeys(['random','high',winner,'foreground','all_signals']))
    tiles=Tiles('train')
    samples={a:[] for a in arms}
    for j,seed in enumerate((61,73,89)):
        ids=np.load(ROOT/f'conf-{seed}-random-wide-schedule.npz')['ids']
        for a in np.roll(arms,j):
            m,opt=create(seed)
            m.train()
            feature=[None]
            collect=a in ('all_signals','alignment')
            if collect:
                def keep(module,args):feature[0]=args[0].detach()
                m.decode_head.classifier.register_forward_pre_hook(keep)
            for i,batch in enumerate(ids[:56]):
                if i==8:torch.mps.synchronize();start=time.perf_counter()
                if collect:
                    step(m,opt,tiles,batch,feature)
                else:
                    y=torch.from_numpy(tiles.y[batch]).to(DEV).float()
                    opt.zero_grad(set_to_none=True)
                    low=m(tiles.inputs(batch)).logits
                    z=F.interpolate(low,y.shape[-2:],mode='bilinear',align_corners=False)[:,0]
                    p=z.sigmoid()
                    b=F.binary_cross_entropy_with_logits(z,y,reduction='none').mean((1,2))
                    loss=b+1-(2*(p*y).sum((1,2))+1)/(p.sum((1,2))+y.sum((1,2))+1)
                    loss.mean().backward()
                    if a=='foreground':
                        with torch.no_grad():
                            value=(F.softplus(-z)*y).sum((1,2))/y.sum((1,2)).clamp_min(1)
                    elif a!='random':value=loss.detach()
                    opt.step()
                    if a!='random':value[:4].detach().cpu().numpy()
                    torch.mps.synchronize()
            samples[a].append(time.perf_counter()-start)
    save(ROOT/'overhead.json',dict(seconds_48_updates=samples,
            median_percent_vs_random={a:float((np.median(v)/np.median(samples['random'])-1)*100) for a,v in samples.items()}))
if __name__=='__main__':run()
