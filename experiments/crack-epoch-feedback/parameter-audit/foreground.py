"""Causal diagnostic: restore the selected tile's summed foreground logit-gradient
toward its displaced tile's value. Use the same gain on the random tile as control.
This is a backward intervention, not a new training policy or a deployable sampler.
"""
import copy
import time
import torch.nn.functional as F
from shared import *
from core import Tiles
from paired_steps import probe_panel


def trial(model,opt,d,batch,col,factor):
    model.train()
    opt.zero_grad(set_to_none=True)
    y=torch.from_numpy(d.y[batch]).to('mps').float()
    z=logits(model,d.inputs(batch))
    def amplify(grad):
        g=grad.clone()
        g[col] *= 1+(factor-1)*y[col]
        return g
    z.register_hook(amplify)
    bce=F.binary_cross_entropy_with_logits(z,y,reduction='none').mean((1,2))
    p=z.sigmoid()
    dice=1-(2*(p*y).sum((1,2))+1)/(p.sum((1,2))+y.sum((1,2))+1)
    (bce+dice).mean().backward()
    opt.step()


def run():
    d,_,_,_,_=parts(); val=Tiles('val')
    for pair in PAIRS:
        r=run_pair(pair)[0]; seed,warm=r['seed'],r['warm']
        dest=OUT/f'foreground-{seed}.npz'
        if dest.exists():
            continue
        stepfile=OUT/f'steps-{seed}.npz'
        while not stepfile.exists():
            time.sleep(3)
        with np.load(stepfile) as step:
            rows=step['coordinates']; data=step['tiles']; original=step['predictions'][:,[0,3]]
        ck=checkpoint(CK/f'warm-{seed}-{warm}.pt')
        model,opt=create(seed)
        panels=read(ART/f'one-step-{seed}-{warm}-0.25.json')['trials']
        threshold=read(ART/f'warm-{seed}.json')[warm-1]['threshold']
        schedule=np.load(ART/pair[0]['label']/f'epoch-{warm+1}.npz')['batches']
        values=[]; factors=[]
        for j,(a,b,row,col) in enumerate(rows):
            gain=float(np.clip(data[j,0,3]/max(1e-12,data[j,1,3]),1.,4.))
            factors.append(gain)
            if gain==1.:
                values.append(original[j]);continue
            line=[]
            for tile in (a,b):
                model.load_state_dict(ck['m']);opt.load_state_dict(copy.deepcopy(ck['o']))
                for pg in opt.param_groups:
                    pg['lr']=.000075
                torch.manual_seed(seed*10000+j)
                batch=schedule[row].copy();batch[col]=tile
                trial(model,opt,d,batch,col,gain)
                line.append(probe_panel(model,val,panels[j]['probe_ids'],threshold))
            values.append(line)
        np.savez_compressed(dest,factors=factors,boosted=values)
        print(seed,'intervened',int((np.array(factors)>1).sum()),flush=True)


if __name__=='__main__':
    run()
