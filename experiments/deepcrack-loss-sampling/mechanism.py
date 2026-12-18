"""Isolate an actual guided swap at the common warm model, including BatchNorm buffers."""
import copy
import numpy as np
import torch
from study import ROOT,RUNS,SEEDS,N,BS,UNet,data,batch,loss_terms,rng,dump,evaluate,LOSS_SCALE


@torch.inference_mode()
def probe(m,val,idx,threshold):
    m.eval()
    x,y,t=batch(val,idx,True)
    with torch.autocast('mps',dtype=torch.float16): z,_=m(x)
    p=z.float().sigmoid();b=p.mul(2047).round()>=threshold
    thin=t.bool();bg=~y.bool()
    return np.array([float(p[thin].mean()-p[bg].mean()),float(b[thin].float().mean()),float(b[bg].float().mean())])


def swap_buffers(m,source):
    for n,b in m.named_buffers():b.copy_(source[n])


def main():
    train,val=data('train'),data('val')
    out={}
    for seed in SEEDS:
        ck=torch.load(RUNS/f'{seed}-warm.pt',weights_only=False,map_location='cpu')
        ids=rng(seed,2,9).permutation(N); pos=np.empty(N,int);pos[ids]=np.arange(N)
        d=np.load(RUNS/f'{seed}-guided'/'select-02.npz');a,b=d['dropped'],d['added']
        control=np.load(RUNS/f'{seed}-hard'/'select-02.npz');assert np.array_equal(a,control['dropped'])
        rr=rng(seed,2,680);m=UNet().to('mps');m.load_state_dict(ck['model']);th,_=evaluate(m,val)
        panel=[]
        for j in rr.permutation(len(b)):
            original,chosen=int(a[j]),int(b[j])
            loc=pos[original];order=ids[loc//BS*BS:loc//BS*BS+BS].copy()
            hard=int(control['added'][j])
            if hard==chosen:continue
            ref=rr.choice(len(val[0]),6,replace=False)
            states=[];vectors=[];raw=[];loss=[];buffers=[]
            for tile in (original,hard,chosen):
                m.load_state_dict(ck['model']);m.train()
                opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);opt.load_state_dict(copy.deepcopy(ck['opt']))
                opt.param_groups[0]['lr']=.001*(.5+.5*np.cos(np.pi*(136-100)/(60*135-100)))
                order[loc%BS]=tile; x,y=batch(train,order)
                with torch.autocast('mps',dtype=torch.float16): z,_=m(x)
                losses=loss_terms(z.float(),y)[0];opt.zero_grad(set_to_none=True)
                (losses.mean()*LOSS_SCALE).backward()
                torch._foreach_mul_([param.grad for param in m.parameters()],1/LOSS_SCALE)
                raw.append(torch.cat([p.grad.flatten() for p in m.parameters()]).cpu())
                loss.append(float(losses[loc%BS].detach()));opt.step()
                states.append({n:p.detach().cpu().clone() for n,p in m.state_dict().items()})
                vectors.append(torch.cat([(p.detach().cpu()-ck['model'][n]).flatten() for n,p in m.named_parameters()]))
                buffers.append(dict((n,p.detach().clone()) for n,p in m.named_buffers()))
            probes=[]
            for i in range(3):
                m.load_state_dict(states[i]);probes.append([])
                for k in range(3):
                    swap_buffers(m,buffers[k]);probes[-1].append(probe(m,val,ref,th).tolist())
            dot=lambda x,y:float(torch.nn.functional.cosine_similarity(x,y,dim=0))
            panel.append(dict(tiles=[original,hard,chosen],val=ref.tolist(),loss=loss,probes=probes,
                              gradient_cos=[dot(raw[0],r) for r in raw[1:]],update_cos=[dot(vectors[0],v) for v in vectors[1:]],
                              gain=d['gain'][j].tolist(),delta=[float((v-vectors[0]).norm()) for v in vectors[1:]]))
            if len(panel)>=24:break
        out[seed]=panel
    dump(ROOT/'one-step.json',out)
    print('mechanism',[(k,len(v)) for k,v in out.items()],flush=True)


if __name__=='__main__':main()
