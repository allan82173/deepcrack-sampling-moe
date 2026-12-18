"""Paired U-Net training. Preserve complete epoch states; compare all parameter deltas online at every batch."""
import copy,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector
OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(OUT.parent),str(OUT.parent/'source-diversity')]
from study import RUNS,SEEDS,UNet,batch,data,rng,loss_terms,LOSS_SCALE,BS,N,CACHE
from gradient import grad,vec,balanced
ARMS=('hard','early')
END=5

def tick():
    torch.mps.synchronize()
    return time.perf_counter()

def aug(x,y,a):
    fx,fy,noise=a
    if fx:x=x.flip([-1]);y=y.flip([-1])
    if fy:x=x.flip([-2]);y=y.flip([-2])
    return (x*(1+.2*noise)+.08*noise).clamp(0,1),y

def prepare(seed,ep,area):
    with np.load(RUNS/f'{seed}-hard'/f'select-{ep:02d}.npz') as f:drop,hard=f['dropped'],f['added']
    with np.load(RUNS/f'{seed}-guided'/f'select-{ep:02d}.npz') as f:c,s,panels=f['candidates'],f['scores'],f['reference']
    hi=s>=np.quantile(s,.75);pool=c[hi];band=np.full(N,-1)
    band[pool]=np.searchsorted(np.quantile(s[hi],[.25,.5,.75]),s[hi])
    base=rng(seed,ep,9).permutation(N);pos=np.argsort(base)
    opts=[]
    for d,h in zip(drop,hard):
        sel=(band[pool]==band[h])&(pool//8!=d//8)&(pos[pool]//BS!=pos[d]//BS)&(abs(area[pool]/area[d]-1)<=.05)
        opts.append(pool[sel])
    ids=base.copy();ids[pos[drop]]=hard
    return ids,drop,hard,pos[drop],opts,panels

def select(m,opt,ds,panels,order,jlist,hard,added,used,positions,opts,drop,a,rr):
    # Model state and batch augmentation are identical across candidates for a decision.
    choices=[]
    for j in jlist:
        valid=opts[j][~used[opts[j]]]
        choices.append(np.r_[hard[j],rr.choice(valid,min(2,len(valid)),replace=False)])
    if all(len(c)==1 for c in choices):return []
    params=list(m.out.parameters())+list(m.dec[-1].parameters())
    m.eval();norm=vec([opt.state[p]['exp_avg_sq'] for p in params]).sqrt()+1e-8
    refs=torch.stack([grad(balanced(m,panel),params)/norm for panel in panels])
    buffers={n:b.clone() for n,b in m.named_buffers()};m.train()
    def scores(tile,slot):
        ids=order.copy();ids[slot]=tile
        x,y=aug(*batch(ds,ids),a)
        with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
        v=refs@grad(loss_terms(z.float(),y)[0][slot],params)
        for n,b in m.named_buffers():b.copy_(buffers[n])
        return v
    records=[]
    for j,c in zip(jlist,choices):
        c=np.array([t for t in c if t==hard[j] or not used[t]])
        if len(c)<2:continue
        slot=positions[j]%BS
        ref=scores(drop[j],slot)
        v=torch.stack([(scores(t,slot)-ref).min() for t in c]).cpu().numpy()
        win=int(c[np.argmax(v)])
        used[hard[j]]=False;used[win]=True;added[j]=win;order[slot]=win
        records.append([int(j),c.tolist(),v.tolist()])
    return records

def init(seed,device):
    ck=torch.load(RUNS/f'{seed}-warm.pt',map_location='cpu',weights_only=False)
    m=UNet().to(device);m.load_state_dict(ck['model'])
    o=torch.optim.AdamW(m.parameters());o.load_state_dict(ck['opt'])
    return m,o

def main(seed):
    ds=data('train');area=np.load(CACHE/'features.npy')[:,0]
    folder=OUT/str(seed);folder.mkdir(exist_ok=True)
    models,opts=zip(*(init(seed,'mps') for _ in ARMS))
    mp=list(models[0].named_parameters());groups={};off=0
    for n,p in mp:
        k='.'.join(n.split('.')[:2]) if not n.startswith('out.') else 'out'
        groups.setdefault(k,[off,off]);off+=p.numel();groups[k][1]=off
    (folder/'groups.json').write_text(json.dumps(groups))
    path=folder/'resume.pt';start=2
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=False)
        for m,o,(sd,od) in zip(models,opts,ck['states']):m.load_state_dict(sd);o.load_state_dict(od)
        start=ck['epoch']+1
    ix=torch.tensor(np.unique(np.r_[np.linspace(0,off-1,1000,dtype=int),np.arange(groups['dec.3'][0],off)]),device='mps')
    np.save(folder/'coordinate-ids.npy',ix.cpu().numpy())
    for ep in range(start,61):
        t=tick()
        ids,drop,h,positions,alternatives,refs=prepare(seed,ep,area)
        shared=tick()-t
        t=tick()
        panels=[batch(ds,r,True) for r in refs] if ep<=END else []
        setup=tick()-t if ep<=END else 0
        ag=rng(seed,ep,77);rr=rng(seed,ep,1331)
        added=h.copy();used=np.zeros(N,bool);used[h]=True
        records=[];stats=[];coord=[];loss=[];times=np.zeros(2);select_seconds=setup
        vals=[parameters_to_vector(m.parameters()).detach() for m in models]
        for b in range(N//BS):
            fx,fy=ag.random()<.5,ag.random()<.5
            dose=torch.tensor((ag.uniform(-1,1,(BS,1,1,1)).astype('float32')*.5),device='mps')
            a=(fx,fy,dose);refids=ids[b*BS:(b+1)*BS];bids=[refids,refids.copy()]
            if ep<=END:
                t=tick()
                js=np.flatnonzero(positions//BS==b)
                if len(js):records+=select(models[1],opts[1],ds,panels,bids[1],js,h,added,used,positions,alternatives,drop,a,rr)
                select_seconds+=tick()-t
            deltas=[None,None];ls=np.zeros(2)
            for arm in ((0,1) if (b+ep+seed)%2 else (1,0)):
                m,o=models[arm],opts[arm]
                t=tick();m.train();o.zero_grad(set_to_none=True)
                x,y=aug(*batch(ds,bids[arm]),a)
                step=(ep-1)*135+b+1;o.param_groups[0]['lr']=.001*(1+np.cos(np.pi*(step-100)/8000))/2
                with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
                l=loss_terms(z.float(),y)[0].mean();(l*LOSS_SCALE).backward()
                torch._foreach_mul_([p.grad for p in m.parameters()],1/LOSS_SCALE);o.step()
                times[arm]+=tick()-t
                ls[arm]=float(l.detach())
                with torch.no_grad():
                    now=parameters_to_vector(m.parameters());deltas[arm]=now-vals[arm];vals[arm]=now
            # Per-block squared norms, inner products and squared difference: all actual coordinates included.
            ds0,ds1=[v.cpu().numpy() for v in deltas]
            def row(lo,hi):
                u,v=ds0[lo:hi],ds1[lo:hi];d=u-v
                return [u@u,v@v,u@v,d@d]
            stats.append([row(*limits) for limits in groups.values()])
            coord.append(torch.stack([v[ix] for v in deltas]).cpu().numpy());loss.append(ls.tolist())
        assert np.unique(added).size==len(h)
        if ep>END:assert np.array_equal(h,added)
        assert np.isfinite(loss).all()
        np.savez_compressed(folder/f'trace-{ep:02}.npz',stats=stats,updates=coord,loss=loss,positions=positions,random_tiles=h,selected_tiles=added)
        sd=[{n:p.detach().cpu() for n,p in m.state_dict().items()} for m in models]
        for arm,w in zip(ARMS,sd):torch.save(w,folder/f'{arm}-{ep:02}.pt')
        row=dict(ep=ep,seed=seed,common_setup=shared,fit_times=times.tolist(),score_time=select_seconds,changed=int((added!=h).sum()),slots=len(h),records=records)
        (folder/f'epoch-{ep:02}.json').write_text(json.dumps(row))
        torch.save(dict(epoch=ep,states=list(zip(sd,[o.state_dict() for o in opts]))),path.with_suffix('.tmp'));os.replace(path.with_suffix('.tmp'),path)
        if ep<=END or ep%5==0:print(seed,ep,row['changed'],times,select_seconds,flush=True)
if __name__=='__main__':
    assert torch.backends.mps.is_available()
    for s in SEEDS:main(s)
