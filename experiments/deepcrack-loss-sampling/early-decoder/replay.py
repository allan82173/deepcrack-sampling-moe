"""Replay the actual changed batches from the on-policy pre-step state with a single counterfactual assignment."""
from train import *
from gradient import balanced

def update(m,o,ds,ids,a,step):
    m.train()
    x,y=aug(*batch(ds,ids),a)
    o.zero_grad(set_to_none=True)
    o.param_groups[0]['lr']=.001*(1+np.cos(np.pi*(step-100)/8000))/2
    with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
    l=loss_terms(z.float(),y)[0].mean()
    (l*LOSS_SCALE).backward()
    torch._foreach_mul_([p.grad for p in m.parameters()],1/LOSS_SCALE);o.step()

@torch.no_grad()
def probe(m,panels):
    m.eval()
    return [float(balanced(m,p)) for p in panels]

@torch.no_grad()
def native_loss(m,val):
    m.eval()
    accum=torch.zeros(4,device='mps')
    for off in range(0,len(val[0]),5):
        x,y,t=batch(val,np.arange(off,min(off+5,len(val[0]))),True)
        with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
        z=z.float();ring=(torch.nn.functional.max_pool2d(y[:,None],7,1,3)[:,0]-y).clamp_min(0)
        accum+=torch.stack([(torch.nn.functional.softplus(-z)*t).sum(),t.sum(),
                            (torch.nn.functional.softplus(z)*ring).sum(),ring.sum()])
    return float(.5*(accum[0]/accum[1]+accum[2]/accum[3]))

def main():
    train,val=data('train'),data('val');area=np.load(CACHE/'features.npy')[:,0];raw=[]
    for seed in SEEDS:
        f=OUT/str(seed);m,o=init(seed,'mps')
        for e in range(2,END+1):
            ids,_,_,_,_,refs=prepare(seed,e,area)
            with np.load(f/f'trace-{e:02}.npz') as tr: pos=tr['positions'];before=tr['random_tiles'];after=tr['selected_tiles']
            actual=ids.copy();actual[pos]=after
            rr=rng(seed,e,9121);changed=np.unique(pos[before!=after]//BS)
            take=set(changed)
            ref=[batch(train,r,True) for r in refs]
            ag=rng(seed,e,77)
            for b in range(N//BS):
                a=(ag.random()<.5,ag.random()<.5,torch.tensor((ag.uniform(-1,1,(BS,1,1,1)).astype('float32')*.5),device='mps'))
                sl=slice(b*BS,(b+1)*BS);step=(e-1)*135+b+1
                if b in take:
                    other=copy.deepcopy(m);oo=torch.optim.AdamW(other.parameters());oo.load_state_dict(copy.deepcopy(o.state_dict()))
                    update(other,oo,train,ids[sl],a,step)
                    fixed={n:t.clone() for n,t in m.named_buffers()}
                    panels=ref;alternative=probe(other,panels)+[native_loss(other,val)]
                    for n,t in other.named_buffers():t.copy_(fixed[n])
                    alt_fixed=native_loss(other,val)
                update(m,o,train,actual[sl],a,step)
                if b in take:
                    chosen=probe(m,panels)+[native_loss(m,val)]
                    live={n:t.clone() for n,t in m.named_buffers()}
                    for n,t in m.named_buffers():t.copy_(fixed[n])
                    chosen_fixed=native_loss(m,val)
                    for n,t in m.named_buffers():t.copy_(live[n])
                    raw.append(dict(seed=seed,epoch=e,batch=b,loss_gain=(np.array(alternative)-chosen).tolist(),fixed_bn_gain=alt_fixed-chosen_fixed))
            truth=torch.load(f/f'early-{e:02}.pt',map_location='cpu',weights_only=True)
            err=max(float((v.cpu()-truth[k]).abs().max()) for k,v in m.state_dict().items())
            print('replay',seed,e,len(take),err,flush=True)
            if err>1e-5:raise ValueError('counterfactual path drift')
    (OUT/'replay.json').write_text(json.dumps(raw))
if __name__=='__main__': main()
