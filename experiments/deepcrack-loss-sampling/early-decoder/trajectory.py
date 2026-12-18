from train import *
from torch.nn.utils import parameters_to_vector

def warm_audit(seed):
    ds=data('train');torch.manual_seed(seed);m=UNet().to('mps');m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    base=rng(seed,1,9).permutation(N);ag=rng(seed,1,77)
    folder=OUT/str(seed)
    groups=json.loads((folder/'groups.json').read_text())
    idx=torch.tensor(np.load(folder/'coordinate-ids.npy'),device='mps')
    stats=[];co=[];elapsed=0
    last=parameters_to_vector(m.parameters()).detach()
    for b in range(135):
        a=(ag.random()<.5,ag.random()<.5,torch.tensor((ag.uniform(-1,1,(BS,1,1,1)).astype('float32')*.5),device='mps'))
        t=tick();x,y=aug(*batch(ds,base[b*BS:(b+1)*BS]),a);opt.zero_grad(set_to_none=True)
        step=b+1
        opt.param_groups[0]['lr']=.001*min(1,step/100)*(1+np.cos(np.pi*max(0,step-100)/8000))/2
        with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
        (loss_terms(z.float(),y)[0].mean()*LOSS_SCALE).backward();torch._foreach_mul_([p.grad for p in m.parameters()],1/LOSS_SCALE);opt.step();elapsed+=tick()-t
        now=parameters_to_vector(m.parameters()).detach();delta=now-last;last=now
        v=delta.cpu().numpy();stats.append([v[lo:hi]@v[lo:hi] for lo,hi in groups.values()]);co.append(delta[idx].cpu().numpy())
    target=torch.load(RUNS/f'{seed}-warm.pt',weights_only=False,map_location='cpu')['model']
    err=max(float((v.cpu()-target[k]).abs().max()) for k,v in m.state_dict().items())
    np.savez_compressed(folder/'warm-audit.npz',sqnorm=stats,updates=co)
    return dict(seconds=elapsed,max_error=err)

def load_state(f,names):
    sd=torch.load(f,weights_only=True,map_location='cpu')
    return np.concatenate([sd[n].numpy().flatten() for n in names])

def main():
    results={}
    for seed in SEEDS:
        f=OUT/str(seed);groups=json.loads((f/'groups.json').read_text());names=[k for k,p in UNet().named_parameters()]
        warm=torch.load(RUNS/f'{seed}-warm.pt',weights_only=False,map_location='cpu')['model'];origin=np.concatenate([warm[n].numpy().ravel() for n in names])
        ix=np.load(f/'coordinate-ids.npy');prev=np.stack([origin[ix],origin[ix]])
        coordinates=0.;series=[];detail=[];windows={'changed':[],'unchanged_early':[],'same_after':[]}
        for e in range(2,61):
            states=np.asarray([load_state(f/f'{p}-{e:02}.pt',names) for p in ARMS])
            delta=states-origin
            series.append(dict(epoch=e,gap=float(np.linalg.norm(states[1]-states[0])), displacement_cos=float((delta[0]@delta[1])/np.linalg.norm(delta[0])/np.linalg.norm(delta[1])),block_rms={g:float(np.sqrt(np.mean((states[1,a:b]-states[0,a:b])**2))) for g,(a,b) in groups.items()}))
            with np.load(f/f'trace-{e:02}.npz') as z:
                change=np.zeros(135,int);np.add.at(change,z['positions']//16,(z['random_tiles']!=z['selected_tiles']).astype(int))
                s=z['stats'].astype(float)
                pred=prev+z['updates'].sum(0,dtype='float64')
                coordinates=max(coordinates,float(np.max(abs(pred-states[:,ix]))));prev=states[:,ix]
                assert s.shape==(135,len(groups),4)
                for b,stats in enumerate(s):
                    n0,n1,uv,d2=stats.sum(0); cos=uv/np.sqrt(n0*n1) if n0*n1 else np.nan
                    k='same_after' if e>END else 'changed' if change[b] else 'unchanged_early'
                    windows[k].append([cos,np.sqrt(d2)])
                mask=s[:,:,-1].sum(1)
                valid=s[:,:,:2].prod(2)>0
                blockcos=np.divide(s[:,:,2],np.sqrt(s[:,:,:2].prod(2)),out=np.full_like(s[:,:,2],np.nan),where=valid)
                detail.append(dict(epoch=e,median_block_update_cos=np.nanmedian(blockcos[:-1],axis=0).tolist(),total_step_gap=float(np.sqrt(mask).sum())))
        epwindows={}
        for key,rows in windows.items():
            v=np.array(rows);epwindows[key]=dict(n=len(v),cos=float(np.nanmedian(v[:,0])),sum_gap=float(v[:,1].sum()))
        prior=load_state(RUNS/f'{seed}-hard'/'weights-60.pt',names)
        results[seed]=dict(warm=warm_audit(seed),epochs=series,batch_by_epoch=detail,windows=epwindows,coordinate_max_error=coordinates,baseline_original_rms=float(np.sqrt(np.mean((states[0]-prior)**2))))
    (OUT/'trajectory.json').write_text(json.dumps(results,allow_nan=False))
if __name__=='__main__':main()
