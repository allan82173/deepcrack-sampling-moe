"""Counterfactual same-slot candidate ranking on real checkpoints, holding the Adam state fixed."""
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn import functional as F
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from study import SEEDS,RUNS,CACHE,N,BS,LOSS_SCALE,UNet,batch,data,loss_terms,rng

def balanced(m,panel):
    x,y,t=panel
    with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
    z=z.float()
    ring=(F.max_pool2d(y[:,None],7,1,3)[:,0]-y).clamp_min(0)
    return .5*((F.softplus(-z)*t).sum()/t.sum().clamp_min(1)+(F.softplus(z)*ring).sum()/ring.sum().clamp_min(1))

def vec(gs):
    return torch.cat([g.flatten().float() for g in gs])
def grad(loss,params,retain=False):
    return vec(torch.autograd.grad(loss*LOSS_SCALE,params,retain_graph=retain)).detach()/LOSS_SCALE

def stage(seed,epoch):
    train,val=data('train'),data('val')
    ft=np.load(CACHE/'features.npy')
    state=RUNS/f'{seed}-warm.pt' if epoch==1 else OUT/f'{seed}-state-{epoch}.pt'
    ck=torch.load(state,map_location='cpu',weights_only=False)
    assert ck['epoch']==epoch
    bank,cache,last=ck['bank']
    # Use the same precomputed difficulty scores as the 60-epoch comparison.
    with np.load(RUNS/f'{seed}-guided'/f'select-{epoch+1:02}.npz') as f:
        cs,score,panels=f['candidates'],f['scores'],f['reference']
    hi=score>=np.quantile(score,.75)
    bands=np.searchsorted(np.quantile(score[hi],[.25,.5,.75]),score[hi])
    pool=cs[hi];base=rng(seed,epoch+1,9).permutation(N); pos=np.argsort(base)
    rr=rng(seed,epoch,977)
    slots=[];parents=set()
    for orig in rr.permutation(cs[~hi]):
        if orig//8 in parents or last[orig]!=epoch:continue
        eligible=(last[pool]==epoch)&(pool//8!=orig//8)&(pos[pool]//BS!=pos[orig]//BS)&(abs(ft[pool,0]/ft[orig,0]-1)<=.05)
        groups=[pool[eligible&(bands==k)] for k in range(4)]
        choices=[a for a in groups if len(a)>=3]
        if not choices:continue
        c=rr.choice(choices[rr.integers(len(choices))],3,replace=False)
        slots.append((int(orig),c));parents.add(orig//8)
        if len(slots)==16:break
    m=UNet().to('mps')
    params=list(m.out.parameters())+list(m.dec[-1].parameters())
    opt=torch.optim.AdamW(m.parameters())
    m.load_state_dict(ck['model']);opt.load_state_dict(copy.deepcopy(ck['opt']))
    norm=vec([opt.state[p]['exp_avg_sq'] for p in params]).sqrt()+1e-8
    refs=[]
    for panel in panels:
        m.eval()
        refs.append(grad(balanced(m,batch(train,panel,True)),params)/norm)
    refs=torch.stack(refs)
    ag=rng(seed,epoch+1,77)
    aug=[(ag.random()<.5,ag.random()<.5,ag.uniform(-.5,.5,(BS,1,1,1)).astype('float32')) for _ in range(N//BS)]
    result=[]
    for orig,c in slots:
        ib,slot=divmod(int(pos[orig]),BS)
        ids=base[ib*BS:(ib+1)*BS].copy()
        # Native validation photos never enter the scoring reference groups.
        v_ids=rr.choice(len(val[0]),8,replace=False);vpanel=batch(val,v_ids,True)
        fx,fy,d=aug[ib];dose=torch.tensor(d,device='mps')
        preds=[];live=[];frozen=[]
        for tile in [orig,*c]:
            m.load_state_dict(ck['model']);opt.load_state_dict(copy.deepcopy(ck['opt']))
            # Each alternative starts the very next step from the same actual optimizer state.
            step=epoch*135+1
            opt.param_groups[0]['lr']=.001*(1+np.cos(np.pi*(step-100)/8000))/2
            opt.zero_grad(set_to_none=True);m.train();ids[slot]=tile
            x,y=batch(train,ids)
            if fx:x=x.flip([-1]);y=y.flip([-1])
            if fy:x=x.flip([-2]);y=y.flip([-2])
            x=(x*(1+.2*dose)+.08*dose).clamp(0,1)
            with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
            loss=loss_terms(z.float(),y)[0]
            fresh=grad(loss[slot],params,True)
            stale=torch.tensor(cache[tile],device='mps')
            preds.append(torch.stack((refs[:,:17]@stale,refs[:,:17]@fresh[:17],refs@fresh)).cpu().numpy())
            (loss.mean()*LOSS_SCALE).backward()
            torch._foreach_mul_([p.grad for p in m.parameters()],1/LOSS_SCALE)
            opt.step();m.eval()
            with torch.no_grad():
                live.append(float(balanced(m,vpanel)))
                for k,b in m.named_buffers(): b.copy_(ck['model'][k])
                frozen.append(float(balanced(m,vpanel)))
        pred=np.asarray(preds)
        result.append(dict(original=orig,candidates=c.tolist(),validation=v_ids.tolist(),scores=(pred[1:]-pred[0]).min(2).tolist(),
                           gain=(live[0]-np.array(live[1:])).tolist(),fixed_bn_gain=(frozen[0]-np.array(frozen[1:])).tolist()))
    assert len(result)>0
    return result

def measure(rows,label):
    s=np.array([x['scores'] for x in rows]);y=np.array([x[label] for x in rows])
    rank=rankdata(s,axis=1)-2
    true=rankdata(y,axis=1)-2
    # Each row is a matched decision; candidates across incompatible slots are never compared.
    den=np.linalg.norm(rank,axis=1)*np.linalg.norm(true,axis=1)[:,None]
    rho=np.divide((rank*true[:,:,None]).sum(1),den,out=np.full_like(den,np.nan),where=den>0)
    take=s.argmax(1)
    top=y[np.arange(len(y))[:,None],take]
    return np.column_stack([np.nanmean(rho,0), (top==y.max(1)[:,None]).mean(0), (top-y.mean(1)[:,None]).mean(0)])

def main():
    allrows={};summary={}
    for seed in SEEDS:
        for e in (1,15,45):
            fn=OUT/f'probe-{seed}-{e}.json'
            if not fn.exists():
                rows=stage(seed,e);fn.write_text(json.dumps(rows))
            else: rows=json.loads(fn.read_text())
            allrows[f'{seed}-{e}']=rows
            summary[f'{seed}-{e}']={'n':len(rows),'live':measure(rows,'gain').tolist(),'fixed_bn':measure(rows,'fixed_bn_gain').tolist()}
            print(seed,e,summary[f'{seed}-{e}'],flush=True)
    rows=sum(allrows.values(),[]);summary['pooled']={lab:measure(rows,lab).tolist() for lab in ('gain','fixed_bn_gain')}
    rr=np.random.default_rng(9910);ci=[]
    for _ in range(1200):
        sample=[v[i] for v in allrows.values() for i in rr.integers(len(v),size=len(v))]
        ci.append(measure(sample,'gain')[:,0])
    ci=np.array(ci)
    summary['conditional_slot_bootstrap_rho']=np.quantile(ci,[.025,.975],axis=0).tolist()
    summary['paired_rho_delta_ci']=np.quantile(np.diff(ci,axis=1),[.025,.975],axis=0).tolist()
    (OUT/'gradient-results.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
