"""Replay archived one-tile interventions. Compare raw gradients, conditioned steps,
actual AdamW updates and counterfactual predictions with exchanged BatchNorm buffers.
"""
import copy
import torch.nn.functional as F
from shared import *
from core import Tiles
from evaluate import ZERO, RES


def buffers(model):
    return {name: value.detach().clone() for name,value in model.named_buffers()}


def restore_buffers(model, saved):
    for name,value in model.named_buffers():
        value.copy_(saved[name])


@torch.inference_mode()
def probe_panel(model, val, ids, threshold):
    model.eval()
    y=torch.from_numpy(val.y[ids]).to('mps').bool()
    z=logits(model,val.inputs(ids))
    p=z.sigmoid()
    detected=(torch.round(z*RES)+ZERO)>threshold
    return np.array([float(p[y].mean()), float(p[~y].mean()),
                     float(detected[y].float().mean()), float(detected[~y].float().mean())])


def advance(model,opt,d,batch,col):
    model.train()
    opt.zero_grad(set_to_none=True)
    target=torch.from_numpy(d.y[batch]).to('mps').float()
    z=logits(model,d.inputs(batch))
    z.retain_grad()
    bce=F.binary_cross_entropy_with_logits(z,target,reduction='none').mean((1,2))
    p=z.sigmoid()
    dice=1-(2*(p*target).sum((1,2))+1)/(p.sum((1,2))+target.sum((1,2))+1)
    (bce+dice).mean().backward()
    g=vector(model,grad=True)
    dz=z.grad[col].detach().abs()*len(batch)
    mask=target[col].bool()
    tile=[float(bce[col].detach()),float(dice[col].detach()),int(mask.sum()),
          float(dz[mask].sum()),float(dz[~mask].sum()),float(p[col][mask].detach().mean())]
    opt.step()
    return g,vector(model),buffers(model),tile


def validation_gradient(model, checkpoint_state, val, view):
    model.load_state_dict(checkpoint_state)
    model.eval()
    model.zero_grad(set_to_none=True)
    z=logits(model,val.inputs(view)).sigmoid()
    y=torch.from_numpy(val.y[view]).to('mps').bool()
    (z[y].mean()-z[~y].mean()).backward()
    return vector(model,grad=True)


def run():
    d,_,_,_,_=parts()
    val=Tiles('val')
    for pair in PAIRS:
        r=run_pair(pair)[0]; seed,warm=r['seed'],r['warm']
        dest=OUT/f'steps-{seed}.npz'
        if dest.exists():
            with np.load(dest) as previous:
                if 'attribution' in previous:
                    continue
        ck=checkpoint(CK/f'warm-{seed}-{warm}.pt')
        m0,o0=create(seed); m1,o1=create(seed)
        layout=schema(m0); old=state_vector(ck['m'],layout)
        archived=read(ART/f'one-step-{seed}-{warm}-0.25.json')['trials']
        threshold=read(ART/f'warm-{seed}.json')[warm-1]['threshold']
        schedules=[np.load(ART/a['label']/f'epoch-{warm+1}.npz')['batches'] for a in pair]
        ids=ck['o']['param_groups'][0]['params']
        b2=ck['o']['param_groups'][0]['betas'][1]; eps=ck['o']['param_groups'][0]['eps']
        second=np.concatenate([ck['o']['state'][i]['exp_avg_sq'].numpy().ravel() for i in ids])
        times={int(ck['o']['state'][i]['step']) for i in ids}
        assert len(times)==1
        correction=1-b2**(times.pop()+1)
        geometry=[]; predictions=[]; tiles=[]; fidelity=[]; coords=[]; attribution=[]
        starts=np.cumsum([0]+[size for _,size,_,_ in layout[:-1]])
        panel_grad={}
        for j,trial in enumerate(archived):
            ia,ib=[arm['id'] for arm in trial['arms']]
            row,col=np.argwhere(schedules[0][:,:4]==ia)[0]
            assert schedules[1][row,col]==ib
            view=trial['probe_ids']
            key=tuple(view)
            if key not in panel_grad:
                panel_grad[key]=validation_gradient(m0,ck['m'],val,view)
            results=[]
            for k,(model,opt) in enumerate([(m0,o0),(m1,o1)]):
                model.load_state_dict(ck['m'])
                opt.load_state_dict(copy.deepcopy(ck['o']))
                for pg in opt.param_groups:
                    pg['lr']=.000075
                batch=schedules[0][row].copy()
                batch[col]=[ia,ib][k]
                torch.manual_seed(seed*10000+j)
                results.append(advance(model,opt,d,batch,col))
            (ga,wa,ba,ta),(gb,wb,bb,tb)=results
            def current_only(g):
                # Remove the prior first moment, retaining the actual second-moment
                # scaling. A constant common scalar does not affect cosine angles.
                return g/(np.sqrt((b2*second+(1-b2)*g*g)/correction)+eps)
            ua,ub=wa-old,wb-old
            attribution.append(np.add.reduceat(np.multiply(panel_grad[key],ub-ua,dtype=np.float64),starts))
            geometry.append([moments(ga,gb,layout),moments(current_only(ga),current_only(gb),layout),
                             moments(ua,ub,layout)])
            pred=[]
            for model in (m0,m1):
                for buf in (ba,bb):
                    restore_buffers(model,buf)
                    pred.append(probe_panel(model,val,view,threshold))
            predictions.append(pred); tiles.append([ta,tb]); coords.append([ia,ib,row,col])
            err_loss=max(abs(sum(t[:2])-a['loss']) for t,a in zip([ta,tb],trial['arms']))
            err_prob=max(abs(pred[k][:2]-a['after']).max() for k,a in zip([0,3],trial['arms']))
            fidelity.append([err_loss,err_prob])
            if seed==run_pair(PAIRS[0])[0]['seed'] and j==0:
                np.savez_compressed(OUT/'coordinate-example.npz',before=old,random_gradient=ga,
                                    selected_gradient=gb,random_update=ua,selected_update=ub)
        np.savez_compressed(dest,geometry=geometry,predictions=predictions,tiles=tiles,
                            fidelity=fidelity,coordinates=coords,attribution=attribution)
        print(seed,'trials',len(tiles),'max abs replay errors',np.max(fidelity,axis=0),flush=True)


if __name__=='__main__':
    run()
