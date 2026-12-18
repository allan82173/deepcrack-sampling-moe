"""Paired prospective study of predicted transfer to twelve disjoint training originals."""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from reference import SEEDS, STORAGE
import estimator
import operating_loss
fit = estimator.fit
from replay import update, native_loss
sys.path.insert(0, str(ROOT.parent/'conditional-decoder'))
from bn_preview import image_arrays

ARMS = ('random','ranked')
ACTIVE = (2,4,12,24,40,54)
SNAPSHOTS = {5,15,30,*range(40,61)}
PANEL_SIZE = 12
BATCHES = fit.N//fit.BS


def atomic_json(path, obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    os.replace(tmp,path)


def proposals(seed, epoch, ids, hard, drop, positions, opts):
    """One substitution slot per offer; alternative IDs never conflict anywhere in the epoch."""
    rr=fit.rng(seed,epoch,6071)
    forbidden=set(map(int,hard)) | set(map(int,drop))
    eligible={}
    for batch in rr.permutation(BATCHES):
        batch=int(batch)
        for j in rr.permutation(np.flatnonzero(positions//fit.BS==batch)):
            choices=np.array([int(v) for v in opts[j] if int(v) not in forbidden],dtype=int)
            if not len(choices):
                continue
            options=rr.choice(choices,min(len(choices),2),replace=False)
            forbidden.update(map(int,options))
            base=ids[batch*fit.BS:(batch+1)*fit.BS].copy()
            slot=int(positions[j]%fit.BS)
            assert base[slot]==hard[j]
            alt=[]
            for option in options:
                batch_ids=base.copy()
                batch_ids[slot]=option
                alt.append(batch_ids)
            eligible[batch]=dict(slot=slot,j=int(j),base=base,alt=alt)
            break
    pairs=[]
    for start in range(0,BATCHES,15):
        offers=sorted(b for b in eligible if start<=b<start+15)
        pairs.extend(zip(offers[::2],offers[1::2]))
    return eligible,pairs


def replica(model,opt):
    other=copy.deepcopy(model)
    other_opt=torch.optim.AdamW(other.parameters())
    other_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    return other,other_opt


@torch.no_grad()
def native_metrics(model,ds):
    """Measure native BCE and thin recall at exactly 0.6% background FPR in the same passes."""
    model.eval()
    accum=torch.zeros(4,device='mps')
    hist=np.zeros((2,2048),dtype=np.int64)
    for off in range(0,len(ds[0]),5):
        positions=np.arange(off,min(off+5,len(ds[0])))
        x,y,t=fit.batch(ds,positions,True)
        with torch.autocast('mps',dtype=torch.float16):
            z,_=model(x)
        z=z.float()
        ring=(torch.nn.functional.max_pool2d(y[:,None],7,1,3)[:,0]-y).clamp_min(0)
        accum+=torch.stack([(torch.nn.functional.softplus(-z)*t).sum(),t.sum(),
                            (torch.nn.functional.softplus(z)*ring).sum(),ring.sum()])
        q=(z.sigmoid()*2047).round().to(torch.int16).cpu().numpy()
        for row,mask in enumerate([ds[1][positions]==0,ds[2][positions]>0]):
            hist[row]+=np.bincount(q[mask],minlength=2048)
    accum=accum.cpu().numpy()
    loss=float(.5*(accum[0]/accum[1]+accum[2]/accum[3]))
    cumulative=np.c_[hist[:,::-1].cumsum(axis=1)[:,::-1],np.zeros(2)]
    target=.006*cumulative[0,0]
    i=int(np.flatnonzero(cumulative[0]>=target)[-1])
    lower,upper=cumulative[:,i+1],cumulative[:,i]
    mix=(target-lower[0])/(upper[0]-lower[0])
    return loss,float((lower[1]+mix*(upper[1]-lower[1]))/cumulative[1,0])


def step_comparison(model,opt,ds,base,alt,augment,step,val,probe=None,detail=True):
    """Research-only labels on the two exact alternative optimizer transitions."""
    m0,o0=replica(model,opt)
    m1,o1=replica(model,opt)
    update(m0,o0,ds,base,augment,step)
    update(m1,o1,ds,alt,augment,step)
    l0,r0=native_metrics(m0,val)
    l1,r1=native_metrics(m1,val)
    result={'gain':l0-l1,'recall_gain':r1-r0}
    if detail:
        result['probe_live_gain']=native_loss(m0,probe)-native_loss(m1,probe) if probe is not None else None
        groups={}
        for (name,p0),p1 in zip(m0.named_parameters(),m1.parameters()):
            group=name.split('.')[0]
            groups.setdefault(group,[]).append((p0.detach()-p1.detach()).square().sum())
        ss={k:float(torch.stack(v).sum().cpu()) for k,v in groups.items()}
        result['actual_step_difference_norm']=float(np.sqrt(sum(ss.values())))
        result['actual_step_by_group']={k:float(np.sqrt(v)) for k,v in ss.items()}
        for dest in (m0,m1):
            with torch.no_grad():
                for buffer,original in zip(dest.buffers(),model.buffers()):
                    buffer.copy_(original)
        result['frozen_fixed_bn_gain']=native_loss(m0,val)-native_loss(m1,val)
        result['probe_fixed_bn_gain']=native_loss(m0,probe)-native_loss(m1,probe) if probe is not None else None
    return result


def score_offers(state,ds,eligible,batches,aug,step,panel,include_operating):
    m,o=state
    start=fit.tick()
    ref=estimator.reference_gradient(m,panel)
    anchor_seconds=fit.tick()-start
    start=fit.tick()
    secondary=operating_loss.reference_gradient(m,panel) if include_operating else None
    secondary_seconds=fit.tick()-start if include_operating else 0.
    offers=[]
    for b in batches:
        start=fit.tick()
        entry=eligible[b]
        candidates=estimator.score_many(m,o,ds,entry['base'],entry['alt'],aug[b],step,panel,reference=ref,extra_reference=secondary)
        scores=[r['score'] for r in candidates]
        winner=int(np.argmax(scores))
        selected=entry['alt'][winner]
        duration=fit.tick()-start
        offers.append(dict(base_ids=entry['base'].tolist(), selected_ids=selected.tolist(),
            alternative_tiles=[int(ids[entry['slot']]) for ids in entry['alt']], slot=entry['slot'],
            all_scores=scores,all_operating_scores=[r.get('operating_score') for r in candidates],
            seconds=duration,**candidates[winner]))
    return offers,anchor_seconds,secondary_seconds


def saved_seed(seed,train,native,val,features,last_epoch=60):
    dest=ROOT/str(seed)
    dest.mkdir(exist_ok=True)
    states={arm:fit.init(seed,'mps') for arm in ARMS}
    resume=dest/'resume.pt'
    start_epoch=2
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        for arm,(m,o) in states.items():
            m.load_state_dict(saved['states'][arm][0]);o.load_state_dict(saved['states'][arm][1])
        start_epoch=saved['epoch']+1
    for ep in range(start_epoch,last_epoch+1):
        active=ep in ACTIVE
        start=fit.tick()
        ids,drop,hard,pos,opts,_=fit.prepare(seed,ep,features[:,0])
        ag=fit.rng(seed,ep,77)
        aug=[(ag.random()<.5,ag.random()<.5,
              torch.tensor(ag.uniform(-1,1,(fit.BS,1,1,1)).astype('float32')*.5,device='mps')) for _ in range(BATCHES)]
        eligible,pairs=proposals(seed,ep,ids,hard,drop,pos,opts) if active else ({},[])
        first={a:(a,b) for a,b in pairs}
        common_seconds=fit.tick()-start
        coins=fit.rng(seed,ep,81351)
        fit_seconds={a:0. for a in ARMS}
        score_seconds={a:0. for a in ARMS}
        natural={a:0. for a in ARMS}
        applied={a:ids.copy() for a in ARMS}
        pair_records=[]
        later_audits={}
        audit_seconds=0.
        for b in range(BATCHES):
            step=(ep-1)*BATCHES+b+1
            if b in first:
                batches=first[b]
                # Same calls and same lottery regardless of model/validation outcomes.
                rand=int(coins.integers(2))
                start=fit.tick()
                forbid=set()
                for j in batches:
                    for order in [eligible[j]['base'],*eligible[j]['alt']]:
                        forbid.update(map(int,order//8))
                panel_ids=fit.rng(seed,ep,9816+b).choice(np.setdiff1d(np.arange(len(native[0])),list(forbid)),
                                                        PANEL_SIZE,replace=False)
                panel=fit.batch(native,panel_ids,True)
                panel_seconds=fit.tick()-start
                record=dict(batches=list(batches),panel_ids=panel_ids.tolist(),random_draw=rand,arms={},audit=[])
                for arm in (ARMS if (seed+ep+b)%2 else ARMS[::-1]):
                    offers,anchor,secondary_seconds=score_offers(states[arm],train,eligible,batches,aug,step,panel,arm=='ranked')
                    audit_seconds+=secondary_seconds
                    compare_start=fit.tick()
                    picked=int(np.argmax([u['score'] for u in offers])) if arm=='ranked' else rand
                    bb=batches[picked]
                    applied[arm][bb*fit.BS:(bb+1)*fit.BS]=offers[picked]['selected_ids']
                    chooser_seconds=fit.tick()-compare_start
                    overhead=panel_seconds+anchor+chooser_seconds
                    equal=overhead+sum(u['seconds'] for u in offers)
                    score_seconds[arm]+=equal
                    natural[arm]+=equal if arm=='ranked' else overhead+offers[picked]['seconds']
                    record['arms'][arm]=dict(picked=picked,offers=offers,anchor_seconds=anchor,
                                            panel_seconds=panel_seconds,chooser_seconds=chooser_seconds,operating_anchor_seconds=secondary_seconds)
                audit_start=fit.tick()
                probe=tuple(x[panel_ids] for x in native) if not pair_records else None
                for k,bb in enumerate(batches):
                    offer=record['arms']['ranked']['offers'][k]
                    actual=step_comparison(*states['ranked'],train,eligible[bb]['base'],
                        np.array(offer['selected_ids']),aug[bb],step,val,probe,True)
                    actual['frozen_recall_gain']=actual.pop('recall_gain')
                    actual['chronological_recall_gain']=actual['frozen_recall_gain'] if k==0 else None
                    actual['frozen_gain']=actual.pop('gain')
                    actual['chronological_gain']=actual['frozen_gain'] if k==0 else None
                    record['audit'].append(actual)
                    if k==1:later_audits[bb]=(record,offer)
                audit_seconds+=fit.tick()-audit_start
                pair_records.append(record)
            if b in later_audits:
                start=fit.tick()
                record,offer=later_audits.pop(b)
                downstream=step_comparison(*states['ranked'],train,
                    eligible[b]['base'],np.array(offer['selected_ids']),aug[b],step,val,detail=False)
                record['audit'][1].update(chronological_gain=downstream['gain'],chronological_recall_gain=downstream['recall_gain'])
                audit_seconds+=fit.tick()-start
            for arm in (ARMS if (b+seed+ep)%2 else ARMS[::-1]):
                start=fit.tick()
                update(*states[arm],train,applied[arm][b*fit.BS:(b+1)*fit.BS],aug[b],step)
                fit_seconds[arm]+=fit.tick()-start
        assert not later_audits
        for arm in ARMS:
            assert int(np.sum(applied[arm]!=ids))==len(pairs)
            assert np.array_equal(np.sort(np.bincount(applied[arm],minlength=fit.N)),
                                  np.sort(np.bincount(ids,minlength=fit.N)))
        log=dict(seed=seed,epoch=ep,pairs=pair_records,active=active,hard_slots=len(hard),
                 eligible=len(eligible),changed_slots={a:len(pairs) for a in ARMS},unique_tiles=len(set(ids)),
                 selection_seconds=score_seconds,natural_selection_seconds=natural,common_seconds=common_seconds,
                 fit_seconds=fit_seconds,audit_seconds=audit_seconds)
        atomic_json(dest/f'epoch-{ep:02}.json',log)
        current={}
        for arm,(m,o) in states.items():
            weights={n:v.detach().cpu() for n,v in m.state_dict().items()}
            current[arm]=(weights,o.state_dict())
            if ep in SNAPSHOTS:
                tmp=dest/f'{arm}-{ep:02}.part'
                torch.save(weights,tmp);os.replace(tmp,dest/f'{arm}-{ep:02}.pt')
        tmp=dest/'resume.part'
        torch.save(dict(epoch=ep,states=current),tmp);os.replace(tmp,resume)
        if active or ep%5==0:
            print(seed,ep,len(pairs),{a:round(v,2) for a,v in fit_seconds.items()},
                  {a:round(v,2) for a,v in score_seconds.items()},round(audit_seconds,2),flush=True)


def main():
    fit.RUNS=STORAGE
    train,val=fit.data('train'),fit.data('val')
    native=image_arrays(train,json.loads((ROOT.parent/'manifest.json').read_text()))
    features=np.load(fit.CACHE/'features.npy')
    for seed in SEEDS:
        saved_seed(seed,train,native,val,features)
    (ROOT/'train.complete').write_text('Three fresh paired trajectories complete.\n')

if __name__=='__main__':
    main()
