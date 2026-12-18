"""Replay epoch-2 decisions against a fair lottery, keeping each later minibatch fixed."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

import train_transfer as run

ROOT = Path(__file__).resolve().parent
HORIZONS = (0, 8, 32)


def augmentations(seed,epoch):
    ag=run.fit.rng(seed,epoch,77)
    return [(ag.random()<.5,ag.random()<.5,torch.tensor(
            ag.uniform(-1,1,(run.fit.BS,1,1,1)).astype('float32')*.5,device='mps'))
            for _ in range(run.BATCHES)]


def schedule(seed,epoch,area):
    log=json.loads((ROOT/str(seed)/f'epoch-{epoch:02}.json').read_text())
    base=run.fit.prepare(seed,epoch,area)[0].reshape(run.BATCHES,run.fit.BS)
    ranked=base.copy()
    events={}
    for pair in log['pairs']:
        first,second=pair['batches']
        assert 0<=first<second<run.BATCHES and first not in events
        pol=pair['arms']['ranked']
        assert pol['picked']==int(np.argmax([r['score'] for r in pol['offers']]))
        for batch,r in zip((first,second),pol['offers']):
            np.testing.assert_array_equal(r['base_ids'],base[batch])
            assert np.count_nonzero(np.asarray(r['selected_ids'])!=base[batch])==1
        slot=pol['picked']
        ranked[pair['batches'][slot]]=pol['offers'][slot]['selected_ids']
        events[first]=pair
    assert np.count_nonzero(ranked!=base)==len(events)
    return ranked,events


def hash_model(m):
    digest=hashlib.sha256()
    for value in m.state_dict().values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def vectors(model):
    groups=defaultdict(list)
    for name,p in model.named_parameters():
        groups[name.split('.')[0]].append(p.detach())
    return {k:parameters_to_vector(v) for k,v in groups.items()}


@torch.no_grad()
def drift(ranked,other,pre):
    """Coordinate gap plus direction cosine of displacements from the shared prestate."""
    a,b=vectors(ranked),vectors(other)
    result={}
    for k in pre:
        u,v=a[k]-pre[k],b[k]-pre[k]
        norms=torch.stack((u.norm(),v.norm(),(u-v).norm(),torch.dot(u,v))).cpu().tolist()
        an,bn,gap,dot=norms
        result[k]=dict(ranked_distance=an,other_distance=bn,branch_gap=gap,
                      update_cosine=dot/(an*bn) if an and bn else None)
    return result


def one_fork(pre,record,schedule,aug,train,val):
    first,second=record['batches']
    choice=record['arms']['ranked']
    offers=choice['offers']
    other_schedule=schedule.copy()
    picked=choice['picked']
    other_schedule[record['batches'][picked]]=offers[picked]['base_ids']
    other_schedule[record['batches'][1-picked]]=offers[1-picked]['selected_ids']
    assert np.flatnonzero((other_schedule!=schedule).any(axis=1)).tolist()==[first,second]
    left=run.replica(*pre)
    right=run.replica(*pre)
    start_weights=vectors(pre[0])
    outcome={}
    for b in range(first,second+HORIZONS[-1]+1):
        step=run.BATCHES+b+1
        run.update(*left,train,schedule[b],aug[b],step)
        run.update(*right,train,other_schedule[b],aug[b],step)
        h=b-second
        if h in HORIZONS:
            loss_a,rec_a=run.native_metrics(left[0],val)
            loss_b,rec_b=run.native_metrics(right[0],val)
            outcome[str(h)]=dict(ranked_loss=loss_a,other_loss=loss_b,ranked_recall=rec_a,other_recall=rec_b,
                    loss_advantage_over_lottery=(loss_b-loss_a)/2,
                    recall_advantage_over_lottery_pp=50*(rec_a-rec_b),
                    parameter_blocks=drift(left[0],right[0],start_weights),ranked_hash=hash_model(left[0]))
    return dict(batches=[first,second],picked=picked,predicted_gap=offers[picked]['score']-offers[1-picked]['score'],
                observed=outcome)


def run_seed(seed,train,val,features):
    state=run.fit.init(seed,'mps')
    expected=defaultdict(set)
    records=[]
    verified=0
    for e in range(2,6):
        sched,pairs=schedule(seed,e,features[:,0]);aug=augmentations(seed,e)
        if e==2:
            total=len(pairs)
        for b in range(run.BATCHES):
            if e==2 and b in pairs and pairs[b]['batches'][1]+HORIZONS[-1]<run.BATCHES:
                row=one_fork(state,pairs[b],sched,aug,train,val)
                records.append(row)
                for h in HORIZONS:
                    future=row['batches'][1]+h
                    expected[future].add(row['observed'][str(h)]['ranked_hash'])
            run.update(*state,train,sched[b],aug[b],(e-1)*run.BATCHES+b+1)
            if e==2 and b in expected:
                assert expected[b]=={hash_model(state[0])},f'epoch-2 ranked fork differs at batch {b}'
                verified+=1
    checkpoint=torch.load(ROOT/str(seed)/'ranked-05.pt',weights_only=True,map_location='cpu')
    actual=state[0].state_dict()
    differences={key:float((actual[key].cpu()-value).abs().max()) for key,value in checkpoint.items()}
    max_error=max(differences.values())
    if max_error!=0:
        raise RuntimeError(f'Seed {seed} canonical epoch-5 replay differs from archive: {max_error}')
    result=dict(seed=seed,total_epoch2_pairs=total,eligible=len(records),excluded_for_horizon=total-len(records),
                canonical_distinct_checkpoints_verified=verified,checkpoint_epoch=5,checkpoint_max_coordinate_error=max_error,
                bn_buffer_and_weight_tensors_compared=len(differences),records=records)
    run.atomic_json(ROOT/f'retention-{seed}.json',result)
    print(seed,total,len(records),max_error,flush=True)


def summarize(rows):
    result={}
    for horizon in HORIZONS:
        sub=[row['observed'][str(horizon)] for row in rows]
        metrics={}
        for key in ('loss_advantage_over_lottery','recall_advantage_over_lottery_pp'):
            x=np.array([r[key] for r in sub])
            metrics[key]=dict(mean=float(x.mean()),median=float(np.median(x)),positive=int((x>0).sum()),
                              negative=int((x<0).sum()),zero=int((x==0).sum()))
        result[str(horizon)]=metrics
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,choices=run.SEEDS,default=run.SEEDS)
    args=parser.parse_args()
    run.fit.RUNS=run.STORAGE
    train,val=run.fit.data('train'),run.fit.data('val');ft=np.load(run.fit.CACHE/'features.npy')
    for seed in args.seeds:
        run_seed(seed,train,val,ft)
    if all((ROOT/f'retention-{s}.json').is_file() for s in run.SEEDS):
        data=[json.loads((ROOT/f'retention-{s}.json').read_text()) for s in run.SEEDS]
        metrics={str(row['seed']):summarize(row['records']) for row in data}
        flat=[r for d in data for r in d['records']]
        summary=dict(seeds=list(run.SEEDS),eligible_pairs=len(flat),all_epoch2_pairs=sum(d['total_epoch2_pairs'] for d in data),
            reference='expected 50:50 independent lottery between these two offers from the same pre-first state',
            horizons_shared_updates=list(HORIZONS),width_of_final_FPR=.006,validation_originals=len(val[0]),
            seeds_conditional=metrics,pooled_per_pair=summarize(flat),
            average_of_seed_means={str(h):{key:float(np.mean([w[str(h)][key]['mean'] for w in metrics.values()]))
                     for key in ('loss_advantage_over_lottery','recall_advantage_over_lottery_pp')} for h in HORIZONS},
            warning='Overlapping forward windows, shared validation photographs and shared starting trajectories. Pairs are dependent.')
        run.atomic_json(ROOT/'retention.json',summary)


if __name__=='__main__':
    main()
