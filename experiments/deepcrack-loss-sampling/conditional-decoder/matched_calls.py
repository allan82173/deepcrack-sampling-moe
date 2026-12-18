"""Shuffle paid decoder calls within epoch thirds, preserving the learned policy's call quotas."""
import copy
import json
import os
from pathlib import Path
import numpy as np
import torch
import gate
from prospective import previous as fit, write_json, STORAGE
from reference import SEEDS
from replay import update

ROOT = Path(__file__).resolve().parent

def run(seed):
    dest=ROOT/str(seed)
    ds=fit.data('train')
    area=np.load(fit.CACHE/'features.npy')[:,0]
    m,o=fit.init(seed,'mps')
    first=2
    resume=dest/'randomgate-resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        m.load_state_dict(state['model'])
        o.load_state_dict(state['opt'])
        first=state['epoch']+1
    for ep in range(first,61):
        ids,drop,hard,pos,opts,refs=fit.prepare(seed,ep,area)
        used=np.isin(np.arange(fit.N),hard)
        added=hard.copy()
        panels=[fit.batch(ds,ref,True) for ref in refs] if ep<=5 else []
        rng=fit.rng(seed,ep,1331)
        aug=fit.rng(seed,ep,77)
        augments=[(aug.random()<.5,aug.random()<.5,
                   torch.tensor(aug.uniform(-1,1,(fit.BS,1,1,1)).astype('float32')*.5,device='mps')) for _ in range(135)]
        log=json.loads((dest/f'epoch-{ep:02}.json').read_text())
        ref_decisions={d['batch']:d for d in log['decisions'] if d['arm']=='gate'}
        all_calls=[]
        for group in range(3):
            segment=range(45*group,45*(group+1))
            eligible=[b for b in segment if b in ref_decisions and ref_decisions[b]['has_alternative']]
            quota=sum(ref_decisions[b]['invoked'] for b in eligible)
            priority=fit.rng(seed,ep,19427+group).permutation(list(segment)).tolist()
            calls=set([b for b in priority if b in eligible][:quota])
            if quota:
                original=(copy.deepcopy(m.state_dict()),copy.deepcopy(o.state_dict()),
                          copy.deepcopy(rng.bit_generator.state),used.copy(),added.copy())
            for attempt in range(20):
                if attempt:
                    m.load_state_dict(original[0]);o.load_state_dict(copy.deepcopy(original[1]))
                    rng.bit_generator.state=copy.deepcopy(original[2]);used[:]=original[3];added[:]=original[4]
                possible=[];actual=[]
                for b in segment:
                    order=ids[b*fit.BS:(b+1)*fit.BS].copy()
                    js=np.flatnonzero(pos//fit.BS==b) if ep<=5 else []
                    if len(js):
                        conditional_rng=copy.deepcopy(rng)
                        offered=gate.propose(js,hard,used,opts,rng)
                        if any(len(x)>1 for x in offered):
                            possible.append(b)
                            if b in calls:
                                scores=fit.select(m,o,ds,panels,order,js,hard,added,used,pos,opts,drop,augments[b],conditional_rng)
                                assert scores and rng.bit_generator.state==conditional_rng.bit_generator.state
                                actual.append(b)
                    update(m,o,ds,order,augments[b],(ep-1)*135+b+1)
                if len(actual)==quota:
                    all_calls.extend(actual)
                    break
                # Keep feasible calls and fill misses from the fixed random order. Replay the same state.
                pool=[b for b in priority if b in possible and b not in actual]
                assert len(pool)>=quota-len(actual)
                calls=set(actual+pool[:quota-len(actual)])
            else:
                raise RuntimeError(f'unfilled call budget {seed} {ep} {group}')
        assert len(set(added))==len(hard) and not np.intersect1d(drop,added).size
        if ep>5:assert np.array_equal(added,hard)
        assert len(all_calls)==sum(d['invoked'] for d in ref_decisions.values())
        sd={n:v.cpu() for n,v in m.state_dict().items()}
        write_json(dest/f'randomgate-epoch-{ep:02}.json',dict(seed=seed,epoch=ep,calls=all_calls,
            reference_calls=[b for b,d in ref_decisions.items() if d['invoked']],changed_slots=int(np.sum(added!=hard))))
        if ep in (5,60):torch.save(sd,dest/f'randomgate-{ep:02}.pt')
        tmp=resume.with_suffix('.part');torch.save(dict(epoch=ep,model=sd,opt=o.state_dict()),tmp);os.replace(tmp,resume)
        if ep<=5 or ep%10==0:print(seed,ep,len(all_calls),flush=True)
if __name__=='__main__':
    fit.RUNS=STORAGE
    for seed in SEEDS:run(seed)
    import sys
    sys.path.insert(0,str(ROOT))
    import endpoint
    assert Path(endpoint.__file__).resolve()==ROOT/"endpoint.py"
    endpoint.ARMS=('hard','early','gate','simple','randomgate')
    endpoint.main(suffix='-matched-calls')
