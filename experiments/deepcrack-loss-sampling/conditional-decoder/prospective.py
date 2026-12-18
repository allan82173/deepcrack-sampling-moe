"""Prospective three-policy training and same-prestate, single-step audits on held-out seeds."""
import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'early-decoder'))
import train as previous
from replay import native_loss, update
from reference import STORAGE, SEEDS
import gate

ARMS = ('hard', 'early', 'gate','simple')
SIMPLE=json.loads((ROOT/'simple-gate.json').read_text())['threshold']
previous.RUNS = STORAGE


def write_json(path, value):
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(value, allow_nan=False, default=lambda v: v.item()))
    os.replace(temporary, path)


def choose(arm, model, optimizer, arguments, generator, epoch, batch_id, baseline,
           slot_indices, hard, available, options, removed, positions, features, prior):
    """Return a decision record. Selection time excludes offline feature/label audits."""
    start = previous.tick()
    # With separate per-policy streams, a skipped call still consumes all of its
    # proposal draws. Applying the score must start with the same RNG state.
    scoring_generator = copy.deepcopy(generator)
    proposed = gate.propose(slot_indices, hard, available, options, generator)
    has_alternative = any(len(tiles) > 1 for tiles in proposed)
    audit_start = previous.tick()
    cheap = None
    if has_alternative:
        cheap = gate.cheap_features(epoch, batch_id, baseline, slot_indices, hard,
                                   proposed, removed, positions, features, prior)
    audit_finish = previous.tick()
    accepted = bool(has_alternative and (arm == 'early' or (cheap['batch_prior_loss'] < SIMPLE if arm=='simple' else gate.decide(cheap))))
    scored = []
    score_start = previous.tick()
    if accepted:
        scored = previous.select(model, optimizer, *arguments, scoring_generator)
        assert scoring_generator.bit_generator.state == generator.bit_generator.state
        # Later slots in a batch can lose an available option selected earlier.
        for j, choices, scores in scored:
            idx = int(np.where(slot_indices == j)[0][0])
            assert choices[0] == hard[j] and set(choices).issubset(proposed[idx])
            assert np.isfinite(scores).all()
    end = previous.tick()
    # Feature extraction for the unconditional arm is solely for shadow evaluation.
    elapsed = end - start - (audit_finish-audit_start if arm == 'early' else 0.)
    return dict(has_alternative=has_alternative, invoked=accepted, cheap=cheap,
                proposals=[a.tolist() for a in proposed], scores=scored,
                seconds=elapsed, gradient_seconds=end-score_start if accepted else 0.)


def seed_run(seed, last_epoch):
    destination = ROOT / str(seed)
    destination.mkdir(exist_ok=True)
    train_data, val = previous.data('train'), previous.data('val')
    features = np.load(previous.CACHE/'features.npy')
    states = {arm: previous.init(seed, 'mps') for arm in ARMS}
    resume = destination/'resume.pt'
    first = 2
    model_hash = hashlib.sha256((ROOT/'model.json').read_bytes()).hexdigest()
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        assert saved['model_sha256'] == model_hash
        for arm, (m, o) in states.items():
            m.load_state_dict(saved['states'][arm][0])
            o.load_state_dict(saved['states'][arm][1])
        first = saved['epoch'] + 1
    for epoch in range(first, last_epoch+1):
        start = previous.tick()
        ids, removed, hard, positions, options, ref_ids = previous.prepare(seed, epoch, features[:,0])
        common_seconds = previous.tick()-start
        active = epoch <= previous.END
        panel_start = previous.tick()
        panels = [previous.batch(train_data, p, True) for p in ref_ids] if active else []
        panel_seconds = previous.tick()-panel_start if active else 0.
        prior_start = previous.tick()
        prior = gate.lossbank(seed, epoch, STORAGE) if active else None
        prior_seconds = previous.tick()-prior_start if active else 0.
        aug_rng = previous.rng(seed, epoch, 77)
        decision_rng = {arm: previous.rng(seed, epoch, 1331) for arm in ('early','gate','simple')}
        added = {arm: hard.copy() for arm in ARMS}
        used = {arm: np.isin(np.arange(previous.N), hard) for arm in ARMS}
        fits = {arm: 0. for arm in ARMS}
        selections = dict(hard=0., early=panel_seconds, gate=panel_seconds+prior_seconds,simple=panel_seconds+prior_seconds)
        gradients = {arm: 0. for arm in ARMS}
        labels, decisions = [], []
        for b in range(previous.N//previous.BS):
            sl = slice(b*previous.BS,(b+1)*previous.BS)
            base = ids[sl]
            fx,fy = aug_rng.random()<.5, aug_rng.random()<.5
            dose = torch.tensor(aug_rng.uniform(-1,1,(previous.BS,1,1,1)).astype('float32')*.5,device='mps')
            augmentation = (fx,fy,dose)
            orders = {arm:base.copy() for arm in ARMS}
            slot_indices = np.flatnonzero(positions//previous.BS==b)
            pre = {}
            if active and len(slot_indices):
                for arm in ('early','gate','simple'):
                    m,o=states[arm]
                    args=(train_data,panels,orders[arm],slot_indices,hard,added[arm],
                          used[arm],positions,options,removed,augmentation)
                    info=choose(arm,m,o,args,decision_rng[arm],epoch,b,base,slot_indices,hard,
                                used[arm],options,removed,positions,features,prior)
                    pre[arm]=info
                    selections[arm]+=info['seconds']
                    gradients[arm]+=info['gradient_seconds']
                    decisions.append(dict(arm=arm, batch=b, slots=slot_indices.tolist(),
                        has_alternative=info['has_alternative'], invoked=info['invoked'],
                        changed=int((orders[arm]!=base).sum()), proposals=info['proposals'],
                        decoder_scores=info['scores'], cheap=info['cheap'],
                        selection_seconds=info['seconds'], gradient_seconds=info['gradient_seconds']))
            audit = bool(np.any(orders['early']!=base))
            step=(epoch-1)*135+b+1
            if audit:
                m,o=states['early']
                alternative=copy.deepcopy(m)
                alt_opt=torch.optim.AdamW(alternative.parameters())
                alt_opt.load_state_dict(copy.deepcopy(o.state_dict()))
                update(alternative,alt_opt,train_data,base,augmentation,step)
                random_loss=native_loss(alternative,val)
                del alternative,alt_opt
            # Cycle which arm trains first to dilute ordering/load effects.
            rotation=(b+epoch+seed)%len(ARMS)
            for arm in ARMS[rotation:]+ARMS[:rotation]:
                start=previous.tick()
                update(*states[arm],train_data,orders[arm],augmentation,step)
                fits[arm]+=previous.tick()-start
            if audit:
                info=pre['early']
                selected_loss=native_loss(states['early'][0],val)
                labels.append(dict(seed=seed,epoch=epoch,batch=b,cheap=info['cheap'],
                    rich=gate.rich_features(epoch,b,info['cheap'],info['scores'],hard,features,prior),
                    y=random_loss-selected_loss, hard_loss=random_loss, early_loss=selected_loss,
                    changed_slots=int(np.sum(orders['early']!=base))))
        for arm in ARMS:
            assert len(np.unique(added[arm]))==len(hard) and not np.intersect1d(removed,added[arm]).size
            assert np.array_equal(added[arm],hard) or (active and arm!='hard')
        # Write epoch artifacts before atomically checkpointing a resumable state.
        log=dict(seed=seed,epoch=epoch,model_sha256=model_hash,common_seconds=common_seconds,
            fit_seconds=fits,selection_seconds=selections,gradient_seconds=gradients,
            changed_slots={a:int((added[a]!=hard).sum()) for a in ARMS},
            hard_slots=len(hard),decisions=decisions,audits=labels,
            selected_ids={arm:added[arm].tolist() for arm in ARMS})
        write_json(destination/f'epoch-{epoch:02}.json',log)
        current={}
        for arm,(m,o) in states.items():
            sd={n:p.detach().cpu() for n,p in m.state_dict().items()}
            current[arm]=(sd,o.state_dict())
            if epoch in (5,60):
                tmp=destination/f'{arm}-{epoch:02}.part'
                torch.save(sd,tmp);os.replace(tmp,destination/f'{arm}-{epoch:02}.pt')
        tmp=destination/'resume.part'
        torch.save(dict(seed=seed,epoch=epoch,model_sha256=model_hash,states=current),tmp)
        os.replace(tmp,resume)
        if active or epoch%5==0:
            print(seed,epoch,log['changed_slots'],{k:round(v,2) for k,v in fits.items()},len(labels),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS),choices=SEEDS)
    parser.add_argument('--last-epoch',type=int,default=60,choices=range(2,61))
    opts=parser.parse_args()
    assert torch.backends.mps.is_available()
    for s in opts.seeds:seed_run(s,opts.last_epoch)
