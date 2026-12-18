"""Audit each realized paired schedule and replay candidate draws entirely on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from model import UNet

SEEDS = (307, 919)
TILES, BATCH = 2160, 16
FOLDER = ROOT / "runs"


def digest(*arrays):
    sha = hashlib.sha256()
    for a in arrays:
        sha.update(np.ascontiguousarray(a).tobytes())
    return sha.hexdigest()


def audit_groups(directory):
    state = json.loads((directory / "groups.json").read_text())
    reference = {}
    end = 0
    for name, param in UNet().named_parameters():
        key = ".".join(name.split(".")[:2]) if not name.startswith("out.") else "out"
        reference.setdefault(key, [end, end])
        end += param.numel()
        reference[key][1] = end
    assert reference == state
    selected = np.load(directory / "coordinate-ids.npy")
    expected = np.unique(np.r_[np.linspace(0,end-1,1000,dtype=int), np.arange(state["dec.3"][0],end)])
    assert np.array_equal(selected, expected)
    return state, len(selected)


def audit_epoch(seed, epoch, directory, area, groups, ncoords):
    record = json.loads((directory / f"epoch-{epoch:02}.json").read_text())
    assert (record['ep'],record['seed'])==(epoch,seed)
    prefix = f"{seed}/trace-{epoch:02}.npz"
    with np.load(OUT/prefix) as trace:
        pos,h,selected = (trace[x] for x in ("positions","random_tiles","selected_tiles"))
        stats,loss = trace["stats"],trace["loss"]
        updates = trace["updates"]
    assert stats.shape==(135,len(groups),4) and loss.shape==(135,2)
    assert updates.shape==(135,2,ncoords)
    assert all(np.isfinite(x).all() for x in (stats,loss,updates))
    a,b,ab,d = np.moveaxis(stats,-1,0).astype(float)
    assert (a>=0).all() and (b>=0).all() and (d>=0).all()
    discrepancy = np.abs(a+b-2*ab-d)/np.maximum(1e-12,a+b)
    # float32 BLAS dot roundoff; recomputed squared distance is independently logged.
    assert discrepancy.max()<.0002
    control_dir=FOLDER/f"{seed}-hard"
    with np.load(control_dir/f"select-{epoch:02}.npz") as z:
        drop=z["dropped"];assert np.array_equal(z["added"],h)
    with np.load(control_dir/f"epoch-{epoch:02}.npz") as z:
        source_ids=z["ids"]
    perm=np.random.default_rng([seed,epoch,9]).permutation(TILES)
    inv=np.argsort(perm)
    assert np.array_equal(perm[pos],drop)
    original=perm.copy();original[pos]=h
    experiment=perm.copy();experiment[pos]=selected
    assert np.array_equal(source_ids,original)
    hist=np.array([np.bincount(x,minlength=TILES) for x in (original,experiment)])
    assert hist.max()<=2 and all(np.array_equal(np.flatnonzero(v==0), np.sort(drop)) for v in hist)
    assert np.array_equal(np.bincount(hist[0]),np.bincount(hist[1]))
    assert np.array_equal(np.flatnonzero(hist[1]==2),np.sort(selected))
    with np.load(FOLDER/f"{seed}-guided"/f"select-{epoch:02}.npz") as z:
        cs,sc=z["candidates"],z["scores"]; ref=z["reference"]
    mask=sc>=np.quantile(sc,.75);pool=cs[mask];score=sc[mask]
    band=np.full(TILES,-1,int);band[pool]=np.searchsorted(np.quantile(score,[.25,.50,.75]),score)
    assert not np.intersect1d(np.unique(ref//8),np.unique(pool//8)).size
    assert np.all((selected//8!=drop//8)&(inv[selected]//BATCH!=inv[drop]//BATCH))
    assert np.all(np.abs(area[selected]/area[drop]-1)<=.05)
    assert np.all(band[selected]==band[h]) and np.all(band[h]>=0)
    recorded=iter(record['records']);used=set(h.tolist());chosen=h.copy()
    options=np.random.default_rng([seed,epoch,1331])
    ties=challengers=competitive=no_choice=0
    changed_batches=[]
    for bi in range(135):
        js=np.flatnonzero(pos//BATCH==bi)
        if epoch>5:continue
        choices=[]
        for j in js:
            allowed=pool[(band[pool]==band[h[j]]) & (pool//8!=drop[j]//8) &
                         (inv[pool]//BATCH!=bi)& (abs(area[pool]/area[drop[j]]-1)<=.05)]
            available=np.array([x for x in allowed if x not in used],int)
            choices.append([int(h[j]),*options.choice(available,size=min(2,len(available)),replace=False)])
        for j,draw in zip(js,choices):
            feasible=[int(x) for x in draw if x==h[j] or x not in used]
            if len(feasible)==1:
                no_choice+=1
                continue
            logged_j,candidates,scores=next(recorded)
            assert logged_j==j and candidates==feasible and np.isfinite(scores).all()
            competitive+=1;challengers+=len(feasible)-1
            ties+=int(np.sum(np.array(scores)==max(scores))>1)
            win=feasible[int(np.argmax(scores))]
            used.remove(h[j]);used.add(win);chosen[j]=win
    assert next(recorded,None) is None
    assert np.array_equal(chosen,selected)
    changes=original!=experiment
    changed_batches=np.where(changes.reshape(135,BATCH).any(1))[0].tolist()
    assert int(changes.sum())==record['changed'] and len(h)==record['slots']
    if epoch>5:assert np.array_equal(original,experiment) and record['score_time']==0
    assert competitive+no_choice==(len(h) if epoch<=5 else 0)
    return dict(epoch=epoch,trace=prefix,seen_batches=135,priority_slots=len(pos),
                change_slots=int(changes.sum()),changed_batches=changed_batches,
                unchanged_batches=135-len(changed_batches),active_competitive=competitive,
                active_lacked_alternative=no_choice,alternative_candidates=challengers,
                exact_max_ties=ties,unique_tiles=int((hist[0]>0).sum()),
                repeated_sources=[len(set(x//8)) for x in (h,selected)],
                same_slot_ids_sha256=[digest(x) for x in (original,experiment)],
                update_norm_identity_relative_max=float(discrepancy.max()))


def main(strict):
    expected=[(s,e) for s in SEEDS for e in range(2,61)]
    out=dict(expected_seeds=SEEDS,expected_epoch_range=[2,60],batches_per_epoch=135,
             expected_paired_batches=len(expected)*135,
             schema="Each completed epoch checks all 135 seed-aligned batches and every scored candidate; changed batch IDs are zero-based.",
             limitations="Matched augmentations follow the training code's shared in-memory transform; raw augmented tensors and independent gradient evaluations are not serialized.",
             source_code={"fit":"train.py","prior_schedule":"../runs/{seed}-hard/epoch-{epoch:02}.npz","difficulty":"../runs/{seed}-guided/select-{epoch:02}.npz"},
             completed={},missing={})
    area=np.load('/tmp/deepcrack-feedback-v1/features.npy')[:,0]
    for seed in SEEDS:
        directory=OUT/str(seed)
        available=[ep for ss,ep in expected if ss==seed and (directory/f"epoch-{ep:02}.json").exists()]
        out['missing'][str(seed)]=[ep for ss,ep in expected if ss==seed and ep not in available]
        if not available:continue
        groups,ncoords=audit_groups(directory)
        out['parameter_groups']=groups;out['exact_coordinates_per_arm_batch']=ncoords
        out['completed'][str(seed)]=[audit_epoch(seed,e,directory,area,groups,ncoords) for e in available]
    all_rows=sum(out['completed'].values(),[])
    out['totals']={k:sum(r[k] for r in all_rows) for k in ['seen_batches','change_slots','unchanged_batches','active_competitive','active_lacked_alternative','alternative_candidates','exact_max_ties']}
    out['totals']['changed_batches']=sum(len(r['changed_batches']) for r in all_rows)
    out['totals']['post_switch_identical_batches']=sum(r['unchanged_batches'] for r in all_rows if r['epoch']>=6)
    path=OUT/'coverage.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=1));tmp.replace(path)
    print(json.dumps(out['totals']))
    if strict:assert not any(out['missing'].values())

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--strict',action='store_true')
    main(parser.parse_args().strict)
