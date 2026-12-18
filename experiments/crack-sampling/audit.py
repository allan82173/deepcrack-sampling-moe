"""Check which examples actually received the treatment, without using test predictions."""
import json
import numpy as np
from scipy.stats import rankdata
from experiment import ASSETS, ROOT, ARMS, SEEDS, STEPS

ft=np.load(ASSETS/"train-meta.npz")["features"]
pos=np.flatnonzero(np.isfinite(ft[:,0]))
thin=ft[:,1]<=np.nanquantile(ft[:,1],1/3)
ranks=ft.copy()
ranks[pos]=rankdata(ft[pos],axis=0)/len(pos)
out={}
for seed in SEEDS:
    trace=json.loads((ROOT/f"sampling-{seed}.json").read_text())
    out[seed]={}
    for arm in ARMS:
        priority,all_pos,dist=[],[],[]
        for block in range(1,4):
            rng=np.random.default_rng([seed,block,0])
            ids=rng.choice(pos,(STEPS,4)).ravel()
            ref=trace["L"][block-1]
            slots=np.array(ref["slots"])
            if arm!="R":
                t=trace[arm][block-1]
                assert t["slots"]==ref["slots"]
                a,b=np.array(t["anchors"]),np.array(t["targets"])
                if block==1:
                    assert t["anchors"]==ref["anchors"]
                if arm in ["N","P"]:
                    assert len(np.unique(b))==len(b) and not np.intersect1d(a,b).size and np.all(a//16!=b//16)
                    dist.extend(np.linalg.norm(ranks[a]-ranks[b],axis=1))
                ids[slots]=b[t["draws"]]
            priority.extend(ids[slots])
            all_pos.extend(ids)
        out[seed][arm]=dict(priority_n=len(priority),priority_thin_fraction=thin[priority].mean(),all_positive_thin_fraction=thin[all_pos].mean(),unique_pos=len(set(all_pos)),mean_pair_distance=np.mean(dist) if dist else None)
(ROOT/"audit.json").write_text(json.dumps(out,indent=2))
for arm in ARMS:
 print(arm,{k:np.mean([out[s][arm][k] for s in SEEDS]) for k in ("priority_thin_fraction","all_positive_thin_fraction","unique_pos")})
