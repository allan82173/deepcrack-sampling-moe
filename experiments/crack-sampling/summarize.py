"""Aggregate paired runs. Resample original test patches and training seeds jointly."""
import csv
import json
from pathlib import Path

import numpy as np
from experiment import ROOT, ARMS, SEEDS

def load(prefix,seed):
    return json.loads((ROOT/f"{prefix}-{seed}.json").read_text())

def compare(a,b):
    # Shape [seed, test patch, counts]. Identical resamples for both policies.
    rng=np.random.default_rng(20261125)
    n,g,_=a.shape
    draws=[]
    for _ in range(100):
        s=rng.integers(n,size=(100,n))
        p=rng.integers(g,size=(100,g))
        def rates(d):
            sampled=d[s[:,:,None],p[:,None,:]]
            total=sampled.sum(axis=2)
            with np.errstate(invalid="ignore"):
                return (total[:,:,4]/total[:,:,5]).mean(axis=1)
        draws.extend(rates(a)-rates(b))
    draws=np.array(draws)
    rates=lambda d: d.sum(1)[:,4]/d.sum(1)[:,5]
    paired=rates(a)-rates(b)
    return dict(mean_pp=float(paired.mean()*100),seed_pp=(paired*100).tolist(),
                interval_pp=(np.nanquantile(draws,[.025,.975])*100).tolist())

def run():
    scores=[load("scores",s)["checkpoints"] for s in SEEDS]
    timing=[load("timing",s) for s in SEEDS]
    output={}
    for cap in ("3","time"):
        arrays={}
        table={}
        for arm in ARMS:
            rows=[s[f"{arm}-{cap}"] for s in scores]
            arrays[arm]=np.array([r["by_image"] for r in rows])
            assert arrays[arm].shape==(3,93,6)
            table[arm]={k:100*np.mean([r["test"][k] for r in rows]) for k in ("thin_recall","fpr","iou","recall")}
            table[arm]["updates"]=[t[arm]["matched_total_updates"] if cap=="time" else 192 for t in timing]
        output[cap]={"means":table,"paired":{f"{a}-{b}":compare(arrays[a],arrays[b]) for a,b in [("L","R"),("N","L"),("N","P"),("N","R")]}}
    (ROOT/"summary.json").write_text(json.dumps(output,indent=2))
    with (ROOT/"runs.csv").open("w") as out:
        w=csv.writer(out)
        w.writerow(["seed","policy","stage","dataset","thin_recall","crack_iou","background_fpr","crack_recall","threshold_logit"])
        for seed,sc in zip(SEEDS,scores):
            for label,obj in sc.items():
                arm,_,stage=label.partition("-")
                for part in ("val","test"):
                    if part in obj:
                        m=obj[part]
                        w.writerow([seed,arm,stage,part,m["thin_recall"],m["iou"],m["fpr"],m["recall"],obj["threshold_logit"]])
    for cap,v in output.items():
        print(cap,v)
if __name__=="__main__":
    run()
