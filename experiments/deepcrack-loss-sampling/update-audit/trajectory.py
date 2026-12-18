"""CPU-only audit of observed checkpoint displacements and per-epoch norm records."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import UNet

OUT = ROOT / "update-audit"
PARAMS = list(dict(UNet().named_parameters()))
POLICIES = ("random", "guided", "hard")
PAIRS = (("random", "guided"), ("random", "hard"), ("hard", "guided"))


def group(key):
    parts = key.split(".")
    return ".".join(parts[:2]) if parts[0] != "out" else "out"


def norm(x):
    return float(np.linalg.norm(x))


def geometry(a, b):
    d = b - a
    na, nb = norm(a), norm(b)
    cosine = float(a @ b / (na * nb)) if na and nb else None
    return dict(n=len(a), a=na, b=nb, gap=norm(d), rms_gap=norm(d)/np.sqrt(len(a)),
                angle_deg=None if cosine is None else float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))),
                cosine=cosine, opposite_nonzero_count=int((a*b < 0).sum()))


def read(p, warm=False):
    obj = torch.load(p, map_location="cpu", weights_only=not warm)
    state = obj["model"] if warm else obj
    return {k: state[k].numpy().ravel().astype(np.float64) for k in PARAMS}


def combinations(d):
    parts = {g: np.concatenate([v for k,v in d.items() if group(k)==g]) for g in dict.fromkeys(map(group, PARAMS))}
    parts["all"] = np.concatenate(list(d.values()))
    return parts


def main():
    ans = {"definition": "a,b correspond to policy order. gap is norm of b-a; angle and opposite signs refer to checkpoint displacements. epoch paths sum epoch NET step lengths (not individual optimizer step lengths). Only trainable parameters."}
    for seed in (307, 919):
        start=read(ROOT / "runs" / f"{seed}-warm.pt", warm=True)
        last={p:start for p in POLICIES}
        rec={"checkpoint":{}, "head":{}, "path":{}, "per_epoch":{}}
        for epoch in (5,15,30,60):
            current={p:read(ROOT/"runs"/f"{seed}-{p}"/f"weights-{epoch}.pt") for p in POLICIES}
            rec["head"][epoch]={p: {k: current[p][k].tolist() for k in ("out.weight","out.bias")} for p in POLICIES}
            rec["checkpoint"][epoch]={}
            for origin, states in (("epoch1",{p:start for p in POLICIES}),("last_checkpoint",last)):
                vectors={p:combinations({k:current[p][k]-states[p][k] for k in PARAMS}) for p in POLICIES}
                rec["checkpoint"][epoch][origin]={f"{a}_{b}":{k:geometry(v, vectors[b][k]) for k,v in vectors[a].items()} for a,b in PAIRS}
            last=current
        rec["head"][1]={k:start[k].tolist() for k in ("out.weight","out.bias")}
        for p in POLICIES:
            rows=[]
            for e in range(2,61):
                log=json.loads((ROOT/"runs"/f"{seed}-{p}"/f"log-{e:02d}.json").read_text())
                g=log["movement"]; assert set(g)==set(PARAMS)
                by={group(k):0 for k in g}
                for k,val in g.items():by[group(k)]+=val**2
                rows.append(dict(epoch=e,groups={k:v**.5 for k,v in by.items()},all=sum(by.values())**.5))
            rec["per_epoch"][p]=rows
            rec["path"][p]={f"{a}_{b}":sum(row["all"] for row in rows if a<row["epoch"]<=b) for a,b in ((1,5),(5,15),(15,30),(30,60),(1,60))}
        ans[seed]=rec
    (OUT/"trajectory.json").write_text(json.dumps(ans,allow_nan=False,indent=1))

if __name__=="__main__":
    main()
