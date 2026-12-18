"""Fit and store checkpoints without opening validation or test images."""
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from transformers import SegformerForSemanticSegmentation, logging
from prepare import ASSETS, ROOT

logging.set_verbosity_error()
torch.set_num_threads(3)
DEV = "mps"
BATCH = 8
STEPS = 48
SEEDS = (17, 29, 43)
ARMS = ("R", "L", "N", "P")
CK = ASSETS / "checkpoints"
CK.mkdir(exist_ok=True)

class Tiles:
    def __init__(self, part):
        self.x = np.load(ASSETS/f"{part}-x.npy", mmap_mode="r")
        self.y = np.load(ASSETS/f"{part}-y.npy", mmap_mode="r")
        meta = np.load(ASSETS/f"{part}-meta.npz")
        self.ft, self.counts = meta["features"], meta["counts"]
        self.pos = np.flatnonzero(self.counts > 0)
        self.neg = np.flatnonzero(self.counts == 0)
        self.mean = torch.tensor([.485,.456,.406], device=DEV).view(1,3,1,1)
        self.sd = torch.tensor([.229,.224,.225], device=DEV).view(1,3,1,1)

    def inputs(self, ids):
        rgb = torch.from_numpy(self.x[ids]).to(DEV).permute(0,3,1,2).float()
        return (rgb / 255 - self.mean) / self.sd

def create(seed):
    torch.manual_seed(seed)
    m = SegformerForSemanticSegmentation.from_pretrained(str(ASSETS/"mit"), num_labels=1, ignore_mismatched_sizes=True).to(DEV)
    # Native MPS batch-norm backward requires a contiguous NCHW tensor.
    m.decode_head.batch_norm.register_forward_pre_hook(lambda module, args: (args[0].contiguous(),))
    return m, torch.optim.AdamW(m.parameters(), lr=3e-4)

def logits(m, x):
    return F.interpolate(m(x).logits, size=x.shape[-2:],mode="bilinear",align_corners=False)[:,0]

def schedule(data, arm, seed, block, history):
    rng = np.random.default_rng([seed, block, 0])
    positives = rng.choice(data.pos, (STEPS,4))
    negatives = rng.choice(data.neg, (STEPS,4))
    slots = rng.choice(positives.size,57,replace=False)
    trace = {}
    if arm != "R":
        ids, losses = history
        observed, inverse = np.unique(ids, return_inverse=True)
        means = np.bincount(inverse,weights=losses) / np.bincount(inverse)
        anchors = observed[np.argsort(-means,kind="stable")[:int(np.ceil(len(means)/4))]]
        draws = rng.integers(len(anchors), size=len(slots))
        targets = anchors.copy()
        if arm in ("N","P"):
            candidates = np.setdiff1d(data.pos,anchors)
            ranks = None
            if arm == "N":
                ranks = np.zeros_like(data.ft)
                ranks[data.pos] = rankdata(data.ft[data.pos],axis=0) / len(data.pos)
            match_rng = np.random.default_rng([seed,block,1])
            order = match_rng.permutation(len(anchors))
            for j in order:
                a = anchors[j]
                eligible = candidates[candidates//16 != a//16]
                if arm == "P":
                    chosen = match_rng.choice(eligible)
                else:
                    distances = cdist(ranks[a:a+1],ranks[eligible])[0]
                    chosen = eligible[np.argmin(distances)]
                targets[j] = chosen
                candidates = candidates[candidates != chosen]
            assert len(np.unique(targets)) == len(targets) and not np.intersect1d(anchors,targets).size
            assert np.all(anchors//16 != targets//16)
        positives.flat[slots] = targets[draws]
        trace = dict(anchors=anchors.tolist(), targets=targets.tolist(), slots=slots.tolist(), draws=draws.tolist())
    return np.concatenate((positives,negatives),axis=1), trace

def train_step(m,opt,data,ids):
    x = data.inputs(ids)
    y = torch.from_numpy(data.y[ids]).to(DEV).float()
    opt.zero_grad(set_to_none=True)
    z = logits(m,x)
    bce = F.binary_cross_entropy_with_logits(z,y,reduction="none").mean((1,2))
    p = z.sigmoid()
    dice = 1-(2*(p*y).sum((1,2))+1)/(p.sum((1,2))+y.sum((1,2))+1)
    loss = bce + dice
    loss.mean().backward()
    opt.step()
    torch.mps.synchronize()
    return loss[:4].detach().cpu().numpy()

def run_block(m,opt,data,seed,block,arm,history):
    torch.manual_seed(seed*100+block)
    start=time.perf_counter()
    batches, trace = schedule(data,arm,seed,block,history)
    obs = [train_step(m,opt,data,batch) for batch in batches]
    elapsed = time.perf_counter()-start
    return (batches[:,:4].ravel(), np.concatenate(obs)), elapsed, trace

def snapshot(m):
    return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def run_seed(seed,data,orders):
    m,opt = create(seed)
    m.train()
    h, warm_seconds,_ = run_block(m,opt,data,seed,0,"R",None)
    base = snapshot(m)
    torch.save(base, CK/f"{seed}-warm.pt")
    opt_base = copy.deepcopy(opt.state_dict())
    timing, traces, states = {}, {}, {}
    for arm in orders:
        m.load_state_dict(base)
        opt.load_state_dict(copy.deepcopy(opt_base))
        hist = h
        elapsed = json.loads((ROOT/"data.json").read_text())["train"]["feature_seconds"] if arm=="N" else 0.
        logs=[]
        for block in range(1,4):
            hist,sec,trace = run_block(m,opt,data,seed,block,arm,hist)
            elapsed += sec
            logs.append(trace)
            torch.save(snapshot(m), CK/f"{seed}-{arm}-{block}.pt")
        states[arm] = (copy.deepcopy(opt.state_dict()),hist)
        timing[arm] = {"branch_seconds":elapsed,"warm_seconds":warm_seconds}
        traces[arm] = logs
        print(seed,arm,round(elapsed,2),flush=True)
    limit = max(v["branch_seconds"] for v in timing.values())
    for arm in orders:
        elapsed = timing[arm]["branch_seconds"]
        m.load_state_dict(torch.load(CK/f"{seed}-{arm}-3.pt",weights_only=True))
        opt.load_state_dict(states[arm][0])
        hist = states[arm][1]
        steps = 0
        saved = snapshot(m)
        block = 4
        while elapsed < limit:
            torch.manual_seed(seed*100+block)
            start = time.perf_counter()
            batches,_ = schedule(data,arm,seed,block,hist)
            elapsed += time.perf_counter()-start
            loss_history=[]
            for batch in batches:
                start = time.perf_counter()
                losses = train_step(m,opt,data,batch)
                elapsed += time.perf_counter()-start
                if elapsed > limit:
                    break
                loss_history.append(losses)
                saved = snapshot(m)
                steps += 1
            if len(loss_history)==STEPS:
                hist=(batches[:,:4].ravel(),np.concatenate(loss_history))
            block+=1
        torch.save(saved,CK/f"{seed}-{arm}-time.pt")
        timing[arm].update(time_cap_seconds=limit, matched_total_updates=192+steps)
    (ROOT/f"timing-{seed}.json").write_text(json.dumps(timing,indent=2))
    (ROOT/f"sampling-{seed}.json").write_text(json.dumps(traces))
if __name__=="__main__":
    data=Tiles("train")
    assert torch.backends.mps.is_available()
    for i,seed in enumerate(SEEDS):
        orders = list(np.roll(ARMS,-i))
        run_seed(seed,data,orders)
