"""Fixed-checkpoint evaluation. Validation determines a background threshold."""
import json
from pathlib import Path
import numpy as np
import torch
from experiment import ARMS, ASSETS, CK, ROOT, SEEDS, Tiles, create, logits

LEVELS=16384
RES=256
ZERO=LEVELS//2

def outputs(model,data):
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(data.counts),16):
            ids=np.arange(start,min(start+16,len(data.counts)))
            raw=logits(model,data.inputs(ids)).cpu().numpy()
            assert np.isfinite(raw).all()
            scores=np.clip(np.rint(raw*RES)+ZERO,0,LEVELS-1).astype(np.uint16)
            yield ids,scores,data.y[ids].astype(bool)

def metrics(row):
    tp,fp,npos,nbg,thin_tp,thin_pos=map(int,row)
    return dict(thin_recall=thin_tp/thin_pos,iou=tp/(npos+fp),fpr=fp/nbg,recall=tp/npos)

def validate(model,data,limit):
    hist=np.zeros((3,LEVELS),dtype=np.int64)
    for ids,scores,mask in outputs(model,data):
        for i,sel in enumerate((~mask,mask,mask & (data.ft[ids,1]<=limit)[:,None,None])):
            hist[i]+=np.bincount(scores[sel],minlength=LEVELS)
    bg,pos,thin=hist.sum(1)
    threshold=int(np.searchsorted(hist[0].cumsum(),np.ceil(.99*bg)))
    fp,tp,thin_tp=hist[:,threshold+1:].sum(1)
    return threshold,metrics([tp,fp,pos,bg,thin_tp,thin])

def test(model,data,limit,threshold):
    counts=[]
    for ids,scores,mask in outputs(model,data):
        pred=scores>threshold
        thin=mask & (data.ft[ids,1]<=limit)[:,None,None]
        counts.append(np.array([(pred&mask).sum(),(pred&~mask).sum(),mask.sum(),(~mask).sum(),(pred&thin).sum(),thin.sum()],dtype=np.int64))
    rows=np.stack(counts)
    return metrics(rows.sum(0)),rows.tolist()

def run():
    val,te=Tiles("val"),Tiles("test")
    limit=float(np.nanquantile(np.load(ASSETS/"train-meta.npz")["features"][:,1],1/3))
    for seed in SEEDS:
        m,_=create(seed)
        timing=json.loads((ROOT/f"timing-{seed}.json").read_text())
        result={"width_cutoff_px":limit,"test_image_ids":np.load(ASSETS/"test-meta.npz")["images"].tolist(),"checkpoints":{}}
        def score(label,path,final):
            m.load_state_dict(torch.load(path,weights_only=True))
            threshold,valid=validate(m,val,limit)
            obj={"val":valid,"threshold_logit":(threshold-ZERO)/RES}
            if final:
                obj["test"],obj["by_image"]=test(m,te,limit,threshold)
            result["checkpoints"][label]=obj
        score("warm",CK/f"{seed}-warm.pt",False)
        for arm in ARMS:
            for k in (1,2,3):
                score(f"{arm}-{k}", CK/f"{seed}-{arm}-{k}.pt", k==3)
            if timing[arm]["matched_total_updates"]==192:
                result["checkpoints"][f"{arm}-time"]=result["checkpoints"][f"{arm}-3"]
            else:
                score(f"{arm}-time", CK/f"{seed}-{arm}-time.pt",True)
            print(seed,arm,result["checkpoints"][f"{arm}-3"]["test"],flush=True)
        (ROOT/f"scores-{seed}.json").write_text(json.dumps(result))
if __name__=="__main__":
    run()
