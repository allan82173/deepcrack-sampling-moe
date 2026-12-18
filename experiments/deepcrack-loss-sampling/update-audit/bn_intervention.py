"""Endpoint inference interventions: parameters vs BN buffers and same-panel recalibration."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study import ROOT, RUNS, SEEDS, UNet, data, batch
from analyze import audit_predictions, counts, summarize_counts

OUT = Path(__file__).resolve().parent
PAIRS = [('random','random'),('random','guided'),('guided','random'),('guided','guided')]
LABELS = ['RR','RG','GR','GG','Rref','Gref']

@torch.no_grad()
def recalibrate(model, indices):
    train = data('train')
    model.train()
    for component in model.modules():
        if isinstance(component, nn.BatchNorm2d):
            component.reset_running_stats()
            component.momentum = None
    for group in indices.reshape(-1,16):
        x, _ = batch(train,group)
        with torch.autocast('mps',dtype=torch.float16):
            model(x)
    return model.eval()


def make_models(seed):
    states = {p:torch.load(RUNS/f'{seed}-{p}'/'weights-60.pt',map_location='cpu',weights_only=True)
              for p in ['random','guided']}
    models = []
    for weights,stats in PAIRS:
        model=UNet()
        buf=set(dict(model.named_buffers()))
        model.load_state_dict({n:states[stats if n in buf else weights][n] for n in states[weights]})
        models.append(model.to('mps').eval())
    # Same 512 distinct labelled training tiles, lexically unrelated to validation & test.
    indices=np.random.default_rng(8138).choice(2160,512,replace=False)
    for weights in ['random','guided']:
        model=UNet().to('mps')
        model.load_state_dict(states[weights])
        models.append(recalibrate(model,indices))
    return models


def histograms(models,part):
    ds=data(part)
    chunks=[audit_predictions(models[i:i+3],ds)[0] for i in range(0,len(models),3)]
    return np.concatenate(chunks)


def main():
    summaries={}
    raw=[]
    for i,seed in enumerate(SEEDS):
        models=make_models(seed)
        print('ready',seed,flush=True)
        vh=histograms(models,'val').sum(1); th=histograms(models,'test')
        thresholds=[]; fprs=[]
        for bg,fg,_ in vh:
            fp=bg[::-1].cumsum()[::-1];tp=fg[::-1].cumsum()[::-1]
            thresholds.append(int(np.argmax(2*tp/(fg.sum()+fp+tp))))
            fprs.append(fp/bg.sum())
        matched=[int(np.abs(x-fprs[0][thresholds[0]]).argmin()) for x in fprs]
        summary={};seedcounts=[]
        for name,crit in [('fixed_random_F1',[thresholds[0]]*6),('own_val_F1',thresholds),('matched_val_fpr',matched)]:
            c=counts(th,crit); seedcounts.append(c)
            metrics=summarize_counts(c.sum(1))*100
            summary[name]=dict(threshold_bin=crit,metric_percent=metrics.tolist())
            if name=='fixed_random_F1':
                rr,rg,gr,gg=metrics[:4]
                summary[name]['weights_symmetric_pp']=((gr-rr+gg-rg)/2).tolist()
                summary[name]['buffers_symmetric_pp']=((rg-rr+gg-gr)/2).tolist()
                summary[name]['interaction_pp']=(gg-gr-rg+rr).tolist()
            if name!='fixed_random_F1':
                key={'own_val_F1':'counts','matched_val_fpr':'matched_val_fpr_counts'}[name]
                base=np.load(ROOT/'test-by-photo.npz')[key][i]
                assert np.array_equal(base[[0,2]],c[[0,3]])
        summaries[seed]=summary
        print('done',seed,flush=True)
        raw.append(seedcounts)
    np.savez_compressed(OUT/'bn-photo-counts.npz',counts=raw)
    result=dict(seed=list(SEEDS),labels=LABELS,metrics=['thin_recall','iou','background_fpr'],seeds=summaries)
    (OUT/'bn-results.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
