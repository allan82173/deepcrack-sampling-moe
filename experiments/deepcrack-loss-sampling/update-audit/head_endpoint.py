"""Swap only final 17 readout params and keep native backbone and BN stats."""
import json
import numpy as np
import torch
from bn_intervention import ROOT,OUT,RUNS,SEEDS,UNet,counts,summarize_counts
from study import data
from analyze import audit_predictions

records={};saved=[]
base=json.loads((OUT/'bn-results.json').read_text())
for i,seed in enumerate(SEEDS):
    states={p:torch.load(RUNS/f'{seed}-{p}'/'weights-60.pt',map_location='cpu',weights_only=True) for p in ['random','guided']}
    models=[]
    for core,head in [('random','guided'),('guided','random')]:
        m=UNet()
        m.load_state_dict({k:states[head if k in ['out.weight','out.bias'] else core][k] for k in states[core]})
        models.append(m.to('mps').eval())
    v=audit_predictions(models,data('val'))[0][:2].sum(1)
    t=audit_predictions(models,data('test'))[0][:2]
    fixed=base['seeds'][str(seed)]['fixed_random_F1']['threshold_bin'][0]
    target=json.loads((ROOT/'results.json').read_text())['seed'][str(seed)]['random']['last']['validation']['fpr']
    own=[];matched=[]
    for bg,fg,_ in v:
        fp=bg[::-1].cumsum()[::-1];tp=fg[::-1].cumsum()[::-1]
        own.append(int(np.argmax(2*tp/(fg.sum()+fp+tp))))
        matched.append(int(np.argmin(abs(fp/bg.sum()-target))))
    records[seed]={};rows=[]
    for label,threshold in [('fixed_random_F1',[fixed]*2),('own_val_F1',own),('matched_val_fpr',matched)]:
        c=counts(t,threshold);rows.append(c)
        records[seed][label]=dict(threshold_bin=threshold,metric_percent=(summarize_counts(c.sum(1))*100).tolist())
    saved.append(rows)
np.savez_compressed(OUT/'head-photo-counts.npz',counts=saved)
(OUT/'head-results.json').write_text(json.dumps(dict(labels=['random_core_guided_head','guided_core_random_head'],metrics=['thin_recall','iou','background_fpr'],seeds=records),indent=2))
