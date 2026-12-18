"""Validation-set operating points and paired-photo endpoints at fixed steps and a baseline-time budget."""
import json,sys
from pathlib import Path
import numpy as np
import torch
OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(OUT.parent/'source-diversity'),str(OUT.parent)]
from evaluate import summarize,interpolate,refit_interval,low_ids
from study import data,SEEDS,UNet
from analyze import audit_predictions,counts,summarize_counts

def operating(v,target):
    bg=v.sum(0)[0];return int(np.abs(bg[::-1].cumsum()[::-1]/bg.sum()-target).argmin())

def main():
    val,test=data('val'),data('test');low=low_ids(test);prior=json.loads((OUT.parent/'results.json').read_text());out={};curves={}
    trials={k:[] for k in ('epoch5','epoch60','budget','budget_next','head_on_control','control_head_on_early')}
    exact={k:[] for k in trials}; by_photo={};timing={};fprs={}
    for seed in SEEDS:
        f=OUT/str(seed);target=prior['seed'][str(seed)]['random']['last']['validation']['fpr']
        logs=[json.loads((f/f'epoch-{e:02}.json').read_text()) for e in range(2,61)]
        fit=np.array([r['fit_times'] for r in logs]);common=np.array([r['common_setup'] for r in logs]);select=np.array([r['score_time'] for r in logs])
        time=np.cumsum(fit+common[:,None]+np.column_stack([select*0,select]),axis=0);budget=int((time[:,1]<=time[-1,0]).sum()+1)
        timing[seed]=dict(budget_epoch=budget,seconds=time[-1].tolist(),fit=fit.sum(0).tolist(),score=select.sum(),next_slack_seconds=[time[-1,0]-time[budget-2,1],time[min(budget-1,58),1]-time[-1,0]],changed=[r['changed'] for r in logs[:4]],slots=[r['slots'] for r in logs[:4]],competitive=[len(r['records']) for r in logs[:4]])
        valcurve=[];cache={};fprs[seed]={}
        def model(policy,ep,head=None):
            sd=torch.load(f/f'{policy}-{ep:02}.pt',weights_only=True,map_location='cpu')
            if head:
                hd=torch.load(f/f'{head}-{ep:02}.pt',weights_only=True,map_location='cpu')
                for k in ('out.weight','out.bias'):sd[k]=hd[k]
            m=UNet().to('mps').eval();m.load_state_dict(sd);return m
        def inference(policy,ep,head=None):
            key=(policy,ep,head)
            if key not in cache:
                m=model(*key);vh=audit_predictions([m],val)[0][0];th=operating(vh,target)
                ht=audit_predictions([m],test)[0][0].copy();cache[key]=(ht,counts(ht[None],[th])[0],th, float(summarize_counts(counts(vh[None],[th])[0].sum(0))[2]))
            return cache[key]
        for e in range(2,61):
            h=audit_predictions([model(p,e) for p in ('hard','early')],val)[0][:2];q=[operating(v,target) for v in h]
            valcurve.append(summarize_counts(counts(h,q).sum(1)).tolist())
        curves[seed]=valcurve
        for label,e,arm,head in [('epoch5',5,'early',None),('epoch60',60,'early',None),('budget',budget,'early',None),('budget_next',min(60,budget+1),'early',None),('head_on_control',60,'hard','early'),('control_head_on_early',60,'early','hard')]:
            _,a,at,fa=inference('hard',5 if label=='epoch5' else 60)
            h,b,bt,fb=inference(arm,e,head)
            trials[label].append(np.stack([a,b]));exact[label].append((a,h))
            fprs[seed][label]=[at/2047,bt/2047,fa,fb]
        print('tested',seed,budget,flush=True)
    out['time']=timing;out['valcurves']=curves;out['operating_points']=fprs
    tests={}
    for key in trials:
        x=np.array(trials[key]);by_photo[key]=x
        d={'all':summarize(x),'low':summarize(x[:,:,low])}
        if key in ('epoch60','budget','budget_next','epoch5'):
            y=[]
            for a,h in exact[key]:
                y.append(np.stack([a,interpolate(h,a[:,0].sum()/a[:,3].sum())]))
            d['exact_test']=summarize(np.array(y))
            d['exact_test']['refit_ci']=refit_interval(exact[key],np.arange(x.shape[2]))
        tests[key]=d
    # Fixed 237-photo paired counts across both arms for independent verification.
    np.savez_compressed(OUT/'photo-counts.npz',**by_photo,low=low)
    out['tests']=tests;(OUT/'endpoint.json').write_text(json.dumps(out))
if __name__=='__main__':main()
