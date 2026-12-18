"""Assess the prespecified endpoint and same low-contrast subgroup as the earlier audit."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from scipy.ndimage import binary_dilation
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from study import data, RUNS, SEEDS, UNet
from analyze import audit_predictions, counts, summarize_counts

def low_ids(ds):
    contrasts=[]
    for x,y in zip(ds[0],ds[1]):
        fg=y.astype(bool);ring=binary_dilation(fg,iterations=3)&~fg
        g=x.astype('float32').mean(2)
        contrasts.append(abs(g[fg].mean()-g[ring].mean()) if fg.any() and ring.any() else 0)
    thin=ds[2].sum(axis=(1,2))>0
    eligible=np.flatnonzero(thin)
    return np.array_split(eligible[np.argsort(np.array(contrasts)[eligible])],4)[0]

def summarize(x):
    # [seed,policy,photo,counts], paired-photo bootstrap conditional on two seeds
    point=summarize_counts(x.sum(2))
    rng=np.random.default_rng(26)
    weights=rng.multinomial(x.shape[2],np.full(x.shape[2],1/x.shape[2]),size=4000)
    scores=summarize_counts(np.einsum('bp,skpc->bskc',weights,x))
    delta=(scores[:,:,1]-scores[:,:,0]).mean(1)*100
    return dict(percent=(point*100).tolist(),mean_delta_pp=((point[:,1]-point[:,0]).mean(0)*100).tolist(),ci_pp=np.quantile(delta,[.025,.975],axis=0).tolist())
def interpolate(hist,target):    # retrospective ROC comparison at equal observed test FPR
    f=hist[:,0].sum(0)[::-1].cumsum()[::-1]/hist[:,0].sum()
    lo=np.where(f>=target)[0][-1];hi=min(2047,lo+1)
    w=0 if f[lo]==f[hi] else (f[lo]-target)/(f[lo]-f[hi])
    return sum(v*counts(hist[None],[idx])[0] for idx,v in ((lo,1-w),(hi,w)))
def refit_interval(arms, subset):
    # Each bootstrap resample supplies its own hard-arm target and interpolated diverse ROC point.
    size=len(subset)
    weights=np.random.default_rng(26).multinomial(size,np.full(size,1/size),size=4000).astype(float)
    reps=[]
    for hard,hist in arms:
        hard_totals=weights@hard[subset].astype(float)
        h=hist[subset]
        cumulative=np.cumsum(h[:,:,::-1],axis=2)[:,:,::-1]
        fp=weights@np.ascontiguousarray(cumulative[:,0],dtype=float)
        # Same backgrounds for both models, so match the hard arm's false positive count directly.
        target=hard_totals[:,0]
        idx=(fp>=target[:,None]).sum(axis=1)-1
        assert (idx>=0).all() and (idx<2047).all()
        bi=np.arange(len(weights));left=fp[bi,idx];right=fp[bi,idx+1]
        alpha=np.divide(left-target,left-right,out=np.zeros_like(left),where=left!=right)
        # Only fetch the two cutoffs used in each draw.
        nt=(weights*((1-alpha[:,None])*cumulative[:,2,idx].T+alpha[:,None]*cumulative[:,2,idx+1].T)).sum(axis=1)
        reps.append(100*(nt-hard_totals[:,2])/hard_totals[:,5])
    return np.quantile(np.mean(reps,axis=0),[.025,.975]).tolist()

def main():
    te,va=data('test'),data('val')
    low=low_ids(te);prior=np.load(OUT.parent/'test-by-photo.npz')['matched_val_fpr_counts']
    arms=[];vals=[];oracle=[];low_oracle=[];div=[];th=[];va_rates=[]
    old=json.loads((OUT.parent/'results.json').read_text())
    for k,seed in enumerate(SEEDS):
        models=[]
        for p in ('hard','diverse'):
            m=UNet().to('mps').eval()
            m.load_state_dict(torch.load(RUNS/f'{seed}-{p}'/'weights-60.pt',map_location='cpu',weights_only=True));models.append(m)
        hv=audit_predictions(models,va)[0][:2].sum(1)
        fr=hv[:,0,::-1].cumsum(1)[:,::-1]/hv[:,0].sum(1)[:,None]
        target=old['seed'][str(seed)]['random']['last']['validation']['fpr']
        threshold=np.abs(fr-target).argmin(1)
        va_rates.append(fr[np.arange(2),threshold].tolist());th.append(threshold.tolist())
        ht=audit_predictions(models,te)[0][:2]
        c=counts(ht,threshold);assert np.array_equal(c[0],prior[k,1]);vals.append(c)
        arms.append((c[0],ht[1].copy()))
        target_test=c[0,:,0].sum()/c[0,:,3].sum()
        oracle.append(np.stack((c[0],interpolate(ht[1],target_test))))
        low_hard=c[0,low]
        target_low=low_hard[:,0].sum()/low_hard[:,3].sum()
        low_oracle.append(np.stack((low_hard,interpolate(ht[1,low],target_low))))
        for ep in range(2,61):
            rec=[]
            for p in ('hard','diverse'):
                folder=RUNS/f'{seed}-{p}'
                with np.load(folder/f'select-{ep:02}.npz') as f:
                    drop,add=f['dropped'],f['added']
                with np.load(folder/f'epoch-{ep:02}.npz') as f: ids=f['ids']
                visits=np.bincount(ids,minlength=2160)
                assert np.array_equal(np.where(visits==2)[0],np.sort(add)) and np.array_equal(np.where(visits==0)[0],np.sort(drop))
                assert visits.max()==2 and len(ids)==2160
                rec.append([len(add),len(np.unique(add//8)),len(np.unique(ids//8)),len(np.unique(ids))])
                if p=='hard':baseline=drop
                else:assert np.array_equal(baseline,drop)
            div.append([seed,ep,*rec])
    x=np.array(vals);y=np.array(oracle)
    output=dict(seed=list(SEEDS),policies=['hard','diverse'],metrics=['thin recall','IoU','FPR'],low_ids=low.tolist(),threshold=th,val_fpr=va_rates,
                matched_val_all=summarize(x),matched_val_low=summarize(x[:,:,low]),equal_test_all=summarize(y),equal_test_low=summarize(y[:,:,low]),equal_within_low=summarize(np.asarray(low_oracle)),source_exposure=div)
    for key,subset in [('equal_test_all',np.arange(len(te[0]))),('equal_within_low',low)]:
        output[key]['refit_recall_ci_pp']=refit_interval(arms,subset)
    (OUT/'results.json').write_text(json.dumps(output,indent=1))
    np.savez_compressed(OUT/'photo-counts.npz',matched_val=x,equal_test=y,equal_within_low=low_oracle,low=low)
if __name__=='__main__':main()
