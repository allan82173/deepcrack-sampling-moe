"""Gate features available before paying for candidate gradients; richer diagnostic uses scored candidates."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
OUT=Path(__file__).resolve().parent

def propose(js,h,used,alternatives,rr):
    result=[]
    for j in js:
        valid=alternatives[j][~used[alternatives[j]]]
        result.append(np.r_[h[j],rr.choice(valid,min(2,len(valid)),replace=False)])
    return result

def lossbank(seed,ep,runs):
    f=Path(runs)/f'{seed}-guided'/f'epoch-{ep-1:02}.npz'
    if not f.exists() and ep==2:f=Path(runs)/f'{seed}-random'/'epoch-01.npz'
    with np.load(f) as z:
        n=np.bincount(z['ids'],minlength=2160);loss=np.bincount(z['ids'],weights=z['loss'],minlength=2160)
    return np.divide(loss,n,out=np.full(2160,np.median(loss[n>0]/n[n>0])),where=n>0)

def cheap_features(ep,b,ids,js,h,opts_proposed,drop,pos,ft,prior_loss):
    # Only score batches in which at least one slot has an actual alternative.
    pairs=[(j,np.asarray(c)) for j,c in zip(js,opts_proposed) if len(c)>1]
    base=ft[ids]
    d={'epoch':float(ep),'progress':float(b)/134,'eligible_slots':len(pairs),
       'batch_crack_fraction':float(base[:,0].mean()),'batch_thin_fraction':float(base[:,1].mean()),
       'batch_contrast':float(base[:,2].mean()),'batch_prior_loss':float(prior_loss[ids].mean())}
    fields=['crack_fraction','thin_fraction','contrast','log_texture','boundary_fraction','prior_loss']
    vals=[];spreads=[]
    for j,c in pairs:
        z=np.column_stack((ft[c].astype(float),prior_loss[c]))
        z[:,3]=np.log1p(z[:,3])
        vals.append(z[1:].mean(0)-z[0]);spreads.append(np.ptp(z,axis=0))
    for i,k in enumerate(fields):
        d['alternative_minus_random_'+k]=float(np.mean(vals,axis=0)[i]) if vals else 0.
        d['candidate_range_'+k]=float(np.mean(spreads,axis=0)[i]) if vals else 0.
    return d

def rich_features(ep,b,features,records,h,ft,prior_loss):
    d=dict(features);rows=[]
    for j,c,s in records:
        win=int(np.argmax(s));u,v=c[win],h[j];size=np.mean(np.abs(s))+1e-10
        rows.append([(s[win]-s[0])/size, float(s[win]>0),ft[u,1]-ft[v,1],ft[u,2]-ft[v,2],prior_loss[u]-prior_loss[v]])
    for i,k in enumerate(['relative_score_gain','positive_best','chosen_thin_delta','chosen_contrast_delta','chosen_loss_delta']):
        d[k]=float(np.mean(rows,axis=0)[i]) if rows else 0.
    return d

def fit(features,gain):
    names=list(features[0]);x=np.array([[r[n] for n in names] for r in features])
    loc=x.mean(0);scale=x.std(0);scale[scale<1e-8]=1.
    x=np.column_stack((np.ones(len(x)),np.clip((x-loc)/scale,-4,4)))
    y=(np.array(gain)>0).astype(float)
    def fun(co):
        t=x@co
        return np.mean(np.logaddexp(0,t)-y*t)+.1*(co[1:]@co[1:]), x.T@(expit(t)-y)/len(y)+.2*np.r_[0,co[1:]]
    opt=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert opt.success
    return dict(names=names,loc=loc.tolist(),scale=scale.tolist(),coef=opt.x.tolist(),threshold=.5)
def probability(m,d):
    x=np.array([d[k] for k in m['names']]);v=np.clip((x-m['loc'])/m['scale'],-4,4)
    return float(expit(m['coef'][0]+v@m['coef'][1:]))
@lru_cache(None)
def frozen():
    return json.loads((OUT/'model.json').read_text())
def decide(features):
    return probability(frozen()['cheap'],features)>=.5
def auc(y,p):
    y=np.asarray(y)>0;p=np.asarray(p);n=y.sum()
    if n==0 or n==len(y):return float('nan')
    return float((rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
