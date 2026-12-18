"""One frozen test evaluation. All comparisons pair the same photos."""
import json, hashlib,re
from pathlib import Path
import torch,numpy as np
from common import R,v,E1,REFERENCE,recall,top,val_f1_thr
from model import CrackMoE
torch.set_num_threads(2)
choice=json.loads((R/'decision.json').read_text())
win=choice['primary']
assert set(choice['options'])==set('ABC')
for name in 'ABC':
    p=R/('1201-six-'+name)
    assert hashlib.sha256((p/'final.pt').read_bytes()).hexdigest()==choice['options'][name]['hash']
for name in 'ABC':
    p=R/('1201-six-'+name)
    if (p/'test.npz').is_file():
        continue
    m=CrackMoE().to('mps')
    m.load_state_dict(torch.load(p/'final.pt',map_location='mps',weights_only=True))
    test,a,b,gate=v.histograms_and_router(m,'test')
    m.load_state_dict(torch.load(p/'final-ema.pt',map_location='mps',weights_only=True))
    ema=v.histograms_and_router(m,'test')[0]
    np.savez_compressed(p/'test.npz',test=test,test_expA=a,test_expB=b,test_ema=ema)
    v.dump(p/'test_router.json',gate)

folders={k:REFERENCE[k] for k in ('unet','unet4','m4u','m6s')}
folders.update(e1=E1,e4=R.parent/'followup/1201-e4-enc128-w6-uniform',e5=R.parent/'expert_b')
folders.update({k:R/('1201-six-'+k) for k in 'ABC'})
n=237
manifest=json.loads((R.parents[1]/'deepcrack-bottleneck/manifest.json').read_text())['files']
group=lambda k:re.sub(r'-\d+$','',Path(k).stem)
names=manifest['test']
assert len(names)==n
ids=np.array([group(k) for k in names])
prefixes,ix=np.unique(ids,return_inverse=True)
overlap=np.isin(ids,[group(k) for k in manifest['train']])
weights=np.random.default_rng(20261201).multinomial(n,np.full(n,1/n),4000).astype(float)
g=len(prefixes)
cluster=np.random.default_rng(20261201).multinomial(g,np.full(g,1/g),4000)[:,ix].astype(float)
draws=np.concatenate([weights,cluster])
stats={};dist={};denom=None
for tag,p in folders.items():
    with np.load(p/'hist.npz') as f:
        val=f['val']
        if tag in REFERENCE:
            h={'test':f['test']}
        else:
            h=dict(np.load(p/'test.npz'))
    test=h['test'].astype(float)
    assert test.shape==(237,5,2048)
    if denom is None: denom=test.sum(-1)
    assert np.array_equal(test.sum(-1),denom)
    total=test.sum(0)
    vbg=val[:,0].sum(0)
    vt=int((top(vbg)>.006*vbg.sum()).sum())
    vt_iou=val_f1_thr(val)
    bg,fg,th,cl,near=total
    fp,tp,tt,cc=map(top,(bg,fg,th,cl))
    metrics=recall(total)
    row=dict(recall=metrics.tolist(),val=recall(val.sum(0)).tolist(),
             iou=float(100*tp[vt_iou]/(fg.sum()+fp[vt_iou])),
             val_bin=vt,fixed_fpr_pct=float(100*fp[vt]/bg.sum()),
             fixed_recall=[float(100*tt[vt]/th.sum()),float(100*(tp[vt]-tt[vt])/(fg.sum()-th.sum())),float(100*cc[vt]/cl.sum())])
    if (~overlap).any(): row['different_prefix']=recall(test[~overlap].sum(0)).tolist()
    if overlap.any(): row['shared_prefix']=recall(test[overlap].sum(0)).tolist()
    for suffix in ['_expA','_expB','_ema']:
        if 'test'+suffix in h:
            row[suffix[1:]]=recall(h['test'+suffix].sum(0)).tolist()
    stats[tag]=row
    out=[]
    for w in np.array_split(draws,40):
        hh=(w@test[:,:4].reshape(n,-1)).reshape(-1,4,2048)
        assert (hh[:,0,-1] <= .006*hh[:,0].sum(-1)).all()
        out.append(recall(hh))
    dist[tag]=np.concatenate(out)
    print(tag, np.round(metrics,3), 'fixed', round(row['fixed_fpr_pct'],3), np.round(row['fixed_recall'],3), flush=True)
pairs={}
for a in 'ABC':
    for b in folders:
        if a==b:continue
        delta=np.array(stats[a]['recall'])-stats[b]['recall']
        boot=dist[a]-dist[b]
        ci,gr=[np.quantile(d,[.025,.975],axis=0).T for d in (boot[:4000],boot[4000:])]
        pairs[a+'-'+b]=dict(delta=delta.tolist(),photo95=ci.tolist(),prefix95=gr.tolist(),
                             target=bool(delta[0]>=.5 and delta[1]>=-.5),supported=bool(ci[0,0]>=.5 and ci[1,0]>=-.5))
output=dict(primary=win, seed=1201, n=n,group_count=g,overlap_count=int(overlap.sum()),fpr=.006,
            draws=4000,rows=stats,contrasts=pairs)
v.dump(R/'results.json',output)
print('selected',win,'vs E1',pairs[win+'-e1'])
