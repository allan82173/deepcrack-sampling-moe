"""Verify paired schedules, compute paired cluster intervals, and export raw outcomes."""
import csv
import os
import json
from itertools import combinations
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DEV=(17,29,43)
CONF=(61,73,89,101,113)
ARMS=('random','high','foreground','progress','relative','alignment')

def read(file):
    return json.loads((ROOT/file).read_text())

def rowfile(stage,seed,arm,width,suffix):
    return f'{stage}-{seed}-{arm}-{width}-{suffix}'

def audit(stage,seed,arms):
    held=read('split.json')['holdout_indices']
    for width in ('wide','narrow'):
        schedules={}
        for arm,w in arms:
            if w!=width:continue
            key=rowfile(stage,seed,arm,w,'schedule.npz')
            ids=np.load(ROOT/key)['ids']
            assert ids.shape==(192,8) and not np.isin(ids//16,held).any()
            assert len(np.unique(ids[:,4:]))==768
            freq=Counter(Counter(ids[:,:4].ravel()).values())
            assert freq==({1:240,2:144,5:48} if w=='wide' else {1:96,2:216,5:48})
            for b in (1,2,3):
                new=ids[b*48:(b+1)*48]
                prior=ids[(b-1)*48:b*48,:2].ravel()
                selected=new[:,3]
                assert set(selected)<=set(prior) and list(np.unique(selected,return_counts=True)[1])==[3]*16
                assert len(set(new[:,:4].ravel()))==(112 if w=='wide' else 88)
            schedules[arm]=ids
        for a,b in combinations(schedules.values(),2):
            assert np.array_equal(a[:48],b[:48])
            assert np.array_equal(a[:,[0,1,2,4,5,6,7]],b[:,[0,1,2,4,5,6,7]])
            assert np.array_equal(np.unique(a[:,:4]),np.unique(b[:,:4]))
    if stage=='conf':
        get=lambda w:np.load(ROOT/rowfile(stage,seed,'random',w,'schedule.npz'))['ids']
        wide,narrow=get('wide'),get('narrow')
        assert np.array_equal(wide[:48],narrow[:48])
        assert np.array_equal(wide[:,[0,1,3,4,5,6,7]],narrow[:,[0,1,3,4,5,6,7]])
        assert set(np.unique(narrow[:,:4])) < set(np.unique(wide[:,:4]))


def rates(counts):
    tp,fp,pos,bg,tthin,nthin=np.moveaxis(counts,-1,0)
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.stack((tthin/nthin,tp/(pos+fp),fp/bg),axis=-1)*100

def contrast(arrays,coefficients):
    # Each group contains the same patches and training seeds in the same order.
    n,g,_=arrays[0].shape
    diffs=sum(c*rates(v.sum(1)) for c,v in zip(coefficients,arrays))
    rng=np.random.default_rng(20261126)
    trials=[]
    for _ in range(100):
        seeds=rng.integers(n,size=(100,n))
        groups=rng.integers(g,size=(100,g))
        trials.append(sum(c*rates(v[seeds[:,:,None],groups[:,None,:]].sum(2)) for c,v in zip(coefficients,arrays)).mean(1))
    boot=np.concatenate(trials)
    return {'delta_pp':diffs.mean(0).tolist(),'seed_thin_pp':diffs[:,0].tolist(),'ci95':np.nanquantile(boot,[.025,.975],axis=0).T.tolist(),
            'thin_ci975':np.nanquantile(boot[:,0],[.0125,.9875]).tolist()}

def run():
    sel=read('selection.json')
    winner=sel['winner']
    arms=list(dict.fromkeys([('random','wide'),('high','wide'),(winner,'wide'),('random','narrow'),('high','narrow'),('foreground','wide')]))
    for s in DEV:audit('dev',s,[(a,'wide') for a in ARMS])
    for s in CONF:audit('conf',s,arms)
    rows=[]
    ft=np.load(Path(os.environ.get('CRACK_ASSETS','/tmp/crack-sampling-assets'))/'train-meta.npz')['features']
    thin=ft[:,1]<=read('split.json')['width_cutoff']
    for stage,seeds,conditions in [('dev',DEV,[(a,'wide') for a in ARMS]),('conf',CONF,arms)]:
        for s in seeds:
            for arm,w in conditions:
                meta=read(rowfile(stage,s,arm,w,'fit.json'))
                score=read(rowfile(stage,s,arm,w,'score.json'))
                replay=np.load(ROOT/rowfile(stage,s,arm,w,'schedule.npz'))['ids'][48:,3]
                for name in (['val'] if stage=='dev' else ['val','holdout','official']):
                    v=score[name] if name=='val' else score[name]['metrics']
                    rows.append(dict(stage=stage,seed=s,method=arm,width=w,split=name,unique_positive=meta['unique'],
                        updates=meta['updates'],train_seconds=meta['total_seconds'],branch_seconds=meta['branch_seconds'],replay_thin_fraction=thin[replay].mean(),**v))
    with (ROOT/'runs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    tables={}
    contrasts={}
    for part in ('holdout','official'):
        by_arm={}
        for a,w in arms:
            arr=np.asarray([read(rowfile('conf',s,a,w,'score.json'))[part]['rows'] for s in CONF])
            by_arm[a+'-'+w]=arr
        tables[part]={k:rates(v.sum(1)).mean(0).tolist() for k,v in by_arm.items()}
        def comp(keys,signs):
            return contrast([by_arm[k] for k in keys],signs)
        pairs={'high-random-wide':['high-wide','random-wide'],'high-random-narrow':['high-narrow','random-narrow'],
               'winner-random-wide':[winner+'-wide','random-wide'],'breadth-random':['random-wide','random-narrow'],
               'breadth-high':['high-wide','high-narrow']}
        contrasts[part]={k:comp(keys,[1,-1]) for k,keys in pairs.items()}
        contrasts[part]['secondary-foreground']=comp(['foreground-wide','random-wide'],[1,-1])
        contrasts[part]['interaction']=comp(['high-wide','random-wide','high-narrow','random-narrow'],[1,-1,-1,1])
    outcome={'winner':winner,'metric_order':['thin recall (%)','IoU (%)','background FPR (%)'],
             'means':tables,'contrasts':contrasts,'training_runs':len(list(ROOT.glob('*-fit.json')))}
    (ROOT/'summary.json').write_text(json.dumps(outcome,indent=1))
    for k,v in tables.items():
        print(k,{a:np.round(ms,2).tolist() for a,ms in v.items()})
    for part,entries in contrasts.items():
        print(part,{k:[round(v['delta_pp'][0],2),np.round(v['ci95'][0],2).tolist()] for k,v in entries.items()})
if __name__=='__main__':run()
