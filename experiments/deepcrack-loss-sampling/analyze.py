"""One locked test pass after completion of all comparisons, paired by source photograph."""
import json
import numpy as np
import torch
from study import ROOT,RUNS,SEEDS,POLICIES,UNet,data,batch,metrics,dump


def load(p):
    return json.loads(p.read_text())


@torch.no_grad()
def audit_predictions(models,ds,thresholds=None,alt=None):
    n=len(ds[0]);hist=np.zeros((3,n,3,2048),np.int64)
    change=np.zeros((2,n,4),np.int64)
    for start in range(0,n,4):
        ids=np.arange(start,min(n,start+4))
        x,_,_=batch(ds,ids,True)
        masks=[]
        for k,m in enumerate(models):
            with torch.autocast('mps',dtype=torch.float16):z,_=m(x)
            q=(z.float().sigmoid()*2047).round().int().cpu().numpy()
            for j,i in enumerate(ids):
                y=ds[1][i].astype(bool);t=ds[2][i].astype(bool)
                for c,sel in enumerate([~y,y,t]):hist[k,i,c]=np.bincount(q[j][sel],minlength=2048)
            if thresholds is not None:masks.append(q>=thresholds[k])
        if thresholds is not None:
            for j,i in enumerate(ids):
                t=ds[2][i].astype(bool)
                a=masks[0][j][t]
                for k in [1,2]:
                    b=masks[k][j][t]
                    change[k-1,i]=[(a&b).sum(),(~a&b).sum(),(a&~b).sum(),(~a&~b).sum()]
    return hist,change


def counts(hist,thresholds):
    return np.stack([np.concatenate([h[:,:,th:].sum(2),h.sum(2)],axis=1) for h,th in zip(hist,thresholds)])


def summarize_counts(c):
    fp,tp,nt,bg,pos,small=np.moveaxis(c,-1,0)
    return np.stack([nt/np.maximum(small,1),tp/np.maximum(pos+fp,1),fp/np.maximum(bg,1)],axis=-1)


def diagnostic():
    result={'policy':{},'seed':{}}
    meta=np.load('/tmp/deepcrack-feedback-v1/features.npy');area=meta[:,0]
    for seed in SEEDS:
        row={}
        for policy in POLICIES:
            folder=RUNS/f'{seed}-{policy}'
            logs=[load(f) for f in sorted(folder.glob('log-*.json'))]
            row[policy]=dict(last=logs[-1],compute=sum(x['train_seconds']+x['selection_seconds'] for x in logs if x['epoch']>1),
                             curve=[[x['epoch'],x['validation']['recall'],x['validation']['iou']] for x in logs if 'validation' in x])
        swaps=[]
        for f in sorted((RUNS/f'{seed}-guided').glob('select-*.npz')):
            e=int(f.stem.split('-')[-1]); s=np.load(f);a,b=s['dropped'],s['added'];c=s['candidates'];score=s['scores']
            q=np.load(RUNS/f'{seed}-random'/f'epoch-{e:02d}.npz');loss=np.empty(len(area));loss[q['ids']]=q['loss']
            hard=np.zeros(len(area),bool);hard[c[np.argsort(-loss[c])[:len(c)//4]]]=True
            high=c[score>=np.quantile(score,.75)]
            control=np.load(RUNS/f'{seed}-hard'/f'select-{e:02d}.npz')
            other=control['added']
            assert np.array_equal(control['dropped'],a)
            assert len(np.unique(other))==len(a) and not np.intersect1d(other,a).size
            assert not np.intersect1d(b,a).size and np.all(other//8!=a//8)
            assert np.max(np.abs(area[other]/area[a]-1),initial=0)<=.050001
            cuts=np.quantile(score[score>=np.quantile(score,.75)],[.25,.5,.75])
            lookup=np.full(len(area),np.nan);lookup[c]=score
            assert np.array_equal(np.searchsorted(cuts,lookup[b]),np.searchsorted(cuts,lookup[other]))
            for policy,repeats in [('hard',other),('guided',b)]:
                with np.load(RUNS/f'{seed}-{policy}'/f'epoch-{e:02d}.npz') as trace:
                    visits=np.bincount(trace['ids'],minlength=len(area))
                assert np.array_equal(np.flatnonzero(visits==0),np.sort(a))
                assert np.array_equal(np.flatnonzero(visits==2),np.sort(repeats)) and visits.max()<=2
            swaps.append(dict(epoch=e,n=len(a),changed_slots=int((b!=other).sum()),
                      distinct_added_ids=int(np.sum(~np.isin(b,other))),hit_added=float(hard[b].mean()) if len(b) else None,hit_candidate=float(hard[high].mean()),
                      hit_uniform=float(hard[c].mean()),exposure=float((area[b].sum()-area[a].sum())/area.sum()),
                      max_area_error=float(np.max(abs(area[b]/area[a]-1))) if len(a) else 0))
            assert len(np.unique(b))==len(b) and np.all(a//8!=b//8) and not np.intersect1d(s['donor']//8,b//8).size
        row['swaps']=swaps;result['seed'][seed]=row
    return result


def main():
    val,te=data('val'),data('test')
    original=[];samefp=[];flips=[];thresholds=[];move={}
    for seed in SEEDS:
        common=torch.load(RUNS/f'{seed}-warm.pt',weights_only=False,map_location='cpu')['model'];models=[];states=[]
        for policy in POLICIES:
            m=UNet().to('mps').eval()
            state=torch.load(RUNS/f'{seed}-{policy}'/'weights-60.pt',map_location='cpu',weights_only=True)
            m.load_state_dict(state);models.append(m);states.append(state)
        names=[n for n,_ in models[0].named_parameters()]
        move[seed]={}
        for epoch in (5,15,30,60):
            st=[torch.load(RUNS/f'{seed}-{pol}'/f'weights-{epoch}.pt',map_location='cpu',weights_only=True) for pol in POLICIES]
            vec=[torch.cat([(w[n]-common[n]).flatten() for n in names]) for w in st]
            move[seed][epoch]=[float(torch.nn.functional.cosine_similarity(vec[0],v,dim=0)) for v in vec[1:]]
        hv,_=audit_predictions(models,val);th=[];fpr=[]
        for h in hv:
            bg,pos,_=h.sum(0); fp=bg[::-1].cumsum()[::-1]; tp=pos[::-1].cumsum()[::-1]
            th.append(int(np.argmax(2*tp/(pos.sum()+fp+tp))));fpr.append(fp/bg.sum())
        assert th==[load(RUNS/f'{seed}-{pol}'/'log-60.json')['threshold'] for pol in POLICIES]
        other=[int(np.argmin(np.abs(f-fpr[0][th[0]]))) for f in fpr]
        ht,change=audit_predictions(models,te,th);original.append(counts(ht,th));samefp.append(counts(ht,other));flips.append(change);thresholds.append([th,other])
    original=np.array(original);samefp=np.array(samefp)
    np.savez_compressed(ROOT/'test-by-photo.npz',counts=original,matched_val_fpr_counts=samefp,changes=flips,thresholds=thresholds)
    manifest=load(ROOT/'manifest.json'); independent=np.array([f not in set(manifest['test_prefix_overlap']) for f in manifest['files']['test']])
    stats=diagnostic();stats['movement']=move;stats['results']={}
    for name,c in [('main',original),('matched_val_fpr',samefp),('different_filename_prefix',original[:,:,independent])]:
        per=summarize_counts(c.sum(2)); gen=np.random.default_rng(475);boots=[]
        for _ in range(3000):
            idx=gen.integers(c.shape[2],size=c.shape[2]); boot=summarize_counts(c[:,:,idx].sum(2)).mean(0);boots.append([boot[1]-boot[0],boot[2]-boot[0],boot[2]-boot[1]])
        stats['results'][name]=dict(n=c.shape[2],per_seed=per.tolist(),mean=per.mean(0).tolist(),interval=np.quantile(boots,[.025,.975],axis=0).tolist())
    c=np.array(flips).sum(2);stats['thin_transitions']=(c/c.sum(2,keepdims=True)).tolist()
    dump(ROOT/'results.json',stats)
    print('test complete',stats['results']['main'],flush=True)


if __name__=='__main__':main()
