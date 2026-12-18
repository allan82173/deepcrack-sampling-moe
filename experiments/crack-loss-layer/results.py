import csv
import json
import sys
from pathlib import Path
import numpy as np
from layer import Ranker
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'crack-replay-matched'))
from analyze import contrast,rates
SEEDS=(127,139,151,163,179)
ARMS=('random','match','learned','rgb')
def read(p):return json.loads((ROOT/p).read_text())
def run():
    part=read('partition.json')
    held=set(part['holdout'])
    audits=[];rows=[];out={}
    for s in SEEDS:
        traces=[]
        partners=[]
        for a in ARMS:
            ids=np.load(ROOT/f'{s}-{a}-ids.npy')
            assert ids.shape==(192,8) and not (set(ids.ravel()//16)&held)
            pos,cnt=np.unique(ids[:,:4],return_counts=True)
            assert dict(zip(*np.unique(cnt,return_counts=True)))=={1:384,3:128}
            assert len(np.unique(ids[:,4:]))==768
            traces.append(ids)
            res=read(f'{s}-{a}-fit.json')
            for b,rec in enumerate(res['audit'],start=1):
                donors=np.array(rec['donors']);pool=np.array(rec['receiver']);chos=rec['selected']
                assert len(set(chos))==32 and set(chos)<=set(pool)
                past=set(ids[:48*b].ravel()//16)
                assert not (set(pool//16)&(past|set(donors//16)|held))
                assert not set(donors//16)&set(ids.ravel()//16)
                observed=np.array(rec['receiver_audit_loss'])
                truth=set(pool[np.argsort(-observed,kind='stable')[:32]])
                select=set(chos)
                precision=len(select & truth)/32
                sc=np.array(rec['score'])
                hi=np.isin(pool,list(truth))
                auc=(rankdata(sc)[hi].sum()-32*33/2)/(32*96)
                audits.append(dict(seed=s,arm=a,block=b,precision=precision,auc=auc,
                                   seconds=res['block_seconds'][b-1],diagnostic_seconds=res['diagnostic_seconds'][b-1]))
            partners.append(pos)
            data=read(f'{s}-{a}-test.json')
            for name in ('holdout','official'):
                rows.append(dict(seed=s,arm=a,split=name,**data[name]['metrics']))
        assert all(np.array_equal(partners[0],x) for x in partners)
        for arr in traces[1:]:
            assert np.array_equal(arr[:48],traces[0][:48]) and np.array_equal(arr[:,4:],traces[0][:,4:])
        for b in (1,2,3):
            pool=np.array(read(f'{s}-random-fit.json')['audit'][b-1]['receiver'])
            p=np.random.default_rng([s,b,289]).permutation(192)
            for arr in traces:
                assert np.array_equal(arr[48*b:48*(b+1),:4].ravel()[p<128],pool[p[p<128]])
    for name,records in [('runs.csv',rows),('audit.csv',audits)]:
        with (ROOT/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    for name in ('holdout','official'):
        arrays={a:np.asarray([read(f'{s}-{a}-test.json')[name]['rows'] for s in SEEDS]) for a in ARMS}
        for a in ARMS:
            assert np.array_equal(arrays[a][:,:,[2,3,5]],arrays['random'][:,:,[2,3,5]])
        out[name]=dict(means={a:rates(v.sum(1)).mean(0).tolist() for a,v in arrays.items()},
            contrasts={a:contrast([arrays['learned'],arrays[a]],[1,-1]) for a in ('random','match')},
            rgb_contrasts={a:contrast([arrays['rgb'],arrays[a]],[1,-1]) for a in ('random','match')},
            thin_patches=int((arrays['random'][0,:,5]>0).sum()),
            thin_pixels=int(arrays['random'][0,:,5].sum()),patches=arrays['random'].shape[1])
    out['receipt']={a:{k:float(np.mean([r[k] for r in audits if r['arm']==a])) for k in ['precision','auc','seconds','diagnostic_seconds']} for a in ARMS}
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2))
    print('audit and estimates complete',flush=True)
if __name__=='__main__':run()
