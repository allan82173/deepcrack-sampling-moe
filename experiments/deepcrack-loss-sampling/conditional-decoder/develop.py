import json,sys,hashlib
from pathlib import Path
import numpy as np
from gate import *
E=OUT.parent/'early-decoder';sys.path.insert(0,str(E))
from train import prepare,rng,RUNS,CACHE
ft=np.load(CACHE/'features.npy')
labels={(r['seed'],r['epoch'],r['batch']):r['loss_gain'][2] for r in json.loads((E/'replay.json').read_text())}
rows=[]
for seed in (307,919):
    for ep in range(2,6):
        ids,drop,h,pos,opts,_=prepare(seed,ep,ft[:,0]);prior=lossbank(seed,ep,RUNS)
        rec=json.loads((E/str(seed)/f'epoch-{ep:02}.json').read_text())['records']
        byj={j:(j,c,s) for j,c,s in rec};used=np.zeros(2160,bool);used[h]=True
        rr=rng(seed,ep,1331)
        for b in range(135):
            js=np.flatnonzero(pos//16==b);cs=propose(js,h,used,opts,rr);found=[]
            feat=cheap_features(ep,b,ids[b*16:(b+1)*16],js,h,cs,drop,pos,ft,prior)
            for j,c in zip(js,cs):
                c=np.array([t for t in c if t==h[j] or not used[t]])
                if len(c)<2:continue
                r=byj[j];assert np.array_equal(c,r[1])
                win=c[np.argmax(r[2])];used[h[j]]=False;used[win]=True;found.append(r)
            key=(seed,ep,b)
            if key in labels:
                rows.append(dict(seed=seed,epoch=ep,batch=b,cheap=feat,rich=rich_features(ep,b,feat,found,h,ft,prior),y=labels[key]))
assert len(rows)==184 and sum(r['y']>0 for r in rows)==92
m={}
for typ in ('cheap','rich'):
    for hold in (307,919):
        train=[r for r in rows if r['seed']!=hold]
        mod=fit([r[typ] for r in train],[r['y'] for r in train])
        for r in rows:
            if r['seed']==hold:r[typ+'_oof']=probability(mod,r[typ])
    m[typ]=fit([r[typ] for r in rows],[r['y'] for r in rows])
(OUT/'development.json').write_text(json.dumps(rows))
(OUT/'model.json').write_text(json.dumps(m,indent=2))
print('model sha256',hashlib.sha256((OUT/'model.json').read_bytes()).hexdigest())
for s in (307,919):
    a=[r for r in rows if r['seed']==s]
    print(s,[(k,auc([r['y'] for r in a],[r[k+'_oof'] for r in a])) for k in m])
for key in m['rich']['names']:
    row=[np.mean([r['rich'][key] for r in rows if (r['y']>0)==v]) for v in (True,False)]
    print(key,*np.round(row,5))
