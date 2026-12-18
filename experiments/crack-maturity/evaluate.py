"""Paired maturity, label-source, and correspondence controls on two real road datasets."""
import copy, hashlib, json, zipfile
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
import torch
from torch.nn import functional as F
import run as r
from mature import ROOT, CK, SEEDS

def thin(m):
    d=nd.distance_transform_edt(m)
    return m & (d<=1.5) & (d==nd.maximum_filter(d,3))

def aigle():
    path=Path('/tmp/crack-aigle.zip')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='c5b2494bb2ebc96a389f8ef9243819a8b8be647889b895e8cf1a4b08ca84be6d'
    rows={}
    with zipfile.ZipFile(path) as z:
        for key in sorted(z.namelist()):
            if not key.startswith('TITS/GROUND_TRUTH/AIGLE_RN/') or not key.endswith('.png'): continue
            name=Path(key).stem
            x=r.image(z,'TITS/IMAGES/AIGLE_RN/Im_'+name+'or.png')
            m=r.image(z,key)==0
            assert x.shape==m.shape
            ident=name.split('_')[-1]
            rows[ident]=(x,m,ident)
    groups=np.random.default_rng(20261120).permutation(sorted({i[:-1] for i in rows}))
    panels=[]
    for g,h,j in groups[:9].reshape(3,3):
        panels.append([rows[i] for i in (g+'a',g+'b',h+'a',h+'b',j+'a')])
    q=[rows[g+c] for g in groups[9:] for c in 'ab']
    assert len(q)==20
    ids=dict(support=[[row[2] for row in p] for p in panels],query=[r[2] for r in q])
    (ROOT/'aigle-panels.json').write_text(json.dumps(ids,indent=1))
    return panels,q,list(rows.values())

def counterfactual(base,rows,seed,shuffle):
    rng=np.random.default_rng(seed); xs=[];ys=[];zs=[];cs=[]
    for x,m,_ in rows:
        edit=nd.binary_dilation(m)
        outside=nd.distance_transform_edt(edit,return_distances=False,return_indices=True)
        erased=x[tuple(outside)]
        centers=thin(m)
        pts=np.argwhere(m);h,w=m.shape
        for j in range(32):
            if j%2 and len(pts):
                y,c=pts[rng.integers(len(pts))]
                y=int(np.clip(y-48,0,h-96));c=int(np.clip(c-48,0,w-96))
            else: y,c=rng.integers(h-95),rng.integers(w-95)
            sl=np.s_[y:y+96,c:c+96]
            xs.append(x[sl]);ys.append(m[sl]);zs.append(erased[sl]);cs.append(centers[sl])
    x,y,z,c=r.tensor(xs)/255,r.tensor(ys),r.tensor(zs)/255,r.tensor(cs).bool()
    net=copy.deepcopy(base)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    weight=torch.tensor(8.,device=r.device)
    for _ in range(32):
        ids=rng.choice(len(xs),16,replace=False)
        orig=net(x[ids]); changed=net(z[ids])
        pos=orig[c[ids]];neg=changed[c[ids]]
        if shuffle: neg=neg.roll(len(neg)//2)
        loss=F.binary_cross_entropy_with_logits(orig,y[ids],pos_weight=weight)
        if len(pos): loss=loss+.25*F.softplus(neg-pos).mean()
        opt.zero_grad(); loss.backward();opt.step()
    return net.eval()

def predict(net,rows):
    by_shape={}
    for i,(x,m,name) in enumerate(rows): by_shape.setdefault(x.shape,[]).append(i)
    output=[None]*len(rows)
    for ids in by_shape.values():
        for i,a in zip(ids,r.scores(net,[rows[i] for i in ids])):output[i]=a
    return output

def threshold(scores,rows):
    return float(np.quantile(np.concatenate([s[~m] for s,(_,m,_) in zip(scores,rows)]),.99))

def counts(scores,rows,centers,t):
    values=[]
    for s,(_,m,_),c in zip(scores,rows,centers):
        p=s>t
        values.append([int(v) for v in ((p&m).sum(),m.sum(),(p&~m).sum(),(~m).sum(),(p&c).sum(),c.sum())])
    return values

def audit(external):
    z=zipfile.ZipFile('/tmp/deepcrack-study.zip')
    digest=lambda x: hashlib.sha256(x.tobytes()).digest()
    seen={digest(r.image(z,n)) for n in z.namelist() if n.startswith(('train_img/','test_img/')) and n.endswith('.jpg')}
    for rows in external:
        hashes=[digest(t[0]) for t in rows]
        assert len(set(hashes))==len(hashes) and not seen.intersection(hashes)
        seen.update(hashes)

def main():
    _,panels,q,extra=r.data()
    ap,aq,all_aigle=aigle()
    audit([sum(panels,[])+q,all_aigle])
    out=ROOT/'measurements';out.mkdir(exist_ok=True)
    for domain,pools,query in [('CFD',panels,q),('Aigle',ap,aq)]:
        centers=[thin(row[1]) for row in query]
        for seed in SEEDS:
            assert (CK/f'{seed}-curve.json').exists()
            for stage in ('early','mature'):
                base=r.sm.model().to(r.device);base.load_state_dict(torch.load(CK/f'{seed}-{stage}.pt'));base.eval()
                fixed=predict(base,query)
                for p,support in enumerate(pools):
                    file=out/f'{domain}-{seed}-{stage}-{p}.json'
                    if file.exists(): continue
                    result={}
                    policies=('frozen','source','target')+(('aligned','shuffled') if stage=='mature' else ())
                    for policy in policies:
                        if policy=='frozen': net=base
                        elif policy in ('source','target'): net=r.adapt(base,extra[p] if policy=='source' else support,seed)
                        else: net=counterfactual(base,support,seed,policy=='shuffled')
                        sc=fixed if policy=='frozen' else predict(net,query)
                        t=threshold(predict(net,support),support); oracle=threshold(sc,query)
                        result[policy]=dict(operating=t,oracle=oracle,diagnostic=counts(sc,query,centers,oracle),operational=counts(sc,query,centers,t))
                    file.write_text(json.dumps(result));print(file.name,flush=True)
if __name__=='__main__': main()
