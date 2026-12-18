"""Point-only training receives coordinates after simulated annotation."""
import copy,json,zipfile
import numpy as np
import torch
from torch.nn import functional as F
from evaluate import ROOT,CK,SEEDS,r,aigle,audit,predict,threshold,thin,counts
def esar():
    z=zipfile.ZipFile('/tmp/crack-aigle.zip')
    rows=[]
    for k in sorted(z.namelist()):
        if '/GROUND_TRUTH/ESAR/' in k and k.endswith('.png'):
            name=k.split('/')[-1][:-4]
            x=r.image(z,'TITS/IMAGES/ESAR/Im_'+name+'.jpg')
            m=r.image(z,k)==0
            assert x.shape==m.shape
            rows.append((x,m,name))
    assert len(rows)==15
    return rows[:5],rows[5:]
def simulate(rows):
    rng=np.random.default_rng(818)
    dy,dx=np.mgrid[-12:13,-12:13]
    offsets=np.argwhere((dy**2+dx**2>=16)&(dy**2+dx**2<=144))-12
    marks=[]
    for x,m,key in rows:
        pts=np.argwhere(m)
        for j in rng.choice(len(pts),min(2,len(pts)),replace=False):
            pos=pts[j];cand=pos+offsets
            cand=cand[((cand>=0)&(cand<np.array(m.shape))).all(1)]
            neg=cand[~m[tuple(cand.T)]]
            if not len(neg): continue
            marks.append(dict(image=key,pos=pos.tolist(),neg=neg[rng.integers(len(neg))].tolist()))
    return marks
def fit(base,images,marks,seed,mode):
    rng=np.random.default_rng(seed)
    xs=[];pairs=[]
    for item in marks:
        pos=np.array(item['pos']);neg=np.array(item['neg']);x=images[item['image']]
        for _ in range(16):
            y,c=np.clip(pos-48+rng.integers(-18,19,2),0,np.array(x.shape)-96)
            xs.append(x[y:y+96,c:c+96]); pairs.append([pos-[y,c],neg-[y,c]])
    xy=r.tensor(xs)/255; coords=np.array(pairs);net=copy.deepcopy(base)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    for _ in range(32):
        ids=rng.choice(len(xs),16,replace=False); pred=net(xy[ids])[:,0]
        pp,nn=coords[ids,0],coords[ids,1];idx=np.arange(len(ids))
        a=pred[idx,pp[:,0],pp[:,1]];b=pred[idx,nn[:,0],nn[:,1]]
        loss=F.softplus(b-a).mean() if mode=='rank' else (F.softplus(-a)+F.softplus(b)).mean()/2
        opt.zero_grad();loss.backward();opt.step()
    return net.eval()
def main():
    _,cp,cq,extra=r.data();ap,aq,aa=aigle();support,eq=esar()
    audit([sum(cp,[])+cq,aa,support+eq])
    out=ROOT/'points';out.mkdir(exist_ok=True)
    (ROOT/'esar-panels.json').write_text(json.dumps(dict(support=[x[2] for x in support],query=[x[2] for x in eq])))
    for d,panels,q in [('CFD',cp,cq),('Aigle',ap,aq),('ESAR',[support],eq)]:
        centers=[thin(row[1]) for row in q]
        for p,s in enumerate(panels):
            marks=simulate(s); (out/f'marks-{d}-{p}.json').write_text(json.dumps(marks))
            for seed in SEEDS:
                path=out/f'{d}-{seed}-{p}.json'
                if path.exists():continue
                base=r.sm.model().to(r.device);base.load_state_dict(torch.load(CK/f'{seed}-mature.pt'));base.eval()
                result={}
                for mode in ['frozen','source','target','bce','rank']:
                    if mode=='frozen': net=base
                    elif mode=='source':net=r.adapt(base,extra[p],seed)
                    elif mode=='target':net=r.adapt(base,s,seed)
                    else:net=fit(base,{k:x for x,m,k in s},marks,seed,mode)
                    scores=predict(net,q)
                    oracle=threshold(scores,q)
                    op=float(np.quantile(np.concatenate([a.ravel() for a in predict(net,s)]),.99))
                    result[mode]=dict(diagnostic=counts(scores,q,centers,oracle),operational=counts(scores,q,centers,op),operating=op,oracle=oracle)
                path.write_text(json.dumps(result)); print(path.name,len(marks),flush=True)
if __name__=='__main__': main()
