"""Nested positive/negative click sets; identical number of updates at each density."""
from clicks import *
def extend(rows,marks,n):
    rng=np.random.default_rng(1923)
    out=[]
    dy,dx=np.mgrid[-12:13,-12:13]
    offsets=np.argwhere((dy**2+dx**2>=16)&(dy**2+dx**2<=144))-12
    for x,m,key in rows:
        old=[a for a in marks if a['image']==key]
        chosen={tuple(a['pos']) for a in old}
        pts=np.argwhere(m)
        # Always generate the full list before slicing, preserving nesting across images.
        for j in rng.permutation(len(pts)):
            if len(old)>=32:break
            pos=pts[j]
            if tuple(pos) in chosen:continue
            cand=pos+offsets;cand=cand[((cand>=0)&(cand<np.array(m.shape))).all(1)]
            neg=cand[~m[tuple(cand.T)]]
            if len(neg):
                old.append(dict(image=key,pos=pos.tolist(),neg=neg[rng.integers(len(neg))].tolist()))
                chosen.add(tuple(pos))
        out.extend(old[:n])
    return out
def main():
    _,cp,cq,_=r.data();ap,aq,_=aigle();s,eq=esar();out=ROOT/'dose';out.mkdir(exist_ok=True)
    for d,panels,q in [('CFD',cp,cq),('Aigle',ap,aq),('ESAR',[s],eq)]:
        centers=[thin(row[1]) for row in q]
        for p,support in enumerate(panels):
            images={k:x for x,_,k in support};initial=simulate(support)
            for n in (8,32):
                marks=extend(support,initial,n); (out/f'marks-{d}-{p}-{n}.json').write_text(json.dumps(marks))
                for seed in SEEDS:
                    path=out/f'{d}-{seed}-{p}-{n}.json'
                    if path.exists():continue
                    base=r.sm.model().to(r.device);base.load_state_dict(torch.load(CK/f'{seed}-mature.pt'));base.eval()
                    res={}
                    for mode in ('bce','rank'):
                        net=fit(base,images,marks,seed,mode);sc=predict(net,q)
                        oracle=threshold(sc,q);op=float(np.quantile(np.concatenate([v.ravel() for v in predict(net,support)]),.99))
                        res[mode]=dict(diagnostic=counts(sc,q,centers,oracle),operational=counts(sc,q,centers,op),oracle=oracle,operating=op)
                    path.write_text(json.dumps(res));print(path.name,flush=True)
if __name__=='__main__':main()
