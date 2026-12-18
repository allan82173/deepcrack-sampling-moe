from external import *
def histogram_source(source,support):
    def hist(rows):
        return sum((np.bincount(x.ravel(),minlength=256) for x,_,_ in rows),np.zeros(256,dtype=np.int64))
    hs=hist(source);ht=hist(support)
    cdf=np.cumsum(ht)/ht.sum()
    mapping=np.searchsorted(cdf,(np.cumsum(hs)-.5*hs)/hs.sum()).clip(0,255).astype('uint8')
    return [(mapping[x],m,k) for x,m,k in source]
def main():
    _,cp,cq,extra=r.data();ap,aq,_=aigle();tp,tq,_=tree()
    out=ROOT/'cost';out.mkdir(exist_ok=True)
    for domain,panels,q in [('CFD',cp,cq),('Aigle',ap,aq),('CrackTree',tp,tq)]:
        centers=[thin(row[1]) for row in q]
        for arch,f,ck in [('dilated',r.sm.model,CK),('unet',SmallUNet,ROOT/'unet'/'checkpoints')]:
            for seed in SEEDS:
                assert (ck/f'{seed}-curve.json').exists()
                base=f().to(r.device);base.load_state_dict(torch.load(ck/f'{seed}-mature.pt'));base.eval()
                for p,s in enumerate(panels):
                    path=out/f'{domain}-{arch}-{seed}-{p}.json'
                    if path.exists():continue
                    result={}
                    for mode in ['hist','shift','target']:
                        trainrows=histogram_source(extra[p],s) if mode=='hist' else s
                        net=r.adapt(base,trainrows,seed,shift=mode=='shift')
                        sq=predict(net,q); oracle=threshold(sq,q)
                        op=float(np.quantile(np.concatenate([v.ravel() for v in predict(net,s)]),.99))
                        result[mode]=dict(oracle=oracle,operating=op,diagnostic=counts(sq,q,centers,oracle),operational=counts(sq,q,centers,op))
                    path.write_text(json.dumps(result));print(path.name,flush=True)
if __name__=='__main__':main()
