"""Only after both blind manifests exist, reveal selected masks and score on common query."""
from core import *
def parts(x,m):
    w=windows(x);v=windows(m)
    center=np.stack([thin(t)[12:-12,12:-12] for t in v])
    return w,v[:,12:-12,12:-12],center
def metric(s,m,c,t):
    pred=s>t;axes=(1,2,3)
    return np.stack(((pred&c).sum(axes),c.sum(axes),(pred&m).sum(axes),m.sum(axes),(pred&~m).sum(axes),(~m).sum(axes)),axis=1).tolist()
def evaluate(domain,seed):
    m=json.loads((ROOT/f'{domain}-manifest.json').read_text())
    d=Dataset(domain)
    q=[p[0] for p in m['query']]
    examples=[parts(d.image(i),d.mask(i)) for i in q]
    qx=np.concatenate([a for a,_,_ in examples]);qm=np.stack([b for _,b,_ in examples]);qc=np.stack([c for _,_,c in examples])
    assert qm.mean()<.3 and qc.sum()>0,(domain,qm.mean(),qc.sum())
    folder=ROOT/f'results-{seed}';folder.mkdir(exist_ok=True)
    for i,panel in enumerate(m['panels']):
        support={k:(d.image(k),d.mask(k),k) for k in panel['ids']}
        for x,mask,k in support.values(): assert x.shape==mask.shape and mask.mean()<.4,(k,mask.mean())
        yields={k:[int(mask.sum()),int(thin(mask).sum()),int(mask.size)] for k,(_,mask,_) in support.items()}
        save(ROOT/f'{domain}-{i}-yield.json',yields)
        for arch in ('CNN','UNet'):
            base=net(arch,seed)
            for method,ids in [ ('frozen',panel['policies']['joint']) ]+list(panel['policies'].items()):
                path=folder/f'{domain}-{i}-{arch}-{method}.json'
                if path.exists():continue
                rows=[support[k] for k in ids]
                model=base if method=='frozen' else r.adapt(base,rows,seed)
                scores=logits(model,qx).reshape(qm.shape);oracle=float(np.quantile(scores[~qm],.99))
                sw=np.concatenate([windows(x) for x,_,_ in rows]);sm=np.concatenate([windows(m)[:,12:-12,12:-12] for _,m,_ in rows])
                op=float(np.quantile(logits(model,sw)[~sm],.99))
                save(path,dict(support=ids,diagnostic=metric(scores,qm,qc,oracle),operational=metric(scores,qm,qc,op),thresholds=[oracle,op]))
            print(domain,i,arch,'complete',flush=True)
if __name__=='__main__':
    assert all((ROOT/f'{name}-manifest.json').exists() for name in DOMAINS)
    for name in DOMAINS:evaluate(name,int(sys.argv[1]) if len(sys.argv)>1 else 29)
