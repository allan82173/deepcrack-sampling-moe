"""Confirmation on quarantined multi-region images; abstain on region IDs >2."""
from run import *
dest=root/'reserve-runs'
dest.mkdir(exist_ok=True)
z=zipfile.ZipFile('/tmp/crack-cfd.zip')
q=[]; valid=[]
for n in sorted(i for i in z.namelist() if i.endswith('.mat')):
    g=loadmat(io.BytesIO(z.read(n)),simplify_cells=True)['groundTruth']['Segmentation']
    if g.max()<=2:continue
    q.append((image(z,n.replace('/groundTruth/','/image/').replace('.mat','.jpg')),g==2,Path(n).stem))
    valid.append(g<=2)
assert len(q)==22
src,panels,_,extra=data()
qm=np.stack([r[1] for r in q]);bg=np.stack(valid)&~qm
dist=np.stack([nd.distance_transform_edt(m) for m in qm])
thin=qm&(dist<=1.5)&(dist==nd.maximum_filter(dist,size=(1,3,3)))
def count(s,t):
    a=metrics(s,qm,thin,t);a[:,2]=((s>t)&bg).sum((1,2));a[:,3]=bg.sum((1,2))
    return a.tolist()
(root/'reserve-ids.json').write_text(json.dumps([r[2] for r in q]))
for seed in (61,79,97):
    base,src_th=fit_source(src,seed)
    orig=scores(base,q)
    for p,support in enumerate(panels):
        support_mask=np.stack([r[1] for r in support])
        for label in ('source','threshold','full','extra_source'):
            net=base if label in ('source','threshold') else adapt(base,support if label=='full' else extra[p],seed)
            op=src_th if label=='source' else float(np.quantile(scores(net,support)[~support_mask],.99))
            sq=orig if net is base else scores(net,q);oracle=float(np.quantile(sq[bg],.99))
            rec=dict(seed=seed,panel=p,policy=label,operating=op,oracle=oracle,counts=count(sq,op),diagnostic=count(sq,oracle))
            (dest/f'{seed}-{p}-{label}.json').write_text(json.dumps(rec))
    print('finished reserve',seed,flush=True)
