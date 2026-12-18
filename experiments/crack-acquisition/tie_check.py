"""Audit tied cutoff scores. Interpolate the empirical ROC only where FPR differs by >0.0001 pp."""
from core import *
from train import parts
def correct():
    for domain in DOMAINS:
        mf=json.loads((ROOT/f'{domain}-manifest.json').read_text());ds=Dataset(domain)
        qi=[k for k,_ in mf['query']];qx=[ds.image(k) for k in qi];qm=[ds.mask(k) for k in qi]
        crops=[parts(x,m) for x,m in zip(qx,qm)];vx=np.concatenate([a for a,_,_ in crops])
        masks=np.stack([b for _,b,_ in crops]);centers=np.stack([c for _,_,c in crops])
        fc=[thin(m) for m in qm];whole=json.loads((ROOT/f'{domain}-whole-selection.json').read_text())
        for folder in ('results-29','results-43','full-29'):
            for path in sorted((ROOT/folder).glob(f'{domain}-*.json')):
                result=json.loads(path.read_text());raw=np.array(result['diagnostic']);num=raw.sum(0)
                if abs(100*num[4]/num[5]-1)<=.0001:continue
                _,p,arch,method=path.stem.split('-');p=int(p);stage=int(folder.split('-')[-1])
                ids=whole[p]['chosen'] if method=='whole_joint' else mf['panels'][p]['policies']['joint' if method=='frozen' else method]
                model=net(arch,stage)
                if method!='frozen':model=r.adapt(model,[(ds.image(k),ds.mask(k),k) for k in ids],stage)
                th=result['thresholds'][0];ties=[]
                def row(s,m,c,orig):
                    strict=s>th;eq=s==th
                    check=[int(strict[c].sum()),int(c.sum()),int(strict[m].sum()),int(m.sum()),int((strict&~m).sum()),int((~m).sum())]
                    assert np.array_equal(orig,check),(path,check,orig)
                    return [int(eq[c].sum()),int(eq[m].sum()),int((eq&~m).sum())]
                if folder.startswith('full'):
                    with torch.inference_mode():
                        for x,m,c,orig in zip(qx,qm,fc,raw):
                            a=r.tensor([x])/255;s=model(a)[0,0].cpu().numpy()
                            ties.append(row(s,m,c,orig))
                else:
                    ss=logits(model,vx).reshape(masks.shape)
                    ties=[row(s,m,c,orig) for s,m,c,orig in zip(ss,masks,centers,raw)]
                eq=np.array(ties);frac=(num[5]*.01-num[4])/eq[:,2].sum();assert 0<=frac<=1
                target=raw.astype(float);target[:,::2]+=eq*frac
                result.update(tie_fraction=float(frac),tie_counts=ties,diagnostic_at_1pct=target.tolist())
                save(path,result)
            print(domain,folder,flush=True)
if __name__=='__main__':correct()
