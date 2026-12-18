"""Exact pooled full-frame background quantile and every thin-center pixel.
Store only scores at background, foreground and thin centers; counts at exact thresholds.
"""
from core import *
import time
def support_t(model,rows):
    sw=np.concatenate([windows(x) for x,_,_ in rows])
    sm=np.concatenate([windows(m)[:,12:-12,12:-12] for _,m,_ in rows])
    return float(np.quantile(logits(model,sw)[~sm],.99))
def full_eval(model,qx,qm,qcenters,op):
    scores=[]
    with torch.inference_mode():
        for x in qx:
            t=torch.from_numpy(x.copy())[None,None].to(r.device).float()/255
            scores.append(model(t)[0,0].cpu().numpy())
    bg=np.concatenate([s[~m] for s,m in zip(scores,qm)])
    t=float(np.quantile(bg,.99,overwrite_input=True));del bg
    def counts(cut):
        vals=[]
        for s,m,c in zip(scores,qm,qcenters):
            pr=s>cut
            vals.append([int(pr[c].sum()),int(c.sum()),int(pr[m].sum()),int(m.sum()),int((pr&~m).sum()),int((~m).sum())])
        return vals
    return dict(diagnostic=counts(t),operational=counts(op),thresholds=[t,op])
def main(domain):
    mf=json.loads((ROOT/f'{domain}-manifest.json').read_text());ds=Dataset(domain)
    q=[k for k,g in mf['query']];qx=[ds.image(k) for k in q];qm=[ds.mask(k) for k in q]
    centers=[thin(m) for m in qm]
    output=ROOT/'full-29';output.mkdir(exist_ok=True)
    for p,pool in enumerate(mf['panels']):
        support={k:(ds.image(k),ds.mask(k),k) for k in pool['ids']}
        for arch in ('CNN','UNet'):
            base=net(arch,29)
            for method,ids in pool['policies'].items():
                if method not in ('joint',) and not method.startswith('random'):continue
                path=output/f'{domain}-{p}-{arch}-{method}.json'
                if path.exists():continue
                rows=[support[k] for k in ids];model=r.adapt(base,rows,29)
                op=json.loads((ROOT/'results-29'/path.name).read_text())['thresholds'][1]
                record=full_eval(model,qx,qm,centers,op);save(path,record)
            print(domain,p,arch,flush=True)
if __name__=='__main__':
    for domain in DOMAINS:main(domain)
