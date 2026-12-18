"""Exploratory spatial-alignment control prompted by source-only training gain."""
import json
import numpy as np
from scipy import ndimage as nd
from run import data,fit_source,adapt,scores,metrics,out
def main():
    src,panels,q,extra=data()
    qm=np.stack([r[1] for r in q]);dist=np.stack([nd.distance_transform_edt(m) for m in qm])
    thin=qm&(dist<=1.5)&(dist==nd.maximum_filter(dist,size=(1,3,3)))
    del dist
    for seed in (17,29,43):
        base,_=fit_source(src,seed)
        for p,sup in enumerate(panels):
            for label,pool in [('target_shift',sup),('source_shift',extra[p])]:
                net=adapt(base,pool,seed,shift=True)
                sq=scores(net,q);op=float(np.quantile(scores(net,sup)[~np.stack([r[1] for r in sup])],.99))
                oracle=float(np.quantile(sq[~qm],.99))
                rec=dict(seed=seed,panel=p,policy=label,operating=op,oracle=oracle,counts=metrics(sq,qm,thin,op).tolist(),diagnostic=metrics(sq,qm,thin,oracle).tolist())
                (out/f'{seed}-{p}-{label}.json').write_text(json.dumps(rec))
        print('finished shift',seed,flush=True)
if __name__=='__main__':main()
