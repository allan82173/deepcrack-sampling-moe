"""ROC-AUC with paired resampling of seeds and the parents of positive tiles."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
def stats(prefix=""):
    files=sorted(ROOT.glob(prefix+'predict-*.npz'))
    assert len(files)==5
    rows=[]
    tables=[]
    for path in files:
        z=np.load(path); y=z['loss'];ids=z['ids']
        k=int(np.ceil(len(y)*.25))
        label=np.zeros(len(y),bool);label[np.argsort(-y,kind='stable')[:k]]=True
        _,g=np.unique(ids//16,return_inverse=True)
        ng=g.max()+1
        ix=g[label,None]*ng+g[None,~label]
        def table(w):
            return np.bincount(ix.ravel(),weights=w.ravel(),minlength=ng**2).reshape(ng,ng)
        total=table(np.ones_like(ix))
        tabs=[];metrics={}
        for name,sc in [('learned',z['scores']),('area',-z['area'])]:
            comp=sc[label,None]-sc[None,~label]
            wins=table((comp>0)+.5*(comp==0))
            tabs.append(wins)
            # Expected precision in case of ties at the k-th score.
            cut=np.sort(sc)[-k];above=sc>cut; ties=sc==cut
            precision=(label[above].sum()+(k-above.sum())*label[ties].mean())/k
            metrics[name]=[wins.sum()/total.sum(),precision]
        tables.append([*tabs,total]);rows.append(metrics)
    T=np.asarray(tables)
    rng=np.random.default_rng(20261127)
    out=[]
    for _ in range(100):
        gp=rng.multinomial(ng,np.repeat(1/ng,ng),size=100)
        s=rng.integers(len(files),size=(100,len(files)))
        mass=np.einsum('bi,stij,bj->bst',gp,T,gp,optimize=True)
        sample=mass[np.arange(100)[:,None],s]
        with np.errstate(divide='ignore',invalid='ignore'):
            auc=(sample[:,:,:2]/sample[:,:,2,None]).mean(1)
        out.append(np.column_stack((auc,auc[:,0]-auc[:,1])))
    boot=np.concatenate(out)
    mean={name:np.mean([r[name] for r in rows],axis=0).tolist() for name in rows[0]}
    obj=dict(tiles=len(y),parents=int(ng),high=k,chance_precision=k/len(y),means_auc_precision=mean,
             auc_ci95=np.nanquantile(boot,[.025,.975],axis=0).T.tolist(),seeds=rows)
    (ROOT/(prefix+'prediction-summary.json')).write_text(json.dumps(obj,indent=2))
    print(obj)
if __name__=='__main__':stats()
