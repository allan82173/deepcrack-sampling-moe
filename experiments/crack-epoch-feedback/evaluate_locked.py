"""Paired final analysis. Run only after the selection and confirmation seeds are frozen."""
from core import *

def evaluate_pair(labels, name='confirmation', retained=False):
    d,pos,neg,held,cut=parts()
    take=(held[:,None]*16+np.arange(16)).ravel()
    # Do not retain a second full copy of the entire train set in RAM.
    for key in ['x','y','ft','counts']:
        setattr(d,key,getattr(d,key)[take])
    counts=[[],[]]
    items=[]
    for pair in labels:
        row=[]
        for k,label in enumerate(pair):
            result=json.loads((ART/label/'result.json').read_text())
            seed=result['seed']
            if retained:result=result['best_validation_checkpoint']
            m,_=create(seed);m.load_state_dict(torch.load(result['checkpoint'],map_location='cpu',weights_only=True))
            metric,by_image=test(m,d,cut,result['threshold'])
            counts[k].append(by_image);row.append(dict(label=label,metrics=metric))
            del m
        items.append(row)
    a,b=map(np.asarray,counts)
    rng=np.random.default_rng(20261128)
    def mvec(c):
        tp,fp,npix,nbg,thin_tp,thinpix=np.moveaxis(c,-1,0)
        return np.stack([thin_tp/np.maximum(1,thinpix),tp/np.maximum(1,npix+fp),fp/np.maximum(1,nbg)],axis=-1)
    # Mean of per-seed metrics, each pooled over all sampled image pixels.
    diff=mvec(b.sum(1))-mvec(a.sum(1))
    boots=[]
    for _ in range(5000):
        si=rng.integers(len(a),size=len(a));pi=rng.integers(len(held),size=len(held))
        if not a[:,pi,5].sum():continue
        boots.append((mvec(b[si][:,pi].sum(1))-mvec(a[si][:,pi].sum(1))).mean(0))
    lo,hi=np.quantile(boots,[.025,.975],axis=0)
    np.savez_compressed(ART/f'{name}-paired-counts.npz',random=a,candidate=b,parents=held)
    summary=dict(n_seeds=len(a),n_patches=len(held),n_thin_patches=int((a[0,:,5]>0).sum()),arms=items,
        metrics=['thin_recall','iou','fpr'],mean_delta=diff.mean(0).tolist(),ci_low=lo.tolist(),ci_high=hi.tolist())
    write(ART/f'{name}-test.json',summary)
    return summary
