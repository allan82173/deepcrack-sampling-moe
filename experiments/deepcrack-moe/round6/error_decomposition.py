"""Post-lock attribution of score changes across photos. No checkpoint or threshold tuning."""
import json,re
from common import R,E1,top,v,recall
import numpy as np
manifest=json.loads((R.parents[1]/'deepcrack-bottleneck/manifest.json').read_text())['files']
def report(part):
    names=manifest[part]
    pref=np.array([re.sub(r'-\d+$','',n.split('/')[-1].split('.')[0]) for n in names])
    h=[np.load(folder/('hist.npz' if part=='val' else 'test.npz'))[part] for folder in (E1,R/'1201-six-C')]
    def once(a):
        s=top(a)
        bg=s[:,0].sum(0)
        goal=.006*bg[0]
        i=int((bg>goal).sum())
        w=(goal-bg[i])/(bg[i-1]-bg[i])
        ids=s[:,:,i]*(1-w)+s[:,:,i-1]*w
        fp,fg,t,c,near=ids.T
        return np.stack([t,fg-t,near,fp-near],axis=1)
    p,q=map(once,h)
    diff=q-p
    count=h[0].sum((0,2)).astype(float)
    delta=recall(h[1].sum(0))-recall(h[0].sum(0))
    np.testing.assert_allclose(100*diff[:,:2].sum(0)/[count[2],count[1]-count[2]],delta[:2])
    groups=np.unique(pref)
    loo=np.array([recall(h[1][pref!=j].sum(0))-recall(h[0][pref!=j].sum(0)) for j in groups])
    rows={n:row.tolist() for n,row in zip(names,diff)}
    rank=np.argsort(diff[:,1])
    d=dict(delta=delta.tolist(),d_fp_near_far=diff[:,2:].sum(0).tolist(), n_fp_near_far=[a[:,2:].sum(0).tolist() for a in [p,q]],thin_thick_pixels=[count[2],count[1]-count[2]],delta_pixels=diff[:,:2].sum(0).tolist(),
       group_loo_min=loo.min(0).tolist(),group_loo_max=loo.max(0).tolist(),
       group_loo_negative=(loo<0).sum(0).tolist(), groups=len(groups),n_negative=(diff[:,:2]<0).sum(0).tolist(),
       n_positive=(diff[:,:2]>0).sum(0).tolist(),worst_thick={names[i]:rows[names[i]] for i in rank[:5]},first_five=diff[rank[:5],1].sum())
    print(part,d)
    return dict(summary=d,columns=['thin TP','thick TP','near FP','far FP'],per_photo=rows)
v.dump(R/'post_lock.json',{k:report(k) for k in ['val','test']})
