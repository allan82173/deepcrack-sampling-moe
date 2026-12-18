import csv,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
data=[json.loads(p.read_text()) for p in (root/'runs').glob('*.json')]
def rates(a):
    tp,fg,fp,bg,ct,cn=a.T
    return np.stack((tp/fg,fp/bg,tp/(fg+fp),ct/cn),axis=-1)*100
def matrix(policy,metric):
    rows=sorted((d for d in data if d['policy']==policy),key=lambda d:(d['seed'],d['panel']))
    assert len(rows)==9
    return np.array([d[metric] for d in rows])
policies=sorted(set(d['policy'] for d in data))
summary={}
for p in policies:
    ops=rates(matrix(p,'counts').sum(1)); diag=rates(matrix(p,'diagnostic').sum(1))
    summary[p]=dict(recall=ops[:,0].mean(),fpr=ops[:,1].mean(),iou=ops[:,2].mean(),thin=ops[:,3].mean(),fixed=diag[:,0].mean(),fixedthin=diag[:,3].mean(),passed=int((ops[:,1]<=1.5).sum()),fpr_range=[ops[:,1].min(),ops[:,1].max()])
pairs=[('full','threshold'),('full','extra_source'),('full','head'),('extra_source','threshold'),('threshold','source')]
if 'target_shift' in policies:pairs += [('full','target_shift'),('extra_source','source_shift')]
diff={}
for a,b in pairs:
    aa=matrix(a,'diagnostic');bb=matrix(b,'diagnostic')
    assert np.array_equal(aa[:,:,1],bb[:,:,1])
    tp=(aa[:,:,0]-bb[:,:,0]).mean(axis=0);pos=aa[0,:,1]
    bootstrap=np.random.default_rng(322).integers(0,len(pos),(5000,len(pos)))
    ci=np.quantile(tp[bootstrap].sum(1)/pos[bootstrap].sum(1)*100,[.025,.975])
    effects=(rates(aa.sum(1))[:,0]-rates(bb.sum(1))[:,0]).reshape(3,3)
    diff[a+'-'+b]=dict(delta=effects.mean(),ci=ci.tolist(),panels=effects.mean(0).tolist(),seeds=effects.mean(1).tolist())
out=dict(means=summary,difference=diff)
(root/'summary.json').write_text(json.dumps(out,indent=2))
with (root/'results.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow(['policy','seed','panel','threshold_source','recall_pct','fpr_pct','iou_pct','thin_recall_pct'])
    for d in sorted(data,key=lambda d:(d['policy'],d['seed'],d['panel'])):
        for m in ['counts','diagnostic']:writer.writerow([d['policy'],d['seed'],d['panel'],m,*rates(np.array(d[m]).sum(0))])
print(json.dumps(out,indent=1))
