"""Summarize the frozen runs and paired group-bootstrap uncertainty."""
import csv,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
seeds=[17,29,43]
policies=['clean','all','absolute','relative','matched']
metrics=['weak_recall','thin_recall','fpr','iou','recall']
records={(p,s):json.loads((root/'results'/f'{p}-{s}-test.json').read_text()) for p in policies for s in seeds}
with (root/'metrics.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['split','policy','seed',*metrics])
    for (p,s),r in records.items():
        for phase in ['val','test']:w.writerow([phase,p,s,*[r[phase][m] for m in metrics]])
means={p:{m:np.mean([records[p,s]['test'][m]*100 for s in seeds]) for m in metrics} for p in policies}
diffs={}
for p in ['absolute','matched','clean','all']:
    groups=sorted(records[p,17]['weak_by_group'])
    def matrix(q):
        return np.mean([[records[q,s]['weak_by_group'][g] for g in groups] for s in seeds],axis=0)
    a,b=matrix('relative'),matrix(p)
    assert np.all(a[:,1]==b[:,1])
    sample=np.random.default_rng(315).integers(0,len(groups),(5000,len(groups)))
    boot=((a[:,0]-b[:,0])[sample].sum(1)/a[:,1][sample].sum(1))*100
    diffs[p]=dict(mean=means['relative']['weak_recall']-means[p]['weak_recall'],ci=np.quantile(boot,[.025,.975]).tolist(),by_seed=[100*(records['relative',s]['test']['weak_recall']-records[p,s]['test']['weak_recall']) for s in seeds])
result={'means_pct':means,'relative_minus_other_pp':diffs}
(root/'summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
