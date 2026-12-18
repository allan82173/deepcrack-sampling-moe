from pathlib import Path
import json,csv
import numpy as np
root=Path(__file__).resolve().parent
rows=[json.loads(p.read_text()) for p in (root/'reserve-runs').glob('*.json')]
summary={}
with (root/'reserve-results.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['policy','seed','panel','mode','recall_pct','fpr_pct','thin_pct','iou_pct'])
    for policy in ('source','threshold','full','extra_source'):
        records=sorted([r for r in rows if r['policy']==policy],key=lambda d:(d['seed'],d['panel']))
        assert len(records)==9
        for mode in ('counts','diagnostic'):
            values=[]
            for r in records:
                tp,fg,fp,bg,cp,cn=np.array(r[mode]).sum(0)
                v=np.array([tp/fg,fp/bg,cp/cn,tp/(fg+fp)])*100;values.append(v)
                w.writerow([policy,r['seed'],r['panel'],mode,*v])
            v=np.array(values)
            summary[policy+'-'+mode]=dict(mean=v.mean(0).tolist(),seed_recall=v[:,0].reshape(3,3).mean(1).tolist())
(root/'reserve-summary.json').write_text(json.dumps(summary,indent=1))
print(json.dumps(summary,indent=1))
