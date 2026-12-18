import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
summary=[]
for p in range(3):
    rows=[]
    for seed in (17,29,43):
        if p==0:
            a=json.loads((root/'dose'/f'ESAR-{seed}-0-32.json').read_text())
            b=json.loads((root/'points'/f'ESAR-{seed}-0.json').read_text())
            counts={k:d['diagnostic'] for k,d in {**b,**a}.items()}
        else:
            counts=json.loads((root/'esar-rotate'/f'{p}-{seed}.json').read_text())
        rates={k:100*np.sum(counts[k],0)[4]/np.sum(counts[k],0)[5] for k in ('target','rank','bce')}
        rows.append(rates['rank']-rates['target'])
    summary.append(dict(panel=p,mean=np.mean(rows),seeds=rows))
(root/'rotation.json').write_text(json.dumps(summary,indent=1))
print(summary)
