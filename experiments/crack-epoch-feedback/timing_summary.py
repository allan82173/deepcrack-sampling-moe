import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
ART=ROOT/'runs'
def summarise():
    main=json.loads((ART/'confirmation-test.json').read_text())
    rows=[]
    for pair in main['arms']:
        line=[]
        for item in pair:
            folder=ART/item['label']
            r=json.loads((folder/'result.json').read_text())
            warm=json.loads((ART/f"warm-{r['seed']}.json").read_text())[r['warm']-1]
            curve=[(0,warm['val']['thin_recall'])]
            for e in map(json.loads,(folder/'trace.jsonl').read_text().splitlines()):
                if 'val'in e:curve.append((e.get('checked_at',e['elapsed']),e['val']['thin_recall']))
            curve.append((r['branch_seconds'],r['validation']['thin_recall']))
            hits=[min(t,r['budget']) for t,v in curve if v>=.80]
            line.append(dict(seed=r['seed'],label=item['label'],hit=bool(hits),seconds=min(hits) if hits else r['budget']))
        rows.append(line)
    wait=np.array([[a['seconds'] for a in row] for row in rows])
    hit=np.array([[a['hit'] for a in row] for row in rows])
    rng=np.random.default_rng(29)
    delta=wait[:,1]-wait[:,0]
    ci=np.quantile([np.mean(rng.choice(delta,size=len(delta),replace=True)) for _ in range(5000)],[.025,.975])
    out=dict(target=.8,pairs=rows,mean=wait.mean(0).tolist(),success=hit.sum(0).tolist(),paired_difference_bounds=ci.tolist())
    (ART/'time-to-target.json').write_text(json.dumps(out))
    return out
if __name__=='__main__': print(summarise())
