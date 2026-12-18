"""Recover the same validation observation points from both actual training logs."""
import json
from pathlib import Path

import numpy as np
from summarize import interval

ROOT=Path(__file__).resolve().parent
ART=ROOT.parent/'runs'


def read(path):
    return json.loads(path.read_text())


def run():
    pairs=read(ART/'confirmation-test.json')['arms']
    by_step={}
    for pair in pairs:
        curves=[]
        for item in pair:
            folder=ART/item['label']
            r=read(folder/'result.json')
            warm=read(ART/f"warm-{r['seed']}.json")[r['warm']-1]['val']['thin_recall']
            curve={0:warm}
            for line in (folder/'trace.jsonl').read_text().splitlines():
                d=json.loads(line)
                if 'val' in d:
                    curve[d['steps']]=d['val']['thin_recall']
            curves.append(curve)
        for step in sorted(curves[0].keys() & curves[1].keys()):
            by_step.setdefault(step,[]).append([c[step] for c in curves])
    out=[]
    for step,rows in sorted(by_step.items()):
        if len(rows)!=len(pairs):
            continue
        a=np.array(rows)
        out.append(dict(step=step,random=a[:,0].mean(),selected=a[:,1].mean(),difference=interval(a[:,1]-a[:,0])))
    (ROOT/'data/validation-path.json').write_text(json.dumps(out))
    for row in out:
        print(row['step'],np.round([row['random'],row['selected'],*row['difference']],3))


if __name__=='__main__':
    run()
