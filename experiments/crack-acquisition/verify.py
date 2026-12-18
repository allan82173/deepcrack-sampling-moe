import json
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
for domain in ('Edmonton','GAPs'):
    mf=json.loads((root/f'{domain}-manifest.json').read_text())
    pool_ids=[k for p in mf['panels'] for k in p['ids']]
    assert len(set(pool_ids))==80 and not set(pool_ids)&{k for k,_ in mf['query']}
    assert len(set(g for _,g in mf['query']))==12
    for p in mf['panels']:
        random=[tuple(ids) for m,ids in p['policies'].items() if m.startswith('random')]
        assert len(set(random))==16
        for ids in p['policies'].values():assert len(set(ids))==5 and set(ids)<=set(p['ids'])
    for folder,n in [('results-29',160),('results-43',160),('full-29',144)]:
        files=list((root/folder).glob(domain+'-*.json'));assert len(files)==n,(folder,domain,len(files))
        base=None
        for f in files:
            row=json.loads(f.read_text());v=np.array(row.get('diagnostic_at_1pct',row['diagnostic']))
            assert v.shape==(48,6) and (v[:,::2]<=v[:,1::2]).all()
            assert abs(100*v[:,4].sum()/v[:,5].sum()-1)<.000101
            if base is None:base=v[:,1::2]
            else:assert np.array_equal(v[:,1::2],base)
print('Verified both domains, panel identities, 640 tiled + 288 full-frame outcomes, and matched background FPR.')
