"""Freeze the single-input decision and thresholds before opening stored test results."""
import hashlib,json
import numpy as np
from common import R,v,score,E1,top
from model import CrackMoE
from followup_train import profile
paths={k:R/('1201-six-'+k) for k in 'ABC'}
base=np.load(E1/'hist.npz')['val']
options={}
for k,path in paths.items():
    done=json.loads((path/'done.json').read_text())
    assert (done['epochs'],done['seed'],done['params'])==(60,1201,1987540)
    logs=[json.loads(f.read_text()) for f in sorted(path.glob('log-*.json'))]
    assert len(logs)==60 and all(x['unique']==2160 and x['max_repeat']==1 for x in logs)
    for l in logs:
        control=json.loads((E1/("log-%02d.json"%l['epoch'])).read_text())
        assert all(l[f]==control[f] for f in ('thin_frac_drawn','crack_area_drawn'))
    if k!='A':
        assert len({x['pair_count'] for x in logs})==1
    with np.load(path/'hist.npz') as h:
        val=h['val']
        assert np.array_equal(val.sum(-1), base.sum(-1))
        row=score(val,base)
        bg=val[:,0].sum(0)
        row['threshold']=int((top(bg)>.006*bg.sum()).sum())
    row['train_minutes']=sum(e['seconds'] for e in logs)/60
    row['hash']=hashlib.sha256((path/'final.pt').read_bytes()).hexdigest()
    options[k]=row
eligible=[k for k,r in options.items() if r['eligible']]
# All three share precisely the same inference architecture. Break cost ties by score.
best=max(eligible or list(options),key=lambda k:options[k]['score'])
decision=dict(primary=best, passes_guardrails=bool(eligible),options=options,params_macs=profile(CrackMoE))
print(json.dumps(decision,indent=2))
v.dump(R/'decision.json',decision)
