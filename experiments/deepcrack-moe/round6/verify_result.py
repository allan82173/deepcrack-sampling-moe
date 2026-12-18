"""Recompute all primary point estimates and the 6C vs E1 paired intervals from packaged counts."""
from common import R, recall
import json, numpy as np
data=json.loads((R/'results.json').read_text())
with np.load(R/'counts.npz') as h:
    for k,row in data['rows'].items():
        for part in ['val','test']:
            rates=recall(h[part+'_'+k].astype(float).sum(0))
            np.testing.assert_allclose(rates,row['val' if part=='val' else 'recall'],rtol=0,atol=1e-7)
    a,b=h['test_C'],h['test_e1']
    assert np.array_equal(a.sum(-1), b.sum(-1))
    n=len(a)
    draw=np.random.default_rng(20261201).multinomial(n,np.full(n,1/n),4000).astype(float)
    def samples(t):
        return np.concatenate([recall((w@t.reshape(n,-1)).reshape(-1,4,2048)) for w in np.array_split(draw,20)])
    ci=np.quantile(samples(a)-samples(b),[.025,.975],axis=0).T
    np.testing.assert_allclose(ci,data['contrasts']['C-e1']['photo95'],rtol=0,atol=1e-7)
    print('All validation and test recalls match. Paired 6C vs E1 95% intervals:',ci)
