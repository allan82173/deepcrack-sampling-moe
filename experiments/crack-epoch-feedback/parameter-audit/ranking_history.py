"""Check whether ranking remains informative beyond the first policy epoch,
using losses on the other, uniform arm as the reference at that time."""
import json
import os
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent/'runs'


def main():
    pairs=json.loads((RUNS/'confirmation-test.json').read_text())['arms']
    meta=np.load(Path(os.environ.get('CRACK_ASSETS','/tmp/crack-sampling-assets'))/'train-meta.npz')
    parents=np.unique(np.flatnonzero(meta['counts']>0)//16)
    parents=np.setdiff1d(parents,np.load(RUNS/'confirmation-paired-counts.npz')['parents'])
    rows=[]
    for pair in pairs:
        random,active=[RUNS/p['label'] for p in pair]
        r=json.loads((random/'result.json').read_text()); seed,warm=r['seed'],r['warm']
        length=len(np.load(random/f'epoch-{warm+1}.npz')['batches'])
        for epoch in range(warm+1,r['final_epoch']+1):
            paths=[f/f'epoch-{epoch}.npz' for f in (random,active)]
            if not all(p.is_file() for p in paths):
                continue
            with np.load(paths[0]) as uni,np.load(paths[1]) as actual:
                base=uni['batches'][:,:4].ravel(); loss=uni['positive_losses']
                if len(uni['batches'])!=length or len(actual['batches'])!=length:
                    continue
            saved=json.loads((active/f'select-{epoch}.json').read_text())
            rng=np.random.default_rng([seed,epoch,165])
            donors=rng.permutation(parents)[:len(parents)//2]
            rec=rng.permutation(np.flatnonzero(~np.isin(base//16,donors)))
            n=len(saved['added']);pool=rec[n:]
            assert set(saved['dropped'])==set(base[rec[:n]])
            hard=np.zeros(len(pool),bool); hard[np.argsort(-loss[pool],kind='stable')[:len(pool)//4]]=True
            pick=np.isin(base[pool],saved['added']);assert pick.sum()==n
            small=np.argsort(meta['counts'][base[pool]],kind='stable')[:n]
            rows.append([seed,epoch-warm,float(hard[pick].mean()),float(hard.mean()),float(hard[small].mean())])
    (ROOT/'data/ranking-history.json').write_text(json.dumps(rows))
    a=np.array(rows)
    print('complete epoch pairs',len(a))
    for j in sorted(set(a[:,1])):
        x=a[a[:,1]==j];print(int(j),len(x),np.round(x[:,2:].mean(0),3))


if __name__=='__main__':
    main()
