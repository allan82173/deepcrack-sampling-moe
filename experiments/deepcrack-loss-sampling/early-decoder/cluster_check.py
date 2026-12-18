"""Paired filename-family bootstrap with fixed validation-selected operating points."""
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (307, 919)


def family(name):
    return re.sub(r'-[0-9]+$', '', Path(name).stem)


def analyze(counts, indices, families):
    labels, group = np.unique(families[indices], return_inverse=True)
    # Working arrays contain the number of detected thin pixels and thin ground-truth pixels.
    thin = counts[:, :, indices, :][:, :, :, [2, 5]]
    grouped = np.stack([thin[:, :, group == i, :].sum(axis=2) for i in range(len(labels))], axis=2)
    np.testing.assert_array_equal(grouped[:, 0, :, 1], grouped[:, 1, :, 1])
    def change(total):
        recall = total[..., 0] / total[..., 1]
        return (recall[..., 1] - recall[..., 0]) * 100
    point = change(grouped.sum(axis=2))
    multiplicity = np.random.default_rng(2129).multinomial(len(labels), np.full(len(labels), 1 / len(labels)), size=12000)
    samples = np.einsum('bg,spgc->bspc', multiplicity, grouped)
    valid = (samples[:, :, :, 1] > 0).all(axis=(1, 2))
    if not valid.any():
        raise ValueError('No resample contains thin labels')
    deltas = change(samples[valid])
    ci = np.quantile(deltas.mean(axis=1), [.025, .975])
    # Largest leave-one-family-out change identifies possible concentration in an individual family.
    loo = []
    for ix in range(len(labels)):
        total = grouped.sum(axis=2) - grouped[:, :, ix]
        delta = change(total).mean()
        loo.append(dict(family=str(labels[ix]), files=int((group == ix).sum()), remaining_mean_delta_pp=float(delta)))
    most_influential = max(loo, key=lambda x: abs(x['remaining_mean_delta_pp']-point.mean()))
    return dict(n_files=len(indices), n_families=len(labels), valid_draws=int(valid.sum()), point_mean_pp=float(np.mean(point)),
                point_seed_pp=dict(zip(map(str, SEEDS), point.tolist())), ci_mean_pp=ci.tolist(),
                ci_seed_pp=dict(zip(map(str, SEEDS), np.quantile(deltas, [.025, .975], axis=0).T.tolist())),
                most_influential_loo=most_influential,
                loo_range_pp=[min(x['remaining_mean_delta_pp'] for x in loo), max(x['remaining_mean_delta_pp'] for x in loo)])


def subsets(manifest):
    files=manifest['files']['test']
    families=np.array([family(x) for x in files])
    train={family(x) for x in manifest['files']['train']}
    mask=np.array([k not in train for k in families])
    assert {f for f,k in zip(files,mask) if not k}==set(manifest['test_prefix_overlap'])
    return families, {'all':np.arange(len(files)), 'exclude_train_overlap':np.flatnonzero(mask)}


if __name__ == '__main__':
    m=json.loads((ROOT.parent/'manifest.json').read_text())
    fam, subsets_by_name=subsets(m)
    result={}
    with np.load(ROOT/'photo-counts.npz') as source:
        for endpoint in ('epoch60','budget','budget_next'):
            counts=source[endpoint]
            assert counts.shape==(2,2,len(fam),6)
            result[endpoint]={name:analyze(counts,idx,fam) for name,idx in subsets_by_name.items()}
    (ROOT/'family-sensitivity.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print({name:x['all']['ci_mean_pp'] for name,x in result.items()})
