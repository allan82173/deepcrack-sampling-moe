"""Evaluate the single pre-specified endpoint and compare stored photo histograms."""
import json
import numpy as np
import torch
from train_expert_b import folder
from train_moe_v2 import N, BS, ROOT, rng, load, dump, HighResMoEUNet, histograms_and_router
from followup_metrics import REFERENCE, METRICS, recall, top, val_f1_thr

e1 = ROOT / 'followup/1201-e1-w6-uniform'
paths = {k: REFERENCE[k] for k in ('unet','unet4','m4u','m6s')}
paths.update(e4=ROOT / 'followup/1201-e4-enc128-w6-uniform', e1=e1, e5=folder)


def check_exposure():
    t, = load('train', ('thin',))
    eligible = np.flatnonzero(t.sum((1, 2)) > 0)
    logs, controls, repeats = [], [], np.zeros(N, dtype=int)
    for ep in range(1,61):
        log = json.loads((folder / f'log-{ep:02d}.json').read_text())
        base = json.loads((e1 / f'log-{ep:02d}.json').read_text())
        assert log['epoch'] == ep and log['unique'] == N and log['max_repeat'] == 1
        for k in ('thin_frac_drawn','crack_area_drawn'):
            assert log[k] == base[k]
        with np.load(folder / f'policy-{ep:02d}.npz') as h:
            ids, bonus, previous = h['ids'], h['bonus'], h['previous_b_error']
        r = rng(1201,ep,9)
        assert np.array_equal(ids, r.permutation(N))
        if ep == 1:
            assert all(log[k] == v for k,v in base.items() if k != 'seconds')
            assert not bonus.any() and not previous.any()
        else:
            assert np.isclose(previous[eligible].mean(), logs[-1]['b_ring_bce'])
            order = np.lexsort((r.random(len(eligible)), previous[eligible]))
            w = np.ones(N)
            w[eligible[order]] = np.exp2(2 * np.linspace(0,1,len(eligible)))
            assert np.allclose(bonus, np.maximum(w/w.mean()-1,0), atol=1e-7)
            assert log['extra_loss'] > 0
        assert np.count_nonzero(bonus) == log['extra_tiles']
        assert (bonus[ids].reshape(-1,BS) > 0).any(1).sum() == log['extra_backwards']
        repeats += bonus > 0
        logs.append(log)
        controls.append(base)
    return dict(eligible=int(len(eligible)), tiles_per_epoch=N, epochs=len(logs),
                steps=len(logs)*N//BS, extra_tiles_ep2_to_60=sorted(set(x['extra_tiles'] for x in logs[1:])),
                distinct_extra=int(np.count_nonzero(repeats)), extra_backwards=sum(x['extra_backwards'] for x in logs),
                bonus_mean=sum(x['bonus_sum'] for x in logs[1:])/59/N,
                e5_training_minutes=sum(x['seconds'] for x in logs)/60,
                e1_training_minutes=sum(x['seconds'] for x in controls)/60)


def compare(part):
    n = 30 if part == 'val' else 237
    draws = np.random.default_rng(20261201).multinomial(n, np.full(n,1/n),4000).astype(float)
    saved = json.loads((ROOT / f'followup/{part}-metrics.json').read_text())['rows']
    rows, boots, deltas = {}, {}, {}
    totals = None
    for tag, path in paths.items():
        with np.load(path/'hist.npz') as val:
            t = val_f1_thr(val['val'])
        src = 'test.npz' if part == 'test' and tag in ('e1','e4','e5') else 'hist.npz'
        with np.load(path/src) as h:
            for suffix in ('','_expB','_expA') if tag in ('e1','e5') else ('',):
                key = tag + suffix
                counts = h[part+suffix].astype(float)
                if totals is None:
                    totals = counts.sum(-1)
                assert counts.shape == (n,5,2048) and np.array_equal(totals,counts.sum(-1))
                agg = counts.sum(0)
                points = recall(agg)
                if tag != 'e5':
                    expected = saved[tag][suffix[1:]] if suffix else [saved[tag][met] for met in METRICS]
                    np.testing.assert_allclose(points, expected, atol=1e-8, rtol=0)
                rows[key] = dict(zip(METRICS, points.tolist()))
                if not suffix:
                    rows[key]['iou'] = float(100*top(agg[1])[t]/(agg[1].sum()+top(agg[0])[t]))
                out = []
                for w in np.array_split(draws,20):
                    summed = (w @ counts.reshape(n,-1)).reshape(-1,5,2048)
                    assert np.all(summed[:,0,-1] < .006*summed[:,0].sum(1))
                    out.append(recall(summed))
                boots[key] = np.concatenate(out)
                print(part,key,np.round(points,4))
    for a,b in [('e5',k) for k in paths if k!='e5'] + [('e5_expB','e1_expB'),('e5_expA','e1_expA')]:
        lo, hi = np.quantile(boots[a]-boots[b],[.025,.975],axis=0)
        deltas[f'{a}-{b}'] = {m:[rows[a][m]-rows[b][m],l,h] for m,l,h in zip(METRICS,lo,hi)}
    d = deltas['e5-e1']
    return dict(n=n, rows=rows, delta_ci95=deltas,
                meets_point_targets=bool(d['thin'][0]>=.5 and d['thick'][0]>=-.5),
                clears_both_lower_bounds=bool(d['thin'][1]>=.5 and d['thick'][1]>=-.5))


if __name__=='__main__':
    torch.set_num_threads(2)
    state = json.loads((folder/'done.json').read_text())
    assert state['epochs'] == 60 and state['updates'] == 8100
    result = dict(seed=1201,fpr=.006,paired_draws=4000, exposure=check_exposure(),
                  isolation=json.loads((folder/'isolation.json').read_text()))
    result['val'] = compare('val')
    dump(folder/'validation.json',result)
    target = folder/'test.npz'
    if not target.is_file():
        model = HighResMoEUNet(16).to('mps')
        model.load_state_dict(torch.load(folder/'final.pt',map_location='mps',weights_only=True))
        test,a,b,router = histograms_and_router(model,'test')
        np.savez_compressed(target,test=test,test_expA=a,test_expB=b)
        dump(folder/'test-router.json',router)
    result['test'] = compare('test')
    dump(folder/'results.json', result)
    print(result['exposure'])
    print(json.dumps(result['test']['delta_ci95'],indent=1))
