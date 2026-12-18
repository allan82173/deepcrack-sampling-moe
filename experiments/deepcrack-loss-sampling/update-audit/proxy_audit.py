"""Recover the 2 reference-gradient projections from logged swap gains, then hold them fixed."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def grads(seed, epoch):
    path = ROOT / 'runs' / f'{seed}-guided' / f'epoch-{epoch:02d}.npz'
    if not path.exists() and epoch == 1:
        path = ROOT / 'runs' / f'{seed}-random' / 'epoch-01.npz'
    with np.load(path) as t:
        ids, g = t['ids'], t['head_grad']
    total = np.zeros((2160, 17))
    np.add.at(total, ids, g)
    n = np.bincount(ids, minlength=len(total))
    return total / np.maximum(1,n)[:, None], n


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def audit_seed(seed, replays):
    epochs = []
    projections = []
    panels = []
    for epoch in range(2,61):
        prev, n = grads(seed, epoch - 1)
        current, nc = grads(seed, epoch)
        with np.load(ROOT / 'runs' / f'{seed}-guided' / f'select-{epoch:02d}.npz') as guided:
            added, dropped, recorded = guided['added'], guided['dropped'], guided['gain']
            candidates = guided['candidates']
        with np.load(ROOT / 'runs' / f'{seed}-hard' / f'select-{epoch:02d}.npz') as hard:
            other = hard['added']
        rows = prev[added] - prev[dropped]
        # Overdetermined 17-coordinate inverse with even/odd out-of-sample check.
        refs, _, rank, singular = np.linalg.lstsq(rows, recorded, rcond=None)
        held, _, half_rank, _ = np.linalg.lstsq(rows[::2], recorded[::2], rcond=None)
        err = np.linalg.norm(rows[1::2] @ held - recorded[1::2]) / np.linalg.norm(recorded[1::2])
        assert rank == 17 and half_rank == 17 and err < 1.e-3
        same = candidates[nc[candidates] > 0]
        before = prev[same] @ refs
        after = current[same] @ refs
        guided_loss_gain = recorded.min(1)
        hard_gain = ((prev[other] - prev[dropped]) @ refs).min(1)
        row = dict(epoch=epoch, n=len(rows), rank=int(rank), validation_error=float(err),
                   cond=float(singular[0]/singular[-1]), reassigned=int((other!=added).sum()),
                   hard_positive=int((hard_gain>0).sum()),
                   rho_t_to_t1=[rho(before[:,j],after[:,j]) for j in range(2)])
        if epoch < 60:
            future, nf = grads(seed, epoch+1)
            both=(nf[added]>0) & (nf[dropped]>0)
            lag=((future[added[both]]-future[dropped[both]]) @ refs).min(1)
            row.update(lag_n=int(both.sum()),lag_positive=int((lag>0).sum()),
                       lag_rho=rho(guided_loss_gain[both],lag))
        epochs.append(row)
        if epoch == 2:
            for r in replays:
                a, h, b = r['tiles']
                estimates = [(prev[t] - prev[a]) @ refs for t in (h,b)]
                pred = float(np.min(estimates[1]))
                assert np.allclose(estimates[1], r['gain'], rtol=3.e-5, atol=1.e-5)
                probes = np.array(r['probes'])
                for baseline,x in [('original',0),('hard',1)]:
                    total=probes[2,2]-probes[x,x]
                    w=(probes[2,x]-probes[x,x]+probes[2,2]-probes[x,2])/2
                    predicted = pred if x==0 else pred-np.min(estimates[0])
                    panels.append(dict(baseline=baseline, forecast=float(predicted),
                                       actual_pp=(100*total).tolist(),weights_pp=(100*w).tolist(),
                                       buffers_pp=(100*(total-w)).tolist()))
            projections.append(refs.tolist())
    return dict(epochs=epochs, replay=panels, warm_reference=projections)


def summary(rows):
    result={}
    for name in ('original','hard'):
        data=[r for r in rows if r['baseline']==name]
        proxy=np.array([r['forecast'] for r in data])
        actual=np.array([r['actual_pp'] for r in data]); weights=np.array([r['weights_pp'] for r in data])
        result[name]=dict(n=len(proxy),rho=[rho(proxy,x) for x in actual.T],
                          weights_rho=[rho(proxy,x) for x in weights.T],
                          full_positive=(actual>0).sum(0).tolist(),full_mean=actual.mean(0).tolist(),
                          full_median=np.median(actual,axis=0).tolist(),weights_mean=weights.mean(0).tolist(),
                          proxy_positive=int((proxy>0).sum()))
    return result


if __name__=='__main__':
    replays=json.loads((ROOT/'one-step.json').read_text())
    data={s:audit_seed(s,r) for s,r in replays.items()}
    for seed,rows in data.items():
        e=rows['epochs']; lag=e[:-1]
        rows['summary']=dict(scored=sum(r['n'] for r in e), hardpositive=sum(r['hard_positive'] for r in e),
                             lag_n=sum(r['lag_n'] for r in lag),lag_positive=sum(r['lag_positive'] for r in lag),
                             median_lag_rho=np.median([r['lag_rho'] for r in lag]),median_current_rho=np.median([r['rho_t_to_t1'] for r in e],axis=0).tolist(),
                             peak_error=max(r['validation_error'] for r in e), replay=summary(rows['replay']))
        print(seed,rows['summary'])
    (OUT/'proxy-audit.json').write_text(json.dumps(data,indent=1,allow_nan=False))
