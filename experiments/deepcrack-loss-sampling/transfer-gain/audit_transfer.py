"""Measure held-out transfer for all frozen proposal pairs without reading the final test set."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
SEEDS = (6101, 8863, 12011)
ACTIVE = (2, 4, 12, 24, 40, 54)
SEASONS = {'early': (2, 4), 'middle': (12, 24), 'late': (40, 54)}


def numbers(rows, key):
    return np.asarray([[offer[key] for offer in row['offers']] for row in rows], dtype=float)


def correlation(x, y):
    x, y = np.ravel(x), np.ravel(y)
    if len(x) < 3 or not x.std() or not y.std():
        return None
    return float(spearmanr(x, y).statistic)


def regression(x, y):
    x, y = np.ravel(x), np.ravel(y)
    return dict(n=len(x), rho=correlation(x, y), mean_predicted=float(x.mean()),
                mean_actual=float(y.mean()), signed_mean_error=float((x-y).mean()),
                mean_absolute_error=float(np.abs(x-y).mean()),
                zero_predictor_mae=float(np.abs(y).mean()),
                calibration_slope=float(np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2)) if x.std() else None)


def decision(rows, label):
    # Use the actual policy tie-breaking; exact ties may occur near convergence.
    score, y = numbers(rows, 'score'), numbers(rows, label)
    picked = np.array([r['picked'] for r in rows])
    chosen = y[np.arange(len(rows)), picked]
    other = y[np.arange(len(rows)), 1-picked]
    expected_random = y.mean(axis=1)
    lift = chosen - expected_random
    oracle_lift = np.abs(chosen-other).mean()/2
    return dict(pairs=len(rows), wins=int((chosen>other).sum()), ties=int((chosen==other).sum()),
                losses=int((chosen<other).sum()), score_ties=int((score[:,0]==score[:,1]).sum()),
                both_harmful=int((y.max(axis=1)<0).sum()), both_help=int((y.min(axis=1)>0).sum()),
                chosen_help=int((chosen>0).sum()), default_mean_gain=0., chosen_mean_gain=float(chosen.mean()),
                expected_random_mean_gain=float(expected_random.mean()), mean_lift_vs_lottery=float(lift.mean()),
                median_lift_vs_lottery=float(np.median(lift)), oracle_mean_lift=float(oracle_lift),
                share_of_oracle_lift=float(lift.mean()/oracle_lift) if oracle_lift else None,
                gap_correlation=correlation(score[:,0]-score[:,1], y[:,0]-y[:,1]),
                absolute_gain=regression(score, y))


def uncertainty(rows, label):
    """Resample 15-batch windows within each fixed seed×epoch; keep offers together."""
    grouped = {}
    for row in rows:
        key = row['seed'], row['epoch']
        z = [t[label] for t in row['offers']]
        y = z[row['picked']] - z[1-row['picked']]
        grouped.setdefault(key, {}).setdefault(row['batches'][0]//15, []).append((y>0, y/2))
    rng = np.random.default_rng(184056)
    boot = np.zeros((4000,3))
    for group in grouped.values():
        acc = np.asarray([[len(v),sum(a for a,b in v),sum(b for a,b in v)] for v in group.values()], dtype=float)
        n = len(acc)
        freq = rng.multinomial(n, np.full(n, 1/n), size=len(boot))
        boot += freq @ acc
    return dict(winning_fraction_ci=np.quantile(boot[:,1]/boot[:,0],[.025,.975]).tolist(),
                mean_lift_ci=np.quantile(boot[:,2]/boot[:,0],[.025,.975]).tolist(),
                scope='Descriptive paired windows; conditional on these seeds, realized trajectories and validation photographs.')


def check_path(rows):
    pred, frozen, live = [numbers(rows, k) for k in ('score','frozen_gain','chronological_gain')]
    fixed = numbers(rows, 'frozen_fixed_bn_gain')
    estimate_norm = numbers(rows, 'step_difference_norm')
    actual_norm = numbers(rows, 'actual_step_difference_norm')
    eps = np.finfo(float).eps
    probes = [p for r in rows for p in r['offers'] if p.get('probe_fixed_bn_gain') is not None]
    valid_finite = lambda x: np.isfinite(x).all()
    assert all(valid_finite(x) for x in (pred, frozen, live, fixed, estimate_norm, actual_norm))
    # The nearer slot is evaluated from exactly the scoring state. In the farther slot the
    # previous real optimizer step has already been applied and may change transfer utility.
    assert np.max(np.abs(live[:,0]-frozen[:,0])) < 2e-5
    out = dict(predicted_to_fixed_bn_validation=regression(pred,fixed),
               actual_fixed_bn_to_validation=regression(fixed,frozen),
               projected_step_norm_relative_error_quantiles=np.quantile(np.abs(estimate_norm-actual_norm)/np.maximum(actual_norm,eps),
                                                                          [.5,.95,1]).tolist(),
               later_slot_frozen_to_live=regression(frozen[:,1],live[:,1]),
               second_offer_sign_flips=int(np.sum((frozen[:,1]>0)!=(live[:,1]>0))),
               pair_ranking_flips_after_intervening_updates=int(np.sum(np.sign(frozen[:,0]-frozen[:,1])!=np.sign(live[:,0]-live[:,1]))),
               distance_between_offers_batches=np.quantile([r['batches'][1]-r['batches'][0] for r in rows],[.5,1]).tolist())
    for kind in ('frozen','chronological'):
        bce = numbers(rows,kind+'_gain')
        recall = 100*numbers(rows,kind+'_recall_gain')
        ix=np.array([r['picked'] for r in rows])
        gap=recall[np.arange(len(rows)),ix]-recall[np.arange(len(rows)),1-ix]
        bce_order=np.argmax(bce,axis=1)
        oracle_bce=recall[np.arange(len(rows)),bce_order]-recall.mean(axis=1)
        out[kind+'_matched_fpr_recall']=dict(
            actual_bce_vs_recall_offer_rho=correlation(bce,recall),
            predicted_bce_vs_recall_offer_rho=correlation(pred,recall),
            actual_pair_bce_margin_vs_recall_margin_rho=correlation(bce[:,0]-bce[:,1],recall[:,0]-recall[:,1]),
            predicted_pair_margin_vs_recall_margin_rho=correlation(pred[:,0]-pred[:,1],recall[:,0]-recall[:,1]),
            predicted_pick_wins=int(np.sum(gap>0)),ties=int(np.sum(gap==0)),
            predicted_pick_lift_vs_lottery_pp=float(np.mean(gap)/2),
            true_bce_oracle_pick_lift_vs_lottery_pp=float(oracle_bce.mean()),
            recall_oracle_lift_vs_lottery_pp=float(np.mean(abs(recall[:,0]-recall[:,1]))/2))
    op_rows=[r for r in rows if all(x.get('operating_score') is not None for x in r['offers'])]
    if op_rows:
        op=numbers(op_rows,'operating_score')
        main=numbers(op_rows,'score')
        recall=100*numbers(op_rows,'chronological_recall_gain')
        audit={}
        for name,scores in [('operating',op),('bce',main)]:
            ix=np.argmax(scores,axis=1)
            gap=recall[np.arange(len(ix)),ix]-recall[np.arange(len(ix)),1-ix]
            audit[name]=dict(offer_rho=correlation(scores,recall),
                margin_rho=correlation(scores[:,0]-scores[:,1],recall[:,0]-recall[:,1]),
                wins=int(np.sum(gap>0)),ties=int(np.sum(gap==0)),lift_pp=float(np.mean(gap)/2))
        out['operating_surrogate_on_bce_preselected_tiles']=dict(n=len(op_rows),scores=audit,
            disagreement=int(np.sum(np.argmax(op,axis=1)!=np.argmax(main,axis=1))))
    if probes:
        s, p, b, v = (np.asarray([r[k] for r in probes]) for k in ('score','probe_fixed_bn_gain','probe_live_gain','frozen_gain'))
        out['same_training_panel_subset'] = dict(n=len(probes), predictor_to_true_fixed_bn=regression(s,p),
            fixed_bn_to_live_bn=regression(p,b),train_live_to_validation=regression(b,v))
    return out


def contributions(rows):
    y=numbers(rows,'frozen_gain')
    def measure(x):
        picked=np.argmax(x,axis=1)
        chosen=y[np.arange(len(y)),picked]
        return dict(per_offer_rho=correlation(x,y), pair_margin_rho=correlation(x[:,0]-x[:,1],y[:,0]-y[:,1]),
                    wins=int(np.sum(chosen>y[np.arange(len(y)),1-picked])), mean_lift=float(np.mean(chosen-y.mean(axis=1))))
    out={'all':measure(numbers(rows,'score')), 'step_norm_only':measure(numbers(rows,'step_difference_norm'))}
    for group in ('enc','up','dec','out'):
        piece=np.asarray([[x['by_group'][group] for x in row['offers']] for row in rows])
        out[group]=measure(piece)
    no_encoder=np.asarray([[sum(value for key,value in x['by_group'].items() if key!='enc') for x in row['offers']] for row in rows])
    out['all_except_encoder']=measure(no_encoder)
    # Alternative tiles were chosen by the full score already, so these are descriptive contributions.
    return out


def load_rows(seeds, partial):
    rows=[];covered={}; hashes={}
    for seed in seeds:
        for epoch in ACTIVE:
            file=ROOT/str(seed)/f'epoch-{epoch:02}.json'
            if not file.exists() and partial: continue
            d=json.loads(file.read_bytes())
            hashes[str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
            pairs=d['pairs']
            covered[f'{seed}:{epoch}']=len(pairs)
            seen=set()
            for pair in pairs:
                batches=pair['batches']
                a=pair['arms']['ranked'];comparator=pair['arms']['random']
                assert len(batches)==2 and batches[0]<batches[1] and batches[0]//15==batches[1]//15
                assert not set(batches)&seen;seen.update(batches)
                assert len(a['offers'])==len(pair['audit'])==len(comparator['offers'])==2
                assert comparator['picked']==pair['random_draw']
                assert a['offers'][a['picked']]['score'] >= a['offers'][1-a['picked']]['score']
                native_parents=set(pair['panel_ids'])
                assert native_parents and len(native_parents)==len(pair['panel_ids'])
                offers=[]
                for opt,audit in zip(a['offers'],pair['audit']):
                    base_ids=np.array(opt['base_ids']);other_ids=np.array(opt['selected_ids'])
                    assert len(base_ids)==len(other_ids)==16 and (base_ids!=other_ids).sum()==1
                    assert not native_parents & (set(base_ids//8)|set(other_ids//8))
                    assert np.isclose(sum(opt['by_group'].values()),opt['score'],atol=2e-7,rtol=2e-4)
                    offers.append({**opt,**audit})
                rows.append(dict(seed=seed,epoch=epoch,batches=batches,picked=int(a['picked']),offers=offers))
    return rows,covered,hashes


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');ap.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    args=ap.parse_args()
    rows,coverage,hashes=load_rows(args.seeds,args.partial)
    if not rows:
        print('Awaiting first completed active epoch.');return
    groups={'all':rows}
    for seed in args.seeds:groups[str(seed)]=[r for r in rows if r['seed']==seed]
    for season,epochs in SEASONS.items():groups[season]=[r for r in rows if r['epoch'] in epochs]
    for epoch in ACTIVE:groups[f'epoch_{epoch}']=[r for r in rows if r['epoch']==epoch]
    result={'coverage':coverage,'source_sha256':hashes,'groups':{}}
    for key,group in groups.items():
        if not group:continue
        result['groups'][key]=dict(frozen=decision(group,'frozen_gain'),chronological=decision(group,'chronological_gain'),path=check_path(group))
    result['groups']['all']['frozen'].update(uncertainty(rows,'frozen_gain'))
    result['groups']['all']['chronological'].update(uncertainty(rows,'chronological_gain'))
    result['block_projections']=contributions(rows)
    dest=ROOT/('transfer-audit-partial.json' if args.partial else 'transfer-audit.json')
    dest.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(dest.name,len(rows),'pairs')
if __name__=='__main__':main()
