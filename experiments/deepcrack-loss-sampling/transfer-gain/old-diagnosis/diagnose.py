"""Read archived counterfactuals and measured AdamW parameter updates; no model training or GPU."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
OLD = BASE/'early-decoder'
CON = BASE/'conditional-decoder'

def read(path):
    return json.loads(path.read_text())

def key(r):
    return (r['seed'],r['epoch'],r['batch'])

def characterize(score, outcome):
    a,b=np.asarray(score),np.asarray(outcome)
    win=b>0
    ranks=rankdata(a)
    auc=(ranks[win].sum()-win.sum()*(win.sum()+1)/2)/(win.sum()*(~win).sum())
    return dict(n=len(a),rho=float(spearmanr(a,b).statistic),auc=float(auc),
                normalized_gain_by_positive_call=float(b[a>0].sum()/b[win].sum()),
                normalized_gain_always=float(b.sum()/b[win].sum()),sign_accuracy=float(np.mean((a>0)==win)),
                positive_calls=int(np.sum(a>0)),true_positive=int(np.sum((a>0)&win)),
                mean_gain_if_positive=float(np.mean(b*(a>0))),mean_gain_all=float(b.mean()),
                mean_gain_oracle=float(np.maximum(b,0.).mean()))

def diagnosis():
    archive=read(OLD/'replay.json')
    dev=read(CON/'development.json')
    held=read(CON/'fresh-batches.json')
    bn={key(r):r['proxy'] for s in (307,919,2027,4051)
        for r in read(CON/f'bn-preview-{s}.json')['records']}
    ref={key(r):r for r in archive}
    assert set(ref)=={key(r) for r in dev}
    assert set(bn)=={key(r) for r in dev+held}
    result={}
    for seed in (307,919,2027,4051):
        rows=[r for r in dev+held if r['seed']==seed]
        y=np.array([r['y'] for r in rows])
        before=seed in (307,919)
        key_prob='cheap_oof' if before else 'cheap_prob'
        scores={'pre_step_learned_gate':np.array([r[key_prob] for r in rows])-.5,
                'pre_step_bn_preview':[bn[key(r)] for r in rows],
                'score_spread_above_median':np.array([r['rich']['relative_score_gain'] for r in rows])}
        # The sample median only defines an explicitly retrospective ranking comparator.
        scores['score_spread_above_median']-=np.median(scores['score_spread_above_median'])
        if before:
            refs=np.array([ref[key(r)]['loss_gain'] for r in rows])
            np.testing.assert_array_equal(refs[:,-1],y)
            scores.update(post_step_reference_mean=refs[:,:2].mean(1),
                          post_step_reference_worst=refs[:,:2].min(1),
                          post_step_frozen_bn=[ref[key(r)]['fixed_bn_gain'] for r in rows])
        result[str(seed)]={name:characterize(v,y) for name,v in scores.items()}

    traj=read(OLD/'trajectory.json')
    replay=read(BASE/'update-audit/head-replay.json')
    loc={}
    for seed in ('307','919'):
        groups=read(OLD/seed/'groups.json')
        with np.load(OLD/seed/'trace-02.npz') as z:
            changed=z['positions'][z['random_tiles']!=z['selected_tiles']]//16
            first=int(changed.min())
            assert not z['stats'][:first,:,-1].any()
            q=z['stats'][first,:,-1].astype(float)
        archive_r=traj[seed]
        with np.load(BASE/'update-audit'/f'head-steps-{seed}.npz') as cached:
            observed={}
            for arm in ('random','guided'):
                grad=cached[f'{arm}_gradient'].astype(float)
                descent=-cached[f'{arm}_update'].astype(float)
                stats={}
                for name,sel in [('epochs_2_5',cached['step']<=675),('epochs_2_60_without_zero_lr',cached['step']<8100)]:
                    u,v=grad[sel],descent[sel]
                    cos=(u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
                    stats[name]=dict(n=len(cos),median_cos=float(np.median(cos)),opposite_fraction=float(np.mean(cos<0)),coordinate_sign_opposed=float(np.mean(u*v<0)))
                observed[arm]=stats
        counts={name:b-a for name,(a,b) in groups.items()}
        entry={k:dict(squared_update_diff=float(d),share=float(d/q.sum()),
                      rms_per_coordinate=float(np.sqrt(d/counts[k]))) for k,d in zip(groups,q)}
        enc=entry['enc.4'];dec=entry['dec.0']
        loc[seed]=dict(first_changed_epoch=2,first_changed_batch_zero_indexed=first,
                       head_gradient_minus_update_in_separate_older_experiment=observed,first_changed_detail=entry,first_final_decoder_head_share=float(q[-2:].sum()/q.sum()),
                       first_bottleneck_plus_first_decoder_share=enc['share']+dec['share'],
                       parameter_distance_at_epoch={str(e):archive_r['epochs'][e-2]['gap'] for e in (2,5,15,30,60)},
                       median_update_cos_after=archive_r['windows']['same_after']['cos'],
                       batches_after=archive_r['windows']['same_after']['n'],
                       old_head_replay_max_final_relative_error=max(replay[seed]['validation'][p]['60']['relative_to_displacement'] for p in ['random','guided']))
    return dict(versions='Archived prestate counterfactuals, early decoder vs high-loss random. Head-only replay context is a separate older run.',
                scoring='mean_gain_if_positive assigns zero to calls skipped. normalized_gain is fraction of sum of positive true gains; NOT a 60-epoch performance estimate.',
                signals=result,parameter_trajectory=loc)

if __name__=='__main__':
    (OUT/'diagnosis.json').write_text(json.dumps(diagnosis(),indent=2,allow_nan=False))
