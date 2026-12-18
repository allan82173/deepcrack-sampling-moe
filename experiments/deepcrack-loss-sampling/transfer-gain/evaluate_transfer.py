"""Paired thin-crack recall at a prespecified absolute observed background FPR.

The primary test asks about the entire ranking at an operating point. A separate
deployment comparison fixes each threshold on validation and then evaluates it.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
sys.path[:0] = [str(BASE), str(BASE / 'source-diversity')]
from study import UNet, data
from analyze import audit_predictions, counts, summarize_counts
from evaluate import low_ids

SEEDS = (6101, 8863, 12011)
ARMS = ('random', 'ranked')
TARGET = .006
DRAWS = 4000
METRICS = ('thin_recall_pct', 'iou_pct', 'background_fpr_pct')


def roc_at_absolute_fpr(hist, weights):
    """Re-fit the absolute target under each draw, allowing fractional score-bin ties."""
    # Add an upper sentinel for a classifier firing on no pixels, including the top bin.
    total = hist.sum(2)
    curves = np.pad(np.cumsum(hist[:,:,::-1], axis=2)[:,:,::-1], ((0,0),(0,0),(0,1)))
    total_bg, total_thin = weights @ total[:,0], weights @ total[:,2]
    # Chunk draws to avoid materializing all 4,000 x 2,049 thresholds per policy.
    background_curve = np.ascontiguousarray(curves[:,0], dtype=float)
    recall, achieved, bins, fractions = [], [], [], []
    for start in range(0, len(weights), 256):
        w = weights[start:start+256]
        bg = total_bg[start:start+len(w)]
        thin = total_thin[start:start+len(w)]
        fp = w @ background_curve
        target = TARGET * bg
        lo = np.sum(fp >= target[:,None], axis=1)-1
        assert (lo>=0).all() and (lo<curves.shape[-1]-1).all()
        row = np.arange(len(w))
        upper, lower = fp[row,lo], fp[row,lo+1]
        alpha = (upper-target)/(upper-lower)
        achieved.extend(100*((1-alpha)*upper+alpha*lower)/bg)
        tp0 = (w*curves[:,2,lo].T).sum(axis=1)
        tp1 = (w*curves[:,2,lo+1].T).sum(axis=1)
        recall.extend(100*((1-alpha)*tp0+alpha*tp1)/thin)
        bins.extend(lo)
        fractions.extend(alpha)
    assert np.max(np.abs(np.array(achieved)-100*TARGET)) < 1e-9
    return np.array(recall), (int(bins[0]), float(fractions[0]))


def threshold_validation(hist):
    bg = hist[:,0].sum(0)
    curve = bg[::-1].cumsum()[::-1]/bg.sum()
    j = int(np.argmin(np.abs(curve-TARGET)))
    return j, float(curve[j])


def checkpoint_hist(path, seed, epoch, arm, val, test):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cache = OUT/'evaluation-hist'/f'{seed}-{arm}-{epoch:02}-{digest[:14]}.npz'
    if cache.is_file():
        with np.load(cache) as d:
            assert d['sha256'].item()==digest
            return d['val'], d['test']
    cache.parent.mkdir(exist_ok=True)
    m = UNet().to('mps').eval()
    state = torch.load(path,weights_only=True,map_location='cpu')
    m.load_state_dict(state)
    vh = audit_predictions([m],val)[0][0].astype('int32')
    th = audit_predictions([m],test)[0][0].astype('int32')
    for ds,h in ((val,vh),(test,th)):
        n = ds[1].shape[1]*ds[1].shape[2]
        assert np.array_equal(h[:,2].sum(1),ds[2].sum(axis=(1,2)))
        assert np.array_equal(h[:,0].sum(1),n-ds[1].sum(axis=(1,2)))
    tmp = cache.with_suffix('.part.npz')
    np.savez_compressed(tmp,sha256=digest,val=vh,test=th);tmp.replace(cache)
    return vh, th


def summarize(raw):
    # shape [training seeds, two paired arms, point estimate + paired bootstrap draws, metrics]
    raw = np.asarray(raw)
    delta = raw[:,1]-raw[:,0]
    avg = delta.mean(0)
    return {'seed_arm_estimates_pct':raw[:,:,0].tolist(),'delta_by_seed_pp':delta[:,0].tolist(),
            'mean_delta_pp':avg[0].tolist(),
            'positive_training_seeds':np.sum(delta[:,0]>0,axis=0).astype(int).tolist(),
            'paired_photo_95_ci_pp':np.quantile(avg[1:], [.025,.975], axis=0).T.tolist(),
            'paired_photo_97_5_ci_pp':np.quantile(avg[1:], [.0125,.9875], axis=0).T.tolist(),
            'per_seed_photo_95_ci_pp':np.quantile(delta[:,1:], [.025,.975], axis=1).transpose(1,2,0).tolist()}


def compare(histograms, IDs, arms, draws):
    # Fixed 3 seeds. Same resampled source photo counts across every seed and arm.
    n=len(IDs)
    weights=np.vstack((np.ones(n),np.random.default_rng(2026).multinomial(n,np.full(n,1/n),size=draws)))
    same_fpr=[]
    deploy=[]
    threshold_logs=[]
    for hseed in histograms:
        sr,dp,th=[],[],[]
        for policy in arms:
            vh,ht = hseed[policy]
            ht=ht[IDs]
            rc,(b,alpha)=roc_at_absolute_fpr(ht, weights)
            sr.append(rc[:,None])
            j,observed=threshold_validation(vh)
            native=counts(ht[None], [j])[0]
            dp.append(100*summarize_counts(weights@native))
            th.append(dict(validation_bin=j,validation_fpr_pct=observed*100,
                           test_roc_lower_bin=b,upper_bin_weight=alpha))
        same_fpr.append(sr);deploy.append(dp);threshold_logs.append(th)
    return {'same_test_fpr':summarize(same_fpr), 'validation_calibrated':summarize(deploy),
            'operating_points':threshold_logs}


def family_sensitivity(histograms, ids, arms, families, draws):
    """Correlated crops from one filename family carry the same bootstrap weight."""
    labels, group=np.unique(families[ids],return_inverse=True)
    n=len(labels)
    multiplicity=np.vstack((np.ones(n),np.random.default_rng(2639).multinomial(n,np.full(n,1/n),size=draws)))
    rows=[]
    for hseed in histograms:
        arm_values=[]
        for arm in arms:
            h=hseed[arm][1][ids]
            grouped=np.stack([h[group==k].sum(axis=0) for k in range(n)])
            recall,_=roc_at_absolute_fpr(grouped,multiplicity)
            arm_values.append(recall[:,None])
        rows.append(arm_values)
    out=summarize(rows)
    return dict(images=len(ids),families=n,mean_delta_pp=out['mean_delta_pp'][0],
                paired_filename_family_95_ci_pp=out['paired_photo_95_ci_pp'][0],
                paired_filename_family_97_5_ci_pp=out['paired_photo_97_5_ci_pp'][0])


def snapshot(path, value):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(value, indent=1,allow_nan=False));tmp.replace(path)


def evaluate(sets, seeds=SEEDS, arms=ARMS, draws=DRAWS, suffix=''):
    val,test=data('val'),data('test')
    low=low_ids(test)
    assert len(low)==59 and len(test[0])==237
    manifest=json.loads((BASE/'manifest.json').read_text())
    test_names=manifest['files']['test']
    families=np.array([re.sub(r'-[0-9]+$','',Path(name).stem) for name in test_names])
    overlap=set(manifest['test_prefix_overlap'])
    clean=np.array([i for i,name in enumerate(test_names) if name not in overlap])
    assert len(set(families))==60 and len(clean)==218
    report={'seeds':list(seeds),'arms':list(arms),'fpr_target_pct':100*TARGET,
            'test_images':len(test[0]),'validation_images':len(val[0]),'low_contrast_images':len(low),
            'same_test_fpr_metrics':['thin_recall_pct'], 'validation_calibrated_metrics':METRICS,
            'ci':'paired resampling of held-out photographs, 4000 draws, conditional on three fixed seeds; fixed-validation cutoffs for deployment; refit both thresholds in each ROC draw.',
            'evaluations':{}}
    for label, seed_paths in sets.items():
        h=[]
        for seed in seeds:
            item={}
            for arm in arms:
                epoch,path=seed_paths[seed][arm]
                item[arm]=checkpoint_hist(path,seed,epoch,arm,val,test)
            h.append(item)
        result={}
        for name,ids in [('all',np.arange(len(test[0]))),('low_contrast',low)]:
            result[name]=compare(h,ids,arms,draws)
        if label=='60':
            result['filename_family_sensitivity']={name:family_sensitivity(h,idx,arms,families,draws)
                for name,idx in [('all',np.arange(len(test[0]))),('no_train_prefix_overlap',clean)]}
            assert abs(result['all']['same_test_fpr']['mean_delta_pp'][0]-result['filename_family_sensitivity']['all']['mean_delta_pp'])<1e-9
        result['epochs_by_seed_arm']={seed:{arm:seed_paths[seed][arm][0] for arm in arms} for seed in seeds}
        report['evaluations'][label]=result
        snapshot(OUT/f'endpoint{suffix}.json', report)
        print('evaluated',label,result['all']['same_test_fpr']['mean_delta_pp'],flush=True)
    return report

def cost_match(seeds, arms, pattern, cost_row=None):
    """Budget each ranking run against its seed's measured random-60 training cost.
    The full cached reference is shared and retained as an explicit fixed setup cost.
    Never choose an epoch by validation or test performance.
    """
    pairs, report = {}, {}
    baseline, candidate = arms
    for seed in seeds:
        folder=OUT/str(seed)
        cumulative={arm:{1:0.} for arm in arms}
        reference_folder=OUT/'runs'/f'{seed}-guided'
        ref_records=[json.loads((reference_folder/f'log-{e:02}.json').read_text()) for e in range(1,61)]
        reference_cost=sum(r['selection_seconds']+r['train_seconds'] for r in ref_records)
        component={arm:{'fit':0.,'selection':0.,'natural_selection':0.,'common':0.} for arm in arms}
        for e in range(2,61):
            for arm in arms:
                row=(cost_row(seed,arm,e) if cost_row else json.loads((folder/f'epoch-{e:02}.json').read_text()))
                fit,select,common = row['fit_seconds'][arm],row['selection_seconds'][arm],row['common_seconds']
                natural=row['natural_selection_seconds'][arm]
                cumulative[arm][e]=cumulative[arm][e-1]+fit+natural+common
                component[arm]['natural_selection']+=natural
                component[arm]['fit']+=fit;component[arm]['selection']+=select;component[arm]['common']+=common
        budget=cumulative[baseline][60]
        epochs=[e for e in range(2,61) if cumulative[candidate][e]<=budget
                and (OUT/pattern.format(seed=seed,arm=candidate,epoch=e)).is_file()]
        if not epochs:
            raise ValueError(f'no cost-matched candidate checkpoint for {seed}')
        e=max(epochs)
        pairs[seed]={arm:(ep,OUT/pattern.format(seed=seed,arm=arm,epoch=ep)) for arm,ep in [(baseline,60),(candidate,e)]}
        report[seed]={'shared_full_reference_and_warm_fit_selection_s':reference_cost,
                      'downstream_epoch2_to_60_s':{arm:cumulative[arm][60] for arm in arms},
                      'total_incl_shared_reference_s':{arm:reference_cost+cumulative[arm][60] for arm in arms},
                      'downstream_components_s':component,
                      'instrumented_downstream_including_all_offers_s':{arm:sum(component[arm][k] for k in ('fit','selection','common')) for arm in arms},'budget_candidate_epoch':e,
                      'unspent_budget_s':budget-cumulative[candidate][e]}
    return pairs,report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--arms',nargs=2,default=ARMS)
    p.add_argument('--epochs',nargs='+',type=int,default=[5,60])
    p.add_argument('--suffix',default='')
    p.add_argument('--path',default='{seed}/{arm}-{epoch:02}.pt')
    p.add_argument('--skip-cost',action='store_true')
    a=p.parse_args()
    sets={}
    for epoch in a.epochs:
        sets[str(epoch)]={seed:{arm:(epoch,OUT/a.path.format(seed=seed,arm=arm,epoch=epoch)) for arm in a.arms} for seed in a.seeds}
    if not a.skip_cost:
        sets['equal_downstream_time'],costs=cost_match(a.seeds,a.arms,a.path)
        snapshot(OUT/f'cost{a.suffix}.json',costs)
    evaluate(sets,a.seeds,a.arms,suffix=a.suffix)
