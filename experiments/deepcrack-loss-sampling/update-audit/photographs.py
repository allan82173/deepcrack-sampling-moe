"""Compare completed branches on the same test photographs; no refitting or inference."""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SEEDS = (307, 919)
POLICIES = ('random', 'hard', 'guided')


def by_condition(counts):
    result = {}
    for si, seed in enumerate(SEEDS):
        seed_scores = {}
        for idx, policy in enumerate(POLICIES):
            fp, tp, thin_tp, bg, pos, thin = counts[si, idx].sum(axis=0)
            seed_scores[policy] = dict(thin_recall=thin_tp/thin, other_recall=(tp-thin_tp)/(pos-thin),
                                       background_fpr=fp/bg, precision=tp/(tp+fp), false_positive_pixels=int(fp))
        result[str(seed)] = seed_scores
    return result


def changes(counts, first, second):
    """Net detection gain. Macro uses only images containing labeled thin cracks."""
    small = counts[0, 0, :, 5]
    assert np.all(counts[..., 5] == small)
    valid = small > 0
    d = counts[:, second, :, 2] - counts[:, first, :, 2]
    stats = {}
    for label, delta in zip(['307', '919', 'mean'], [d[0], d[1], d.mean(0)]):
        rates = 100 * delta[valid] / small[valid]
        micro = 100 * delta.sum() / small.sum()
        # Max change to the pixel-pooled estimate when omitting one photograph.
        loo = 100*(delta.sum()-delta)/(small.sum()-small)
        stats[label] = dict(positive=int((rates>0).sum()), zero=int((rates==0).sum()),
                            negative=int((rates<0).sum()), eligible_images=int(valid.sum()), pooled_pp=micro,
                            photo_mean_pp=rates.mean(), photo_median_pp=np.median(rates),
                            loo_min_pp=loo.min(), loo_max_pp=loo.max(),
                            pooled_leave_largest_five_abs_changes_pp=100*(delta.sum()-delta[np.argsort(abs(delta))[-5:]].sum())/(small.sum()-small[np.argsort(abs(delta))[-5:]].sum()))
    return stats


if __name__ == '__main__':
    z=np.load(ROOT/'test-by-photo.npz')
    r=json.loads((ROOT/'results.json').read_text())
    output={}
    for key in ('counts','matched_val_fpr_counts'):
        c=z[key]
        output[key]=dict(scores=by_condition(c), guided_vs_random=changes(c,0,2),
                         guided_vs_hard=changes(c,1,2))
    output['threshold_probabilities']=(z['thresholds']/2047).tolist()
    trans=z['changes'][:,1].sum(axis=1)
    output['F1_thin_pixel_transition_random_guided'] = (trans/trans.sum(axis=1)[:,None]).tolist()
    assert np.array_equal(trans[:,1]-trans[:,2],(z['counts'][:,2,:,2]-z['counts'][:,0,:,2]).sum(axis=-1))
    output['validation']= {}
    for seed, log in r['seed'].items():
        row={}
        for pol in ('random','guided'):
            curve=log[pol]['curve']
            row[pol] = dict(validation_e5_e15_e30_e60=[v for v in curve if v[0] in (5,15,30,60)], compute_minutes=log[pol]['compute']/60)
        output['validation'][seed]=row
    # Exploratory image-level audit. Same RGB/foreground-ring descriptor as training.
    # Random and guided predictions are averaged across the two fixed seeds.
    from scipy.ndimage import binary_dilation
    cache=Path('/tmp/deepcrack-feedback-v1')
    images=np.load(cache/'test-x.npy',mmap_mode='r')
    masks=np.load(cache/'test-y.npy',mmap_mode='r')
    contrast=[]
    for img, mask in zip(images,masks):
        mask=mask.astype(bool)
        gray=img.astype(np.float32).mean(2)
        ring=binary_dilation(mask,iterations=3)&~mask
        contrast.append(abs(gray[mask].mean()-gray[ring].mean()) if mask.any() and ring.any() else 0.)
    c=z['matched_val_fpr_counts'].mean(axis=0)
    valid=np.flatnonzero(c[0,:,5]>0)
    output['photo_contrast_quartiles_matched_val_fpr']=[]
    for q in np.array_split(valid[np.argsort(np.asarray(contrast)[valid])],4):
        t=c[:,q].sum(1)
        recalls=t[:,2]/t[:,5]
        output['photo_contrast_quartiles_matched_val_fpr'].append(dict(
            photos=len(q), range=[float(np.min(np.asarray(contrast)[q])),float(np.max(np.asarray(contrast)[q]))],
            thin_pixels=int(t[0,5]), recall_random_hard_guided=recalls.tolist(),
            fraction_all_guided_missed_thin=float((t[2,5]-t[2,2])/(c[2,:,5]-c[2,:,2]).sum())))
    (OUT/'photographs.json').write_text(json.dumps(output,indent=2,allow_nan=False))
    print(json.dumps(output, indent=1))
