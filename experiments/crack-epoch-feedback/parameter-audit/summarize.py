"""Summarize matched experiments. Trial-level measurements are clustered by seed."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
NBOOT=5000


def interval(x):
    x=np.asarray(x,dtype=float)
    finite=x[np.isfinite(x)]
    if not len(finite):
        return None
    rng=np.random.default_rng(4317)
    boot=finite[rng.integers(len(finite),size=(NBOOT,len(finite)))].mean(1)
    return [float(finite.mean()), *np.quantile(boot,[.025,.975]).tolist()]


def cos(v):
    return v[...,2]/np.sqrt(v[...,0]*v[...,1]).clip(min=1e-30)


def by_seed(x):
    return interval(x.reshape(len(x),-1).mean(1))


def main():
    layout=json.loads((DATA/'layout.json').read_text())
    groups=np.array([item[-1] for item in layout])
    size=np.array([item[1] for item in layout])
    end=np.load(DATA/'endpoint.npz'); seeds=end['seeds']; ns=len(seeds)
    # The axis order is seed, trial, measurement type, tensor, norm/dot statistic.
    def stack(prefix,key):
        return np.stack([np.load(DATA/f'{prefix}-{s}.npz')[key] for s in seeds])
    geo=stack('steps','geometry'); pred=stack('steps','predictions')
    attribution=stack('steps','attribution'); tile=stack('steps','tiles')
    fidelity=stack('steps','fidelity')
    # Crossed predictions [WrBr, WrBa, WaBr, WaBa]. Split the interaction evenly.
    def split(v):
        return (v[:,:,2]-v[:,:,0]+v[:,:,3]-v[:,:,1])/2,(v[:,:,1]-v[:,:,0]+v[:,:,3]-v[:,:,2])/2
    gap=pred[:,:,:,0]-pred[:,:,:,1]; wp,bp=split(gap); total=gap[:,:,3]-gap[:,:,0]
    cutoff=pred[:,:,:,2]; wrec,brec=split(cutoff)
    overall=geo.sum(axis=3); directions=cos(overall)
    median_dirs={k:interval(np.median(directions[:,:,j],axis=1)) for j,k in enumerate(('raw','second_only','actual'))}
    dg=tile[:,:,1,:2].sum(2)-tile[:,:,0,:2].sum(2)
    rho=lambda a,b: np.array([spearmanr(x,y).statistic if np.ptp(x) and np.ptp(y) else np.nan for x,y in zip(a,b)])
    out={'n_seeds':int(ns),'n_trials':int(np.prod(tile.shape[:2])),'n_scalar_weights':int(sum(size)),
         'loss_fidelity':float(fidelity[:,:,0].max()),'probability_fidelity':float(fidelity[:,:,1].max()),
         'cosine_mean_of_seed_medians':median_dirs,'tiles':{},
         'one_step':{k:by_seed(x) for k,x in dict(total=total,weights=wp,buffers=bp,
                        abs_weights=np.abs(wp),abs_buffers=np.abs(bp),
                        fixed_recall=cutoff[:,:,3]-cutoff[:,:,0],fixed_recall_weights=wrec,
                        fixed_recall_buffers=brec,first_order=attribution.sum(-1),
                        abs_taylor_error=np.abs(wp-attribution.sum(-1))).items()},
         'rank_correlation':{'loss_advantage_to_prob_gap':interval(rho(dg,total)),
                             'loss_advantage_to_weight_only_gap':interval(rho(dg,wp)),
                             'taylor_to_swap':interval(rho(attribution.sum(-1),wp))}}
    for j,k in enumerate(('bce','dice','pixels','positive_dlogit','negative_dlogit','positive_probability')):
        out['tiles'][k]=[by_seed(tile[:,:,a,j]) for a in (0,1)]
        out['tiles'][k].append(by_seed(tile[:,:,1,j]-tile[:,:,0,j]))
    out['tiles']['total_loss']=[by_seed(tile[:,:,a,:2].sum(2)) for a in (0,1)]
    density=tile[:,:,:,3].sum(1)/tile[:,:,:,2].sum(1)
    out['tiles']['signal_per_foreground_pixel']=[interval(density[:,a]) for a in (0,1)]
    exposure=end['exposure']
    out['full_epoch_exposures']=[interval(exposure[:,i]) for i in range(4)]
    move=end['movement'][:,1]
    incidence=end['pixel_transitions']; totals=incidence.sum(1)
    # Paired photo + seed bootstrap, retaining full clusters; include all 113 parents.
    # The other 87 clusters contain no eligible thin pixels.
    full=np.concatenate([incidence,np.zeros((ns,113-incidence.shape[1],4),dtype=np.int64)],axis=1)
    rng=np.random.default_rng(8722); draws=[]
    for _ in range(NBOOT):
        si=rng.integers(ns,size=ns); pi=rng.integers(113,size=113)
        sample=full[si][:,pi].sum(1)
        if sample[0].sum():
            draws.append((sample/sample.sum(1,keepdims=True)).mean(0))
    out['pixel_fraction']=(totals/totals.sum(1,keepdims=True)).mean(0).tolist()
    out['pixel_ci']=np.quantile(draws,[.025,.975],axis=0).tolist()
    changed=incidence[:,:,1]+incidence[:,:,2]
    balance=incidence[:,:,1]-incidence[:,:,2]
    mass=float(changed.sum())
    photo_abs=np.abs(balance).sum(); seed_abs=np.abs(balance.sum(1)).sum()
    out['cancellation_fractions']=[float(x/mass) for x in
        (mass-photo_abs,photo_abs-seed_abs,seed_abs-abs(balance.sum()),abs(balance.sum()))]
    out['photo_sign_counts']=[int((np.sign(balance.mean(0))==s).sum()) for s in (1,-1,0)]
    out['final_directions']=interval(cos(move.sum(1)))
    pergroup={}
    for group in dict.fromkeys(groups):
        mask=groups==group; gm=geo[:,:,:,mask,:].sum(3)
        end_g=move[:,mask].sum(1); infl=attribution[:,:,mask].sum(2)
        pergroup[group]=dict(n=int(size[mask].sum()), cos_step=interval(np.median(cos(gm[:,:,2,:]),axis=1)),
            final_cos=interval(cos(end_g)),end_sq_share=interval(end_g[:,3]/move[:,:,3].sum(1)),
            end_rms=interval(np.sqrt(end_g[:,3]/size[mask].sum())), gap_taylor=by_seed(infl),
            abs_gap_taylor=by_seed(abs(infl)))
    out['groups']=pergroup
    with (DATA/'tensor-summary.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['tensor','shape','n','group','gradient_cos','update_cos',
            'one_step_delta_rms','end_distance_rms','end_distance_share','linear_probe_effect'])
        for t,(name,n,shape,group) in enumerate(layout):
            score=[np.median(cos(geo[:,:,j,t,:]),1).mean() for j in (0,2)]
            writer.writerow([name,'x'.join(map(str,shape)),n,group,*score,np.sqrt(geo[:,:,2,t,3]/n).mean(),
                np.sqrt(move[:,t,3]/n).mean(),(move[:,t,3]/move[:,:,3].sum(1)).mean(),attribution[:,:,t].mean()])
    q=stack('operating','equal_fpr_recall'); ew=(q[:,2]-q[:,0]+q[:,3]-q[:,1])/2
    de=(q[:,1]-q[:,0]+q[:,3]-q[:,2])/2
    out['fixed_fpr']={'arms':[interval(x) for x in q.T], 'difference':interval(q[:,3]-q[:,0]),
                      'encoder':interval(ew),'decoder':interval(de),
                      'interaction':interval(q[:,3]-q[:,2]-q[:,1]+q[:,0])}
    factors=stack('foreground','factors'); boost=stack('foreground','boosted')
    standard=pred[:,:,[0,3],:]
    boost_gap=boost[...,0]-boost[...,1]; std_gap=standard[...,0]-standard[...,1]
    gain=boost_gap-std_gap
    out['foreground_intervention']={'changed':int((factors>1).sum()),'capped':int((factors==4).sum()),
        'mean_gain_factor':by_seed(factors),'random_gap':by_seed(gain[:,:,0]),'selected_gap':by_seed(gain[:,:,1]),
        'specific_gap':by_seed(gain[:,:,1]-gain[:,:,0]),'selected_recall':by_seed(boost[:,:,1,2]-standard[:,:,1,2]),
        'selected_fpr':by_seed(boost[:,:,1,3]-standard[:,:,1,3])}
    out['replay']={}
    for seed in seeds[:3]:
        a=np.load(DATA/f'trajectory-{seed}.npz')
        z=a['geometry'].sum(1)
        out['replay'][str(seed)]={'steps':a['steps'].tolist(),'displacement_cos':cos(z).tolist(),
            'displacement_norm':np.sqrt(z[:,3]).tolist(),
            'original_loss_max':[float(a[k].max()) for k in ('random_loss_errors','selected_loss_errors')],
            'end_errors':a['endpoint_errors'].tolist(),
            'n_steps':[len(a[k]) for k in ('random_step_norm_sq','selected_step_norm_sq')]}
    (DATA/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
    print('summary complete',len(seeds),out['n_trials'])


if __name__=='__main__':
    main()
