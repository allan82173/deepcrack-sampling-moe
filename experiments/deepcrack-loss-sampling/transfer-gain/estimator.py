"""First-order transfer gain for replacing one proposed *batch* with another.

Only labelled training originals, candidate gradients and the live pre-step AdamW
state enter the score. All candidates share the same anchor gradient, augmentation
and starting parameters. The predicted gain excludes BatchNorm running-buffer
updates and curvature of the anchor loss. Neither model nor optimizer is stepped.
"""
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'early-decoder'))
import train as fit


def _flatten(values):
    return torch.cat([t.detach().reshape(-1) for t in values])


def _reference_gradient(model, params, panel):
    # Match native_loss()'s global pixel weights across the original photographs.
    x,y,thin = panel
    ring = (F.max_pool2d(y[:,None],7,1,3)[:,0]-y).clamp_min(0)
    n_thin,n_ring = thin.sum(),ring.sum()
    if n_thin.item()==0 or n_ring.item()==0:
        raise ValueError("Reference panel needs both thin crack and background ring pixels")
    reference = None
    for start in range(0,len(x),4):
        sl=slice(start,start+4)
        with torch.autocast('mps',dtype=torch.float16):
            z,_=model(x[sl])
        z=z.float()
        loss=.5*((F.softplus(-z)*thin[sl]).sum()/n_thin+(F.softplus(z)*ring[sl]).sum()/n_ring)
        grad=_flatten(torch.autograd.grad(loss*fit.LOSS_SCALE,params))/fit.LOSS_SCALE
        if reference is None:
            reference=grad
        else:
            reference.add_(grad)
    return reference


def _training_gradient(model, params, data, ids, augmentation):
    x,y=fit.aug(*fit.batch(data,ids),augmentation)
    with torch.autocast('mps',dtype=torch.float16):
        z,_=model(x)
    loss=fit.loss_terms(z.float(),y)[0].mean()
    return _flatten(torch.autograd.grad(loss*fit.LOSS_SCALE,params))/fit.LOSS_SCALE


def _virtual_weights(weights, gradient, first, second, *, lr, beta1, beta2,
                     correction1, correction2, epsilon, decay):
    """Bias-corrected tentative new weights under non-AMSGrad AdamW."""
    moment=torch.lerp(first,gradient,1-beta1)
    variance=torch.addcmul(second*beta2,gradient,gradient,value=1-beta2)
    denom=variance.sqrt().div_(correction2**.5).add_(epsilon)
    return torch.addcdiv(weights*(1-lr*decay),moment,denom,value=-lr/correction1)


def reference_gradient(model, panel):
    """Compute one reusable anchor gradient at the fixed state shared by both offers."""
    before=model.training
    try:
        model.eval()
        return _reference_gradient(model,list(model.parameters()),panel)
    finally:
        model.train(before)


def score_many(model, opt, train, base_ids, alternatives, augmentation, step, panel, reference=None, extra_reference=None):
    """Predict L_ref(after base) - L_ref(after alternative) for each proposed batch.

    panel: fit.batch(native_training_dataset, disjoint_original_ids, True).
    alternatives: sequence of full batch ID arrays, corresponding to base_ids.
    The caller owns panel sampling/exclusion and frozen scoring/call budgets.
    Scores are in units of BCE; positive favours the alternative. Cached scalar
    settings, parameter layout, reference gradient and baseline prediction are
    shared across the alternatives of this decision, never across model updates.
    """
    if len(alternatives)==0:
        return []
    params=list(model.parameters())
    group=opt.param_groups[0]
    if (len(opt.param_groups)!=1 or group['amsgrad'] or group.get('maximize')
            or any(p is not q for p,q in zip(group['params'],params,strict=True))):
        raise ValueError("Estimator assumes the parent trainer's one-group AdamW")
    step_state=opt.state[params[0]]['step']
    next_step=int(step_state.item())+1
    if next_step!=step:
        raise ValueError(f'Optimizer next step {next_step} differs from trainer step {step}')
    b1,b2=group['betas']
    kwargs=dict(lr=float(.001*(1+np.cos(np.pi*(step-100)/8000))/2),beta1=b1,beta2=b2,
                correction1=1-b1**next_step,correction2=1-b2**next_step,
                epsilon=group['eps'],decay=group['weight_decay'])
    first=_flatten([opt.state[p]['exp_avg'] for p in params])
    second=_flatten([opt.state[p]['exp_avg_sq'] for p in params])
    weights=_flatten(params)
    prior_mode=model.training
    buffers=[(v,v.detach().clone()) for v in model.buffers()]
    def restore():
        with torch.no_grad():
            for v,original in buffers:
                v.copy_(original)
    def virtual(ids):
        try:
            return _virtual_weights(weights,_training_gradient(model,params,train,ids,augmentation),
                                    first,second,**kwargs)
        finally:
            restore()
    try:
        model.eval()
        ref=_reference_gradient(model,params,panel) if reference is None else reference
        if ref.shape!=weights.shape or ref.device!=weights.device:
            raise ValueError("Invalid full-network reference gradient")
        if extra_reference is not None and (extra_reference.shape != weights.shape
                                             or extra_reference.device != weights.device):
            raise ValueError("Invalid secondary reference gradient")
        model.train()
        baseline=virtual(base_ids)
        spans={}
        offset=0
        for name,p in model.named_parameters():
            key=name.split('.')[0]
            spans[key]=(spans.get(key,(offset,))[0],offset+p.numel())
            offset+=p.numel()
        results=[]
        for alt in alternatives:
            delta=baseline-virtual(alt)
            product=ref*delta
            blocks=list(spans)
            vals=torch.stack([product.sum(),delta.norm(),
                              *[product[slice(*spans[k])].sum() for k in blocks]]).cpu().tolist()
            if not np.all(np.isfinite(vals)):
                raise ValueError(f'Nonfinite predicted gain at step {step}')
            results.append(dict(score=vals[0],step_difference_norm=vals[1],
                                by_group=dict(zip(blocks,vals[2:]))))
            if extra_reference is not None:
                secondary=float((delta*extra_reference).sum().detach().cpu())
                if not np.isfinite(secondary):
                    raise ValueError(f'Nonfinite secondary projected gain at step {step}')
                results[-1]['operating_score']=secondary
        return results
    finally:
        restore()
        model.train(prior_mode)


def score(model,opt,train,base_ids,alternative_ids,augmentation,step,panel,reference=None,extra_reference=None):
    return score_many(model,opt,train,base_ids,[alternative_ids],augmentation,step,panel,reference=reference,extra_reference=extra_reference)[0]
