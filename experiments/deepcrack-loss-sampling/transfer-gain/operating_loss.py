"""Train-panel gradient of missed thin pixels at a fixed soft background FPR.

For each panel define tau by mean_bg sigmoid((logit-tau)/T)=0.006.
The loss is 1 - mean_thin sigmoid((logit-tau)/T). The derivative through
tau cancels a common shift of all logits. Thick positives have zero direct
weight. Candidate training losses, optimizer and LR remain unchanged.

A detached streaming pass locates tau using a compact histogram of the model's
native logits. A second pass accumulates the analytic VJP with <=4 image graphs
in memory. The anchor is reusable across competing batches at the same state.
"""
from dataclasses import dataclass
from contextlib import nullcontext
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
import torch
from estimator import fit, _flatten

# Fixed prospectively: T is in raw logit units. It gives useful boundary
# gradients even when thin positives occupy only a few pixels on a photo.
TEMPERATURE=.5
FALSE_POSITIVE_RATE=.006


@dataclass
class OperatingPoint:
    tau: float
    loss: float
    fpr: float
    thin_count: int
    thin_slope_mean: float
    background_slope_sum: float


def _solve(bg_values, bg_counts, thin_values, thin_counts):
    if not len(bg_counts) or not len(thin_counts):
        raise ValueError('Panel needs at least one background and one thin pixel')
    if not np.isfinite(bg_values).all() or not np.isfinite(thin_values).all():
        raise ValueError('Nonfinite panel logits')
    bg_values=np.asarray(bg_values,dtype=np.float64)
    thin_values=np.asarray(thin_values,dtype=np.float64)
    bg_counts=np.asarray(bg_counts,dtype=np.float64)
    thin_counts=np.asarray(thin_counts,dtype=np.float64)
    nbg=bg_counts.sum()
    def fpr(tau):
        return float(np.sum(bg_counts*expit((bg_values-tau)/TEMPERATURE))/nbg)
    tau=brentq(lambda t:fpr(t)-FALSE_POSITIVE_RATE,
               bg_values.min()-40*TEMPERATURE,bg_values.max()+40*TEMPERATURE,xtol=1e-12)
    zbg=(bg_values-tau)/TEMPERATURE
    zthin=(thin_values-tau)/TEMPERATURE
    def slope(z):
        small=expit(-np.abs(z))
        return small*(1-small)
    point=OperatingPoint(tau=tau,loss=float(np.sum(thin_counts*expit(-zthin))/thin_counts.sum()),
                         fpr=fpr(tau),thin_count=int(thin_counts.sum()),
                         thin_slope_mean=float(np.sum(thin_counts*slope(zthin))/thin_counts.sum()),
                         background_slope_sum=float(np.sum(bg_counts*slope(zbg))))
    if point.background_slope_sum<=0:
        raise ValueError('No numerically resolvable background FPR gradient')
    return point


class _Histograms:
    def __init__(self):
        self.half=np.zeros((2,65536),dtype=np.int64)
        self.full=[[],[]]

    def add(self,logits,bg,thin):
        # The MPS autocast U-Net produces FP16 logits. Bin exact IEEE bit
        # patterns, not rounded probabilities. Float32/64 uses exact uniques.
        for i,mask in enumerate((bg,thin)):
            values=logits[mask]
            if values.dtype==np.float16:
                self.half[i]+=np.bincount(values.view(np.uint16),minlength=65536)
            else:
                self.full[i].append(np.unique(values,return_counts=True))

    def solve(self):
        joined=[]
        for i in range(2):
            pairs=self.full[i].copy()
            active=self.half[i]>0
            if np.any(active):
                codes=np.flatnonzero(active).astype(np.uint16)
                pairs.append((codes.view(np.float16).astype(np.float64),self.half[i,active]))
            if not pairs:
                raise ValueError('Empty reference pixel class')
            joined.extend((np.concatenate([v for v,n in pairs]),np.concatenate([n for v,n in pairs])))
        return _solve(*joined)


def _autocast(model_input):
    return torch.autocast('mps',dtype=torch.float16) if model_input.device.type=='mps' else nullcontext()


def _point(model,panel):
    x,y,t=panel
    hist=_Histograms()
    with torch.no_grad():
        for start in range(0,len(x),4):
            sl=slice(start,start+4)
            with _autocast(x):
                z,_=model(x[sl])
            hist.add(z.detach().cpu().numpy(),~y[sl].bool().cpu().numpy(),t[sl].bool().cpu().numpy())
    return hist.solve()


def loss_value(model,panel):
    """Post-update measurement for separate panels, in missed thin-pixel fraction."""
    training=model.training
    try:
        model.eval()
        return _point(model,panel).loss
    finally:
        model.train(training)


def reference_gradient(model,panel):
    """Drop-in transfer estimator anchor for the fixed-FPR missed thin fraction."""
    training=model.training
    try:
        model.eval()
        point=_point(model,panel)
        x,y,t=panel
        params=list(model.parameters())
        result=None
        for start in range(0,len(x),4):
            sl=slice(start,start+4)
            with _autocast(x):
                z,_=model(x[sl])
            logits=z if z.dtype==torch.float64 else z.float()
            with torch.no_grad():
                prob_small=torch.sigmoid(-(logits-point.tau).abs()/TEMPERATURE)
                slope=prob_small*(1-prob_small)
                dz=(slope/TEMPERATURE)*(
                    (1-y[sl])*point.thin_slope_mean/point.background_slope_sum
                    -t[sl]/point.thin_count)
            grad=_flatten(torch.autograd.grad(logits,params,grad_outputs=dz*fit.LOSS_SCALE))/fit.LOSS_SCALE
            if result is None:
                result=grad
            else:
                result.add_(grad)
        return result
    finally:
        model.train(training)
