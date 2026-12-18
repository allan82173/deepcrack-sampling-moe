"""Paired-photo intervals conditional on the two measured seeds, percent-point scale."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
counts=np.load(root/'bn-photo-counts.npz')['counts']
# Dimensions: seed, threshold convention, model, photo, counts.
def metrics(a):
    fp,tp,detected,bg,fg,thin=np.moveaxis(a,-1,0)
    return np.stack([detected/thin, tp/(fg+fp), fp/bg],axis=-1)*100

def differences(x):
    rr,rg,gr,gg,ref_r,ref_g=np.moveaxis(x,-2,0)
    return np.stack([gg-rr,(gr-rr+gg-rg)/2,(rg-rr+gg-gr)/2,ref_g-ref_r,(ref_g-ref_r)-(gg-rr)],axis=-2)

central=differences(metrics(counts.sum(3))).mean(0)
rng=np.random.default_rng(9261)
rep=[]
for _ in range(3000):
    freq=np.bincount(rng.integers(237,size=237),minlength=237)
    summed=np.einsum('skmic,i->skmc',counts,freq)
    rep.append(differences(metrics(summed)).mean(0))
lo,hi=np.quantile(rep,[.025,.975],axis=0)
(root/'bn-effects.json').write_text(json.dumps(dict(interpretation='Cross-network BN buffers are incompatible (one hybrid detects zero thin pixels). Symmetric hybrid contrasts are algebra only and cannot identify natural training mechanisms. Calibration is on 512 common training tiles without gradients. Intervals resample test photos conditional on two seeds.',conventions=['common_random_f1','own_val_f1','matched_val_fpr'],comparisons=['native_guided_minus_random','weights_symmetric','buffers_symmetric','recalibrated_guided_minus_random','recalibrated_gap_minus_native_gap'],metrics=['thin_recall','iou','background_fpr'],point=central.tolist(),lo=lo.tolist(),hi=hi.tolist()),indent=2))
print(np.round(central,4));print('thin recall intervals',np.round(lo[:,:,0],3),np.round(hi[:,:,0],3))
