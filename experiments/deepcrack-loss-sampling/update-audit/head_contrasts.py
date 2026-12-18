"""Equal-order mean of readout swaps; output scores are in percentage points."""
from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent
base=np.load(root/'bn-photo-counts.npz')['counts']
head=np.load(root/'head-photo-counts.npz')['counts']
rows=np.concatenate((base[:,:,:1],head,base[:,:,3:4]),axis=2)
def effects(a):
    fp,tp,detected,bg,fg,thin=np.moveaxis(a,-1,0)
    metrics=np.stack([detected/thin,tp/(fg+fp),fp/bg],axis=-1)*100
    rr,rg,gr,gg=np.moveaxis(metrics,-2,0)
    return np.stack([rg-rr,gg-gr,(rg-rr+gg-gr)/2,(gr-rr+gg-rg)/2],axis=-2)
central=effects(rows.sum(3))
reps=[];rng=np.random.default_rng(9261)
for _ in range(3000):
    freq=np.bincount(rng.integers(237,size=237),minlength=237)
    reps.append(effects(np.einsum('skmic,i->skmc',rows,freq)).mean(0))
lo,hi=np.quantile(reps,[.025,.975],axis=0)
(root/'head-contrasts.json').write_text(json.dumps(dict(conventions=['common_random_f1','own_val_f1','matched_val_fpr'],metric_order=['thin_recall_pp','iou_pp','background_fpr_pp'],contrasts=['guided_head_on_random_backbone_minus_random','guided_minus_random_head_on_guided_backbone','equal_order_head_contrast','equal_order_backbone_and_bn_contrast'],per_seed=central.tolist(),mean=central.mean(0).tolist(),lo=lo.tolist(),hi=hi.tolist()),indent=2))
print('means',central.mean(0).round(4));print('thin intervals',lo[:,:,0].round(3),hi[:,:,0].round(3))
