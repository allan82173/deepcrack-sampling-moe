"""Cross the two encoders and decoders at their final, saved weights. Equalized
held-out background FPR is retrospective, not a deployable calibration rule.
"""
import torch.nn.functional as F
from shared import *
from evaluate import ZERO, RES, LEVELS


def equal_fpr(hist):
    bg,thin=hist
    target=.01*bg.sum()
    reverse=bg[::-1].cumsum()
    k=np.searchsorted(reverse,target)
    bin_id=len(bg)-1-k
    above=bg[bin_id+1:].sum()
    fraction=(target-above)/bg[bin_id]
    return (thin[bin_id+1:].sum()+fraction*thin[bin_id])/thin.sum()


@torch.inference_mode()
def run():
    data,_,_,parents,cut=parts()
    original=np.load(ART/'confirmation-paired-counts.npz')
    models=[create(1009)[0].eval(),create(1009)[0].eval()]
    for k,pair in enumerate(PAIRS):
        runs=run_pair(pair); seed=runs[0]['seed']
        dest=OUT/f'operating-{seed}.npz'
        if dest.exists():
            continue
        for model,r in zip(models,runs):
            model.load_state_dict(checkpoint(CK/Path(r['checkpoint']).name))
        hist=np.zeros((4,2,LEVELS),dtype=np.int64)
        for parent in parents:
            ids=parent*16+np.arange(16); x=data.inputs(ids)
            y=data.y[ids].astype(bool); thin=y&(data.ft[ids,1]<=cut)[:,None,None]
            for i,encoder in enumerate(models):
                features=encoder.segformer(x,output_hidden_states=True,return_dict=True).hidden_states
                for j,decoder in enumerate(models):
                    raw=F.interpolate(decoder.decode_head(features),size=x.shape[-2:],
                                      mode='bilinear',align_corners=False)[:,0].cpu().numpy()
                    values=np.clip(np.rint(raw*RES)+ZERO,0,LEVELS-1).astype(np.uint16)
                    for c,mask in enumerate((~y,thin)):
                        hist[2*i+j,c]+=np.bincount(values[mask],minlength=LEVELS)
        for z,key,r in zip((0,3),('random','candidate'),runs):
            row=original[key][k].sum(0)
            c=hist[z,:,r['threshold']+1:].sum(1)
            assert np.array_equal(c,row[[1,4]]), (seed,key,c,row[[1,4]])
        recall=[equal_fpr(v) for v in hist]
        np.savez_compressed(dest,histogram=hist,equal_fpr_recall=recall)
        print(seed,np.round(recall,4),flush=True)


if __name__=='__main__':
    run()
