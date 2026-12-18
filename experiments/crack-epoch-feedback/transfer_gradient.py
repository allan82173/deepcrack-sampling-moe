"""Frozen-head, per-tile derivative estimates at the current segmentation model."""
import numpy as np
import torch
import torch.nn.functional as F

def classifier_gradients(model, data, ids):
    chunks=[]
    classifier=model.decode_head.classifier
    captured=[]
    hook=classifier.register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach()))
    old_training=model.training
    try:
        model.eval()
        for start in range(0,len(ids),8):
            batch=ids[start:start+8]
            with torch.no_grad():
                raw=model(data.inputs(batch)).logits
            head_input=captured.pop()
            leaf=raw.detach().requires_grad_(True)
            target=torch.from_numpy(data.y[batch]).to(leaf.device).float()
            pred=F.interpolate(leaf,size=target.shape[-2:],mode='bilinear',align_corners=False)[:,0]
            bce=F.binary_cross_entropy_with_logits(pred,target,reduction='none').mean((1,2))
            prob=pred.sigmoid()
            dice=1-(2*(prob*target).sum((1,2))+1)/(prob.sum((1,2))+target.sum((1,2))+1)
            spatial=torch.autograd.grad((bce+dice).sum(),leaf)[0].detach()
            grad=torch.bmm(head_input.flatten(2),spatial.flatten(2).transpose(1,2))[:,:,0]
            chunks.append(grad.cpu().numpy())
    finally:
        hook.remove()
        model.train(old_training)
    return np.concatenate(chunks)

def derivative_score(model,opt,data,anchors,background,receivers):
    # Precondition the first-order predictions using the current Adam diagonal.
    # Candidate ordering compares a single changed positive in an otherwise fixed batch.
    raw=classifier_gradients(model,data,np.r_[anchors,background,receivers])
    variance=opt.state[model.decode_head.classifier.weight]['exp_avg_sq'].detach().flatten().cpu().numpy()
    denom=np.sqrt(variance)
    scale=1/np.maximum(denom,np.maximum(np.median(denom)*.05,1.e-8))
    ag,bg,rg=np.split(raw,[len(anchors),len(anchors)+len(background)])
    # reference high-loss positives plus backgrounds penalizes indiscriminate positive shifts
    direction=.5*(ag.mean(0)+bg.mean(0))
    score=(rg*scale)@direction
    assert np.isfinite(score).all()
    return score,dict(references=anchors.tolist(),background=background.tolist(),
                      scores=score.tolist(),receivers=receivers.tolist(),
                      reference_norm=float(np.linalg.norm(direction)),scale_median=float(np.median(scale)))
