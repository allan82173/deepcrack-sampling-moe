"""Unseen-domain replication with two model families and a frozen decision rule."""
import io,zipfile,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from evaluate import r,aigle,audit,predict,threshold,thin,counts,ROOT,CK,SEEDS
from clicks import esar
from unet_model import SmallUNet
def tree():
    p=Path('/tmp/crack-tree200.zip')
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='931e6308e34b4be2c039453dfbf109f4b15502e8f32b049ac8bd07539ae78b93'
    z=zipfile.ZipFile(p)
    rgb=zipfile.ZipFile(io.BytesIO(z.read('cracktree200/cracktree200rgb.zip')))
    gt=zipfile.ZipFile(io.BytesIO(z.read('cracktree200/cracktree200_gt.zip')))
    rows=[]
    for key in sorted((k for k in gt.namelist() if k.endswith('.png')),key=lambda k:int(Path(k).stem)):
        name=Path(key).stem;m=r.image(gt,key)>127;x=r.image(rgb,'cracktree200rgb/'+name+'.jpg')
        assert m.shape==x.shape and m.mean()<.2
        rows.append((x,m,name))
    assert len(rows)==206
    blocks=np.arange(len(rows))//10
    chosen=np.random.default_rng(20261120).permutation(len(rows)//10)[:3]
    panels=[rows[i*10+2:i*10+7] for i in chosen]
    query=[row for row,g in zip(rows,blocks) if g not in chosen]
    manifest=dict(support=[[t[2] for t in s] for s in panels],query=[t[2] for t in query],blocks=[int(g) for g in blocks if g not in chosen],unused=[t[2] for i,t in enumerate(rows) if blocks[i] in chosen and i%10 not in range(2,7)])
    (ROOT/'tree-panels.json').write_text(json.dumps(manifest,indent=1))
    return panels,query,rows
def grad(net,row):
    x,m,key=row;pts=np.argwhere(m);xs=[];ys=[]
    rng=np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
    for i in range(8):
        if i%2 and len(pts): y,c=np.clip(pts[rng.integers(len(pts))]-48,0,np.array(x.shape)-96)
        else:y,c=rng.integers(np.array(x.shape)-95)
        xs.append(x[y:y+96,c:c+96]);ys.append(m[y:y+96,c:c+96])
    net.zero_grad();loss=F.binary_cross_entropy_with_logits(net(r.tensor(xs)/255),r.tensor(ys),pos_weight=torch.tensor(8.,device=r.device))
    gradients=torch.autograd.grad(loss,net.parameters())
    return np.concatenate([g.detach().cpu().numpy().ravel() for g in gradients])
def signal(net,support,src,domain):
    sg=np.stack([grad(net,row) for row in src]);tg=np.stack([grad(net,row) for row in support])
    labels=np.array([row[2][:-1] if domain=='Aigle' else row[2] for row in support])
    signals=[]
    for g in sorted(set(labels)):
        keep=labels!=g;hold=tg[~keep].mean(0)
        direction=np.sign(tg[keep].mean(0))-np.sign(sg[keep].mean(0))
        signals.append(float(np.dot(hold,direction)/(abs(hold).sum()+1e-12)))
    return float(np.mean(signals))
def main():
    _,cp,cq,extra=r.data();ap,aq,aa=aigle();tp,tq,tt=tree();es,eq=esar()
    audit([sum(cp,[])+cq,aa,es+eq,tt])
    out=ROOT/'generalization';out.mkdir(exist_ok=True)
    for domain,panels,q in [('CrackTree',tp,tq),('CFD',cp,cq),('Aigle',ap,aq)]:
        centers=[thin(row[1]) for row in q]
        for arch,constructor,folder in [('dilated',r.sm.model,CK),('unet',SmallUNet,ROOT/'unet'/'checkpoints')]:
            for seed in SEEDS:
                assert (folder/f'{seed}-curve.json').exists()
                for stage in ('early','mature'):
                    base=constructor().to(r.device);base.load_state_dict(torch.load(folder/f'{seed}-{stage}.pt'));base.eval()
                    old=(arch=='dilated' and domain!='CrackTree')
                    base_scores=None
                    for p,s in enumerate(panels):
                        path=out/f'{domain}-{arch}-{seed}-{stage}-{p}.json'
                        if path.exists():continue
                        result=dict(signal=signal(base,s,extra[p],domain))
                        if old:
                            data=json.loads((ROOT/'measurements'/f'{domain}-{seed}-{stage}-{p}.json').read_text())
                            result.update({k:data[k] for k in ('frozen','source','target')})
                        else:
                            for policy in ('frozen','source','target'):
                                net=base if policy=='frozen' else r.adapt(base,extra[p] if policy=='source' else s,seed)
                                if policy=='frozen':
                                    if base_scores is None:base_scores=predict(net,q)
                                    sc=base_scores
                                else:sc=predict(net,q)
                                oracle=threshold(sc,q);op=threshold(predict(net,s),s)
                                result[policy]=dict(oracle=oracle,operating=op,diagnostic=counts(sc,q,centers,oracle),operational=counts(sc,q,centers,op))
                                del sc
                        path.write_text(json.dumps(result));print(path.name,flush=True)
                    del base_scores
if __name__=='__main__': main()
