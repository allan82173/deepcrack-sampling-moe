"""Run with python study.py POLICY SEED [--test]. ZIP path via DEEPCRACK_ZIP."""
import argparse, collections, hashlib, io, json, os, re, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import torch
from torch import nn

root = Path(__file__).resolve().parent
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.set_num_threads(3)
def group(name):
    return re.sub(r'-\d+$', '', Path(name).stem)
def score(x, mask):
    ring = nd.binary_dilation(mask, iterations=3) & ~mask
    if mask.sum() < 5 or not ring.any():
        return np.nan
    return abs(float(np.mean(x[ring])) - float(np.mean(x[mask])))

def prepare(test):
    archive = Path(os.getenv('DEEPCRACK_ZIP','/tmp/deepcrack-study.zip'))
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == 'ec3fc2bee3b71c2cc3c74739cbc51c97b77f78193d08ce3dda0e16d7d41bf585'
    z = zipfile.ZipFile(archive)
    names = {s: sorted(n for n in z.namelist() if n.startswith(s+'_img/') and n.endswith('.jpg')) for s in ['train','test']}
    tg = {group(n) for n in names['test']}
    groups = sorted({group(n) for n in names['train']} - tg)
    np.random.default_rng(123).shuffle(groups)
    val = set(groups[:round(.2*len(groups))])
    parts = {'train':[n for n in names['train'] if group(n) not in tg|val],
             'val':[n for n in names['train'] if group(n) in val], 'test':names['test']}
    (root/'split.json').write_text(json.dumps(parts,indent=1))
    result={}
    for part,files in parts.items():
        if part=='test' and not test: continue
        data=[]
        for name in files:
            rng=np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8],16))
            x=np.array(Image.open(io.BytesIO(z.read(name))).convert('L'))
            m=np.array(Image.open(io.BytesIO(z.read(name.replace('_img/','_lab/').replace('.jpg','.png')))).convert('L'))>127
            h,w=x.shape
            if part=='train':
                coords=[(rng.integers(h-95),rng.integers(w-95)) for _ in range(2)]
                points=np.argwhere(m)
                if len(points):
                    for i in rng.choice(len(points),2):
                        y,c=points[i]
                        coords.append((np.clip(y-48,0,h-96),np.clip(c-48,0,w-96)))
            else:
                coords=[(int(y),int(c)) for y in np.linspace(0,h-96,3) for c in np.linspace(0,w-96,4)]
            for y,c in coords:
                a=x[y:y+96,c:c+96].copy()
                mask=m[y:y+96,c:c+96].copy()
                sig=float(rng.choice([0.8,1.6,2.4]))
                aug=nd.gaussian_filter(a.astype('f'),sig).round().astype('uint8') if part=='train' else a
                s=score(a,mask)
                t=score(aug,mask) if part=='train' else s
                distance=nd.distance_transform_edt(mask)
                thin=mask & (distance<=1.5) & (distance==nd.maximum_filter(distance,size=3))
                data.append((a,aug,mask,s,t,sig,thin,group(name)))
        result[part]=data
    return result

def model():
    layers=[]
    for i,(d,w) in enumerate([(1,12),(2,16),(4,16),(1,8)]):
        layers.extend([nn.Conv2d(1 if not i else prev,w,3,padding=d,dilation=d),nn.ReLU()])
        prev=w
    return nn.Sequential(*layers,nn.Conv2d(8,1,1))

def run(policy,seed,test):
    start=time.time()
    D=prepare(test)
    tr=D['train']
    def items(rows,i):return np.array([r[i] for r in rows])
    s,t,sig=[items(tr,i) for i in (3,4,5)]
    ok=np.flatnonzero(np.isfinite(s))
    cutoff=float(np.quantile(s[ok],1/3))
    eligible=ok[np.random.default_rng(2026).permutation(len(ok))[:len(ok)//2]]
    k=len(eligible)//3
    ratio=t/(s+1.)
    rel=eligible[np.argsort(ratio[eligible],kind='stable')[:k]]
    if policy=='absolute': reject=eligible[np.argsort(t[eligible],kind='stable')[:k]]
    elif policy=='relative': reject=rel
    elif policy=='matched':
        rng=np.random.default_rng(11)
        reject=np.concatenate([rng.choice(eligible[sig[eligible]==v],(sig[rel]==v).sum(),replace=False) for v in np.unique(sig)])
    elif policy=='clean':reject=eligible
    else:reject=[]
    active=set(eligible)-set(reject)
    weak=eligible[s[eligible]<=cutoff]
    torch.manual_seed(seed)
    net=model().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    inp=torch.from_numpy(np.stack([r[1 if i in active else 0] for i,r in enumerate(tr)])[:,None]).to(device).float()/255
    mask=torch.from_numpy(items(tr,2)[:,None]).to(device).float()
    lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.,device=device))
    rng=np.random.default_rng(seed)
    losses=[]
    for epoch in range(8):
        vals=[]
        for ids in np.array_split(rng.permutation(len(tr)),int(np.ceil(len(tr)/24))):
            opt.zero_grad()
            loss=lossfn(net(inp[ids]),mask[ids]);loss.backward();opt.step()
            vals.append(loss.detach())
        losses.append(float(torch.stack(vals).mean().cpu()))
    out=dict(policy=policy,seed=seed,device=device,train_patches=len(tr),eligible=len(eligible),reverted=len(reject),weak_candidates=len(weak),weak_reverted=len(set(reject)&set(weak)),cutoff=cutoff,loss=losses,parameters=sum(p.numel() for p in net.parameters()))
    net.eval()
    for part in ['val','test'] if test else ['val']:
        rows=D[part]; mask=items(rows,2); weakmask=mask & (items(rows,3)<=cutoff)[:,None,None]
        with torch.no_grad():
            scores=np.concatenate([net(torch.from_numpy(items(rows[i:i+32],0)[:,None]).to(device).float()/255).cpu().numpy()[:,0] for i in range(0,len(rows),32)])
        if part=='val': threshold=float(np.quantile(scores[~mask],.99))
        pred=scores>threshold
        thin=items(rows,6)
        def counts(sel):return int((pred&sel).sum()),int(sel.sum())
        tp,positive=counts(mask);fp,negative=counts(~mask)
        wt,wp=counts(weakmask);tt,tn=counts(thin)
        out[part]=dict(threshold=threshold,recall=tp/positive,iou=tp/(positive+fp),fpr=fp/negative,weak_recall=wt/wp,thin_recall=tt/tn,weak_pixels=wp,thin_points=tn)
        if part=='test':
            per=collections.defaultdict(lambda:np.zeros(2,dtype=int))
            for j,r in enumerate(rows): per[r[7]] += [(pred[j]&weakmask[j]).sum(),weakmask[j].sum()]
            out['weak_by_group']={g:v.tolist() for g,v in per.items()}
    out['seconds']=round(time.time()-start,2)
    name=f'{policy}-{seed}'+('-test' if test else '')
    (root/'results').mkdir(exist_ok=True)
    (root/'results'/f'{name}.json').write_text(json.dumps(out,indent=2))
    print(name,out['val'],out.get('test',''),out['seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('policy',choices=['clean','all','absolute','relative','matched']);p.add_argument('seed',type=int);p.add_argument('--test',action='store_true')
    args=p.parse_args();run(args.policy,args.seed,args.test)
