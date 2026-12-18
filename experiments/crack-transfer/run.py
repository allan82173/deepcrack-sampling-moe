"""Source-only training, five-image transfer controls and locked external evaluation."""
import copy, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.io import loadmat
import torch
from torch import nn
import source_model as sm

root=Path(__file__).resolve().parent
device=sm.device
out=root/'runs'
out.mkdir(exist_ok=True)
def image(z,name):
    return np.asarray(Image.open(io.BytesIO(z.read(name))).convert('L'))

def data():
    path=Path('/tmp/crack-cfd.zip')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='f0426d780b4abe72ab04adef26a0d6a66d292ca09ae9bd8b7b026b6609380b9c'
    z=zipfile.ZipFile(path)
    ext=[]
    for mat in sorted(i for i in z.namelist() if '/groundTruth/' in i and i.endswith('.mat')):
        name=mat.replace('/groundTruth/','/image/').replace('.mat','.jpg')
        x=image(z,name)
        g=loadmat(io.BytesIO(z.read(name.replace('/image/','/groundTruth/').replace('.jpg','.mat'))),simplify_cells=True)['groundTruth']['Segmentation']
        assert x.shape==g.shape
        if set(np.unique(g))!={1,2}: continue
        assert (g==2).mean()<.5
        ext.append((x,g==2,Path(name).stem))
    order=np.random.default_rng(20261120).permutation(len(ext))
    panels=[[ext[i] for i in order[j:j+5]] for j in (0,5,10)]
    query=[ext[i] for i in order[15:]]
    assert len(query)==81
    src=sm.prepare(False)
    files=json.loads((root/'split.json').read_text())['train']
    dz=zipfile.ZipFile('/tmp/deepcrack-study.zip')
    hashes=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    assert not ({hashes(x) for x,_,_ in ext}&{hashes(image(dz,n)) for n in files})
    assert len({hashes(x) for x,_,_ in ext})==len(ext)
    names=np.random.default_rng(713).permutation(files)[:15]
    extra=[(image(dz,n),image(dz,n.replace('_img','_lab').replace('.jpg','.png'))>127,n) for n in names]
    (root/'panels.json').write_text(json.dumps(dict(support=[[r[2] for r in p] for p in panels],query=[r[2] for r in query],source_extra=names.tolist()),indent=1))
    return src,panels,query,[extra[i:i+5] for i in (0,5,10)]

def tensor(x):return torch.from_numpy(np.stack(x)[:,None]).to(device).float()
def train(net,x,y,batches,lr):
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=lr)
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.,device=device))
    x=tensor(x)/255;y=tensor(y)
    for ids in batches:
        opt.zero_grad();loss(net(x[ids]),y[ids]).backward();opt.step()
    return net.eval()
def scores(net,rows):
    with torch.no_grad():
        return np.concatenate([net(tensor([r[0] for r in rows[j:j+4]])/255).cpu().numpy()[:,0] for j in range(0,len(rows),4)])
def fit_source(d,seed):
    rows=d['train'];rng=np.random.default_rng(seed);torch.manual_seed(seed)
    batches=[idx for _ in range(8) for idx in np.array_split(rng.permutation(len(rows)),int(np.ceil(len(rows)/24)))]
    net=train(sm.model().to(device),[r[0] for r in rows],[r[2] for r in rows],batches,.002)
    val=d['val'];sv=scores(net,val);vm=np.stack([r[2] for r in val])
    th=float(np.quantile(sv[~vm],.99))
    print('source',seed,'validation recall',float((sv[vm]>th).mean()),flush=True)
    return net,th
def adapt(base,rows,seed,head=False,shift=False):
    rng=np.random.default_rng(seed);xs=[];ys=[]
    for x,m,_ in rows:
        h,w=x.shape;pts=np.argwhere(m)
        for j in range(32):
            if j%2 and len(pts):
                y,c=pts[rng.integers(len(pts))];y=int(np.clip(y-48,0,h-96));c=int(np.clip(c-48,0,w-96))
            else:y,c=rng.integers(h-95),rng.integers(w-95)
            xs.append(x[y:y+96,c:c+96]);ys.append(m[y:y+96,c:c+96])
    if shift:
        ys=[np.roll(mask,(48,48),axis=(0,1)) for mask in ys]
    net=copy.deepcopy(base)
    if head:
        for layer in net[:-1]:layer.requires_grad_(False)
    return train(net,xs,ys,[rng.choice(len(xs),16,replace=False) for _ in range(32)],.0003)
def metrics(scores,mask,thin,threshold):
    pred=scores>threshold
    return np.stack([(pred&mask).sum((1,2)),mask.sum((1,2)),(pred&~mask).sum((1,2)),(~mask).sum((1,2)),(pred&thin).sum((1,2)),thin.sum((1,2))],axis=1)
def main():
    src,panels,q,extra=data()
    qm=np.stack([r[1] for r in q])
    dist=np.stack([nd.distance_transform_edt(m) for m in qm])
    thin=qm&(dist<=1.5)&(dist==nd.maximum_filter(dist,size=(1,3,3)))
    del dist
    for seed in (17,29,43):
        base,source_threshold=fit_source(src,seed)
        orig=scores(base,q)
        for p,support in enumerate(panels):
            support_mask=np.stack([r[1] for r in support])
            for label in ['source','threshold','head','full','extra_source']:
                net=base if label in ('source','threshold') else adapt(base,extra[p] if label=='extra_source' else support,seed,head=label=='head')
                operating=source_threshold if label=='source' else float(np.quantile(scores(net,support)[~support_mask],.99))
                sq=orig if net is base else scores(net,q)
                oracle=float(np.quantile(sq[~qm],.99))
                res=dict(seed=seed,panel=p,policy=label,operating=operating,oracle=oracle,counts=metrics(sq,qm,thin,operating).tolist(),diagnostic=metrics(sq,qm,thin,oracle).tolist())
                (out/f'{seed}-{p}-{label}.json').write_text(json.dumps(res))
            print('completed panel',seed,p,flush=True)
if __name__=='__main__':main()
