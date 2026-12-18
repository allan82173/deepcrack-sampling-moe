"""Read-only shadow gate: compare pre-weight-update BN running buffers on labelled training photos."""
import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PREVIOUS = BASE / 'early-decoder'
sys.path.insert(0,str(PREVIOUS))
import train as fit
from replay import update, native_loss
import gate

ORIGINAL = (307,919)
NEW = (2027,4051)
PANEL_SIZE = 12


def image_arrays(tile_set, manifest):
    """Restore original train photos by parent ID, checking all cuts and overlaps."""
    coords=[tuple(p) for p in manifest['train_coordinates']]
    assert coords==[(y,x) for y in (0,128) for x in (0,96,192,288)]
    n=len(manifest['files']['train'])
    unique=np.zeros((384,544),bool)
    ids=[]
    for y,x in coords:
        cut=np.s_[y:y+256,x:x+256]
        ids.append((cut,unique[cut].copy()))
        unique[cut]=True
    assert unique.all()
    restored=[]
    for field in tile_set:
        native=np.empty((n,384,544,*field.shape[3:]),dtype=field.dtype)
        for p in range(n):
            for k,(cut,overlap) in enumerate(ids):
                target=native[p][cut]
                tile=field[p*8+k]
                np.testing.assert_array_equal(target[overlap],tile[overlap])
                target[:]=tile
        restored.append(native)
    # RGB and raw manual masks are also checked against the original archive.
    archive=Path('/tmp/deepcrack-study.zip')
    if archive.is_file():
        source_difference=[]
        with ZipFile(archive) as z:
            for i,name in enumerate(manifest['files']['train']):
                mask_path=name.replace('_img/','_lab/').replace('.jpg','.png')
                rgb=np.asarray(Image.open(BytesIO(z.read(name))).convert('RGB'))
                mask=np.asarray(Image.open(BytesIO(z.read(mask_path))).convert('L'))>127
                if mask.shape[0]>mask.shape[1]:
                    rgb,mask=np.rot90(rgb),np.rot90(mask)
                # Pillow/libjpeg builds may decode chroma edges differently.
                # Native panel RGB is taken from the actual cached training tiles verbatim.
                diff=np.abs(restored[0][i].astype(np.int16)-rgb.astype(np.int16))
                source_difference.append([float(diff.mean()),int(diff.max())])
                np.testing.assert_array_equal(restored[1][i],mask)
        error=np.array(source_difference)
        print('native RGB archive-vs-cache largest photo MAE and maximum per-channel error',error.max(axis=0),flush=True)
        assert np.max(error[:,0])<2
    return tuple(restored)


def load_labels(seed,epoch):
    if seed in ORIGINAL:
        rows=json.loads((PREVIOUS/'replay.json').read_text())
        return {r['batch']:(r['loss_gain'][2],r['fixed_bn_gain'])
                for r in rows if r['seed']==seed and r['epoch']==epoch}
    rows=json.loads((ROOT/str(seed)/f'epoch-{epoch:02}.json').read_text())['audits']
    return {r['batch']:(r['y'],None) for r in rows}


def load_added(seed,epoch):
    if seed in ORIGINAL:
        with np.load(PREVIOUS/str(seed)/f'trace-{epoch:02}.npz') as trace:
            return trace['selected_tiles'].copy()
    return np.asarray(json.loads((ROOT/str(seed)/f'epoch-{epoch:02}.json').read_text())['selected_ids']['early'])


@torch.no_grad()
def shadow(m, train, ids, a, panel):
    """Only virtual BN buffers change. Restore every buffer and original mode before returning."""
    buffers={name:buf.clone() for name,buf in m.named_buffers()}
    was_training=m.training
    try:
        m.train()
        x,_=fit.aug(*fit.batch(train,ids),a)
        with torch.autocast('mps',dtype=torch.float16):
            m(x)
        return native_loss(m,panel)
    finally:
        for name,buf in m.named_buffers():
            buf.copy_(buffers[name])
        m.train(was_training)


def run_seed(seed,train,native,ft):
    fit.RUNS=(BASE/'runs') if seed in ORIGINAL else (ROOT/'runs')
    m,o=fit.init(seed,'mps')
    # Fixed photo order per seed/epoch, independent of either policy and of its outcome.
    # A batch-specific exclusion subsequently removes all current candidate and reference origins.
    source_parents=np.arange(len(native[0]))
    rows=[];max_diff=0.
    for epoch in range(2,fit.END+1):
        base,drop,hard,pos,_,refs=fit.prepare(seed,epoch,ft[:,0])
        add=load_added(seed,epoch)
        actual=base.copy();actual[pos]=add
        labels=load_labels(seed,epoch)
        changed=np.flatnonzero((actual.reshape(-1,fit.BS)!=base.reshape(-1,fit.BS)).any(1))
        assert sorted(labels)==changed.tolist()
        panel_order=fit.rng(seed,epoch,64291).permutation(source_parents)
        ag=fit.rng(seed,epoch,77);exclude_refs=np.unique(np.asarray(refs).ravel()//8)
        for b in range(fit.N//fit.BS):
            a=(ag.random()<.5,ag.random()<.5,torch.tensor(
                ag.uniform(-1,1,(fit.BS,1,1,1)).astype('float32')*.5,device='mps'))
            sl=slice(b*fit.BS,(b+1)*fit.BS)
            if b in labels:
                forbidden=np.unique(np.r_[base[sl]//8,actual[sl]//8,drop[pos//fit.BS==b]//8,exclude_refs])
                photos=panel_order[~np.isin(panel_order,forbidden)][:PANEL_SIZE]
                assert len(photos)==PANEL_SIZE and not np.intersect1d(photos,forbidden).size
                panel=tuple(field[photos] for field in native)
                h=shadow(m,train,base[sl],a,panel)
                g=shadow(m,train,actual[sl],a,panel)
                y,frozen=labels[b]
                rows.append(dict(seed=seed,epoch=epoch,batch=b,photos=photos.tolist(),
                                 hard_bn_loss=h,decoder_bn_loss=g,proxy=h-g,
                                 y=y,old_fixed_bn_gain=frozen))
            update(m,o,train,actual[sl],a,(epoch-1)*135+b+1)
        folder=(PREVIOUS if seed in ORIGINAL else ROOT)/str(seed)
        checkpoint=folder/f'early-{epoch:02}.pt'
        if checkpoint.is_file():
            truth=torch.load(checkpoint,map_location='cpu',weights_only=True)
            err=max(float((t.cpu()-truth[n]).abs().max()) for n,t in m.state_dict().items())
            max_diff=max(max_diff,err)
            if err>1.e-5:raise ValueError(f'branch drift for seed {seed}, epoch {epoch}: {err}')
        elif epoch==fit.END:raise FileNotFoundError(checkpoint)
        print(seed,epoch,len(changed),max_diff,flush=True)
    return dict(seed=seed,checkpoint_max_error=max_diff,records=rows)


def summary(rows):
    x=np.array([r['proxy'] for r in rows]);y=np.array([r['y'] for r in rows])
    positives=x>0
    pct=lambda num,den:float(num/den) if den else None
    return dict(n=len(x),true_help=int(np.sum(y>0)),calls=int(positives.sum()),roc_auc=gate.auc(y,x),
                rank_correlation=float(spearmanr(x,y).statistic),accuracy=float(np.mean(positives==(y>0))),
                precision=pct(np.sum((y>0)&positives),positives.sum()),recall=pct(np.sum((y>0)&positives),(y>0).sum()),
                all_decoder_mean_gain=float(y.mean()),shadow_mean_gain=float((positives*y).mean()),
                shadow_minus_always_gain=float((positives*y-y).mean()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',choices=(*ORIGINAL,*NEW),default=[*ORIGINAL,*NEW])
    args=parser.parse_args()
    assert torch.backends.mps.is_available()
    train=fit.data('train');features=np.load(fit.CACHE/'features.npy')
    mfest=json.loads((BASE/'manifest.json').read_text())
    native=image_arrays(train,mfest)
    for seed in args.seeds:
        result=run_seed(seed,train,native,features)
        (ROOT/f'bn-preview-{seed}.json').write_text(json.dumps(result,allow_nan=False))
    tables={}
    for seed in (*ORIGINAL,*NEW):
        f=ROOT/f'bn-preview-{seed}.json'
        if f.exists():tables[seed]=json.loads(f.read_text())['records']
    output={str(s):summary(v) for s,v in tables.items()}
    for label,group in [('old',ORIGINAL),('new',NEW)]:
        if all(s in tables for s in group):output[label]=summary([r for s in group for r in tables[s]])
    (ROOT/'bn-preview-summary.json').write_text(json.dumps(output,indent=2,allow_nan=False))
