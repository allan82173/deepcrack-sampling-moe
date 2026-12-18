"""CPU-only E1/E5 checkpoint forensics. Run with the DeepCrack venv, python -B audit.py."""
import csv
import json
import sys
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT))
from train_moe_v2 import HighResMoEUNet, load, BINS
from analyze_moe_v2 import at_fpr

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(1201)
model = HighResMoEUNet(16).eval()
initial = {k:v.detach().clone() for k,v in model.state_dict().items()}
paths = {'e1':ROOT/'followup/1201-e1-w6-uniform/final.pt','e5':ROOT/'expert_b/final.pt'}
state = {k:torch.load(path,map_location='cpu',weights_only=True) for k,path in paths.items()}
names = list(dict(model.named_parameters()))
modules = dict(model.named_modules())
assert all(s.keys()==initial.keys() for s in state.values())
assert all(int(v)==8100 for s in state.values() for k,v in s.items() if k.endswith('num_batches_tracked'))
groups = {'encoder':['enc.'],'shared_decoder':['up0.','up1.','up2.','dec0.','dec1.'],
          'expert_A':['experts.0.'],'expert_B':['experts.1.'],'router':['router.']}
stages = [f'enc.{j}' for j in range(5)] + ['up0','dec0','up1','dec1','up2'] + [
          f'experts.{j}.{block}' for j in (0,1) for block in ('dec2','up3','dec3','out')] + ['router']
def ratio(n,d):
    return float(n/d) if float(d)>0 else None

def stats(keys):
    w,a,b=[torch.cat([s[k].flatten() for k in keys]).double() for s in (initial,state['e1'],state['e5'])]
    da,db=a-w,b-w
    n1,n5,drift=da.norm(),db.norm(),(b-a).norm()
    return dict(n=w.numel(),init_l2=float(w.norm()),delta1_l2=float(n1),delta5_l2=float(n5),drift_l2=float(drift),
                change1_over_init=ratio(n1,w.norm()),change5_over_init=ratio(n5,w.norm()),
                drift_over_e1_move=ratio(drift,n1),move_cosine=ratio(da@db,n1*n5),
                e1_e5_cosine=ratio(a@b,a.norm()*b.norm()),drift_rms=float(drift/w.numel()**.5))

summary={'seed':1201,'torch':str(torch.__version__),'checkpoint_sha256':{k:hashlib.sha256(f.read_bytes()).hexdigest() for k,f in paths.items()},
         'total':stats(names),'parts':{},'stages':{}}
for group,prefixes in groups.items():
    summary['parts'][group]=stats([n for n in names if n.startswith(tuple(prefixes))])
for group in stages:
    summary['stages'][group]=stats([n for n in names if n.startswith(group+'.')])
assert sum(v['n'] for v in summary['parts'].values())==sum(v['n'] for v in summary['stages'].values())==summary['total']['n']
rows=[]
for k in names:
    layer, typ=k.rsplit('.',1)
    dim=int(isinstance(modules[layer],nn.ConvTranspose2d) and typ=='weight')
    a,b=[s[k].double().movedim(dim,0).reshape(s[k].shape[dim],-1) for s in state.values()]
    diff=b-a
    ch=diff.norm(dim=1)
    z=(diff.abs().max(dim=1).values)
    loc=np.unravel_index(int((state['e5'][k]-state['e1'][k]).abs().argmax()),state['e1'][k].shape)
    rows.append(dict(tensor=k,shape='x'.join(str(c) for c in state['e1'][k].shape),**stats([k]),
                     out_axis=dim,median_channel_l2=float(ch.median()),p95_channel_l2=float(ch.quantile(.95)),
                     max_channel_l2=float(ch.max()),channel=int(ch.argmax()),max_abs_drift=float(z.max()),
                     argmax_abs=' '.join(str(j) for j in loc),e1_at_max=float(state['e1'][k][loc]),e5_at_max=float(state['e5'][k][loc])))
def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
write_csv('tensors.csv',rows)
summary['relative_conv_outliers']=sorted([dict(tensor=r['tensor'],ratio=r['drift_over_e1_move'],channel=r['channel']) for r in rows if r['shape'].count('x')==3],
                                            key=lambda r:r['ratio'],reverse=True)[:6]
summary['head_weights']={}
for j in range(2):
    k=f'experts.{j}.out.weight'
    x,y=[s[k].flatten().double() for s in state.values()]
    z=(x-y).square()
    summary['head_weights'][k]=dict(e1=x.tolist(),e5=y.tolist(),max_change_channel=int(z.argmax()),
                                    top_share_of_squared_drift=float(z.max()/z.sum()),positive_e1=int((x>0).sum()),positive_e5=int((y>0).sum()))
print('params',summary['parts'],'heads',summary['head_weights'],flush=True)

# Compare pre-normalization channel means & SD pooled over 48 fixed clean crops and 30 full validation images.
bn_channels=[]
heads=[]
train_x,=load('train',('x',))
val_x,val_y,val_t,centre=load('val',('x','y','thin','centre'))
r=np.random.default_rng(1201)
train_ids=8*r.choice(len(train_x)//8,48,replace=False)+r.integers(0,8,48)
summary['probe']={'train_ids':train_ids.tolist(),'val_n':len(val_x),'precision':'CPU FP32, eval, inference only',
                  'metrics':'thin,thick,thin centre recall % at 0.6% background FPR, local 2048 bins; swaps change only out logits, leave gates as computed',
                  'bn':'sampled train crops vs full validation, clean eval inputs, pooled means and population SD; train/validation inputs differ in context'}
summary['bn']={}
summary['val_interventions']={}
@torch.inference_mode()
def probe(tag,alt):
    model.load_state_dict(state[tag])
    bn={k:v for k,v in modules.items() if isinstance(v,nn.BatchNorm2d)}
    cache={}
    moments={}
    def collect(name):
        def observe(_,args):
            v,m=torch.var_mean(args[0],(0,2,3),correction=0)
            cache[name].append(torch.stack([m,v+m.square()]).double())
        return observe
    def hold(key):
        def save(_,args):
            held[key]=args[0]
        return save
    handles=[m.register_forward_pre_hook(collect(k)) for k,m in bn.items()]
    hists={};held={}
    contrib=np.zeros((2,16,3));positive=np.zeros_like(contrib);npx=np.zeros(3)
    for part,data in [('train',train_x[train_ids]),('val',val_x)]:
        if part=='val':
            handles.extend([model.experts[j]['out'].register_forward_pre_hook(hold(j)) for j in range(2)])
        cache={k:[] for k in bn}
        for i in range(0,len(data),2):
            sl=slice(i,i+2)
            x=torch.from_numpy(np.array(data[sl],copy=True)).permute(0,3,1,2).contiguous().float()/255
            fused,za,zb,g,_=model(x,return_aux=True)
            if part!='val':
                continue
            y=val_y[sl].astype(bool);thin=val_t[sl].astype(bool);thick=y&~thin
            masks=[~y,thin,thick,centre[sl].astype(bool)]
            mask=torch.from_numpy(np.stack(masks[:3]).reshape(3,-1)).float()
            npx[:]+=mask.sum(1).numpy()
            maps={'reference':fused}
            for j,tab in enumerate(['A','B']):
                weight=f'experts.{j}.out.weight'; bias=f'experts.{j}.out.bias'
                phi=held[j]
                values=phi.permute(1,0,2,3).reshape(16,-1)
                positive[j]+=((values>0).float() @ mask.T).numpy()
                contrib[j]+=((values @ mask.T)*state[tag][weight].reshape(-1,1)).numpy()
                dw=(state[alt][weight]-state[tag][weight]).reshape(-1)
                db=state[alt][bias]-state[tag][bias]
                delta=(phi*dw[None,:,None,None]).sum(1)+db
                maps['swap_'+tab+'_out']=fused+g[:,j]*delta
                if j==1:
                    c=int(dw.abs().argmax())
                    maps['swap_B_out_ch'+str(c)]=fused+g[:,j]*phi[:,c]*dw[c]
            for key,v in maps.items():
                q=(v.sigmoid()*(BINS-1)).round().int().numpy()
                hist=np.stack([np.bincount(q[mk],minlength=BINS) for mk in masks])
                hists[key]=hists.get(key,0)+hist
        moments[part]={}
        for k in bn:
            avg,var2=torch.stack(cache[k]).mean(0)
            moments[part][k]=(avg,(var2-avg.square()).clamp_min(0).sqrt())
    for h in handles:h.remove()
    ref=np.load(paths[tag].parent/'hist.npz')['val'].sum(0)
    reference=[float(at_fpr(ref[0],p,.006)) for p in (ref[2],ref[1]-ref[2],ref[3])]
    summary['val_interventions'][tag]={'saved_mps_fp16':reference}
    for key,hist in hists.items():
        summary['val_interventions'][tag][key]=[float(at_fpr(hist[0],p,.006)) for p in hist[1:]]
    for j in range(2):
        for c in range(16):
            row={'model':tag,'expert':'AB'[j],'channel':c,'weight':float(state[tag][f'experts.{j}.out.weight'].flatten()[c])}
            for l,label in enumerate(('bg','thin','thick')):
                row[label+'_relu_fraction']=positive[j,c,l]/npx[l]
                row[label+'_mean_logit']=contrib[j,c,l]/npx[l]
            heads.append(row)
    for k,mod in bn.items():
        mu=mod.running_mean.double()
        sd=(mod.running_var.double()+mod.eps).sqrt()
        trm,trs=moments['train'][k]; vam,vas=moments['val'][k]
        for ch in range(len(sd)):
            bn_channels.append(dict(model=tag,layer=k,ch=ch,running_mean=float(mu[ch]),running_sd=float(sd[ch]),
                                    train_mean_z=float((trm[ch]-mu[ch])/sd[ch]),val_mean_z=float((vam[ch]-mu[ch])/sd[ch]),
                                    val_train_shift_z=float((vam[ch]-trm[ch])/sd[ch]),train_sd_ratio=float(trs[ch]/sd[ch]),val_sd_ratio=float(vas[ch]/sd[ch])))
    records=[v for v in bn_channels if v['model']==tag]
    def stat(k):
        vals=np.array([abs(z[k]) for z in records])
        return {'median':float(np.median(vals)),'p95':float(np.quantile(vals,.95)),'max':float(vals.max()),'max_ch':records[vals.argmax()]['ch'],'max_layer':records[vals.argmax()]['layer']}
    summary['bn'][tag]={k:stat(k) for k in ['train_mean_z','val_mean_z','val_train_shift_z']}
    print(tag,summary['val_interventions'][tag],summary['bn'][tag],flush=True)
probe('e1','e5')
probe('e5','e1')
write_csv('bn_channels.csv',bn_channels)
write_csv('head_channels.csv',heads)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
