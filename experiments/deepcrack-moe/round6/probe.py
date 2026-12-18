"""No training. Spatial feature and expert interventions on the existing validation split."""
import sys, json
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from scipy.ndimage import maximum_filter,uniform_filter
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
import train_moe_v2 as v
from followup_metrics import recall,top
torch.set_num_threads(2)
X,Y,T,C,N=v.load('val',('x','y','thin','centre','near'))
y,t,c,n=[m.astype(bool) for m in [Y,T,C,N]]
k=y & ~t
transition=t & maximum_filter(k,size=(1,7,7))
gray=X.mean(-1).astype('f')
diff=uniform_filter(gray,(1,11,11))-gray
masks={'thin':t,'thick':k,'centre':c,'transition':transition,'thin_only':t&~transition,'weak_thin':t&(diff<10),'strong_thin':t&(diff>=10),'near':n,'far':~y&~n}
def measure(q):
    h=np.array([np.bincount(q[m],minlength=2048) for m in (~y,y,t,c,n)])
    f=top(h[0])
    i=int((f>f[0]*.006).sum())
    p=q>=i
    return dict(recall=recall(h).tolist(),bin=i,rates={a:float(p[m].mean()*100) for a,m in masks.items()},
        fp_near=float((p&n).sum()/(p&~y).sum()),miss_touch=float((t&~p&maximum_filter(p,size=(1,5,5))).sum()/(t&~p).sum()),
        fp_by_picture=(p&~y).sum((1,2)).tolist(),miss_by_picture=(t&~p).sum((1,2)).tolist())
def low(x):
    return F.avg_pool2d(x,3,1,1,count_include_pad=False)
@torch.inference_mode()
def run(tag,folder):
    m=v.HighResMoEUNet().to('mps').eval()
    m.load_state_dict(torch.load(folder/'final.pt',map_location='mps',weights_only=True))
    buf={}
    def add(key,z):
        buf.setdefault(key,[]).append(((z.float().sigmoid()*2047).round().int().cpu().numpy()).astype('uint16'))
    gates=[]
    for start in range(0,len(X),4):
        x=torch.from_numpy(np.array(X[start:start+4],copy=True)).to('mps').permute(0,3,1,2).float()/255
        with torch.autocast('mps',dtype=torch.float16):
            z,za,zb,g,_=m(x,True)
            add('full',z);add('A',za);add('B',zb);add('half',.5*(za+zb))
            gates.append(g[:,1].float().cpu().numpy())
            skips=[]
            for enc in m.enc[:-1]:
                x=enc(x);skips.append(x);x=F.max_pool2d(x,2)
            bridge=m.enc[-1](x)
            for cut in ['skip0','skip1','skip2','skip3','bridge','dec0','dec1','A2','B2','A3','B3']:
                s=[low(a) if cut=='skip'+str(i) else a for i,a in enumerate(skips)]
                h=m.dec0(torch.cat([m.up0(low(bridge) if cut=='bridge' else bridge),s[3]],1))
                h=m.dec1(torch.cat([m.up1(low(h) if cut=='dec0' else h),s[2]],1))
                inputs=m.expert_inputs(low(h) if cut=='dec1' else h,s[1])
                feats=[]; logits=[]
                for name,e,h in zip('AB',m.experts,inputs):
                    h=e['dec2'](h)
                    h=e['dec3'](torch.cat([e['up3'](low(h) if cut==name+'2' else h),s[0]],1))
                    if cut==name+'3': h=low(h)
                    feats.append(h);logits.append(e['out'](h)[:,0])
                gate=m.router(torch.cat([s[0],*feats],1)).softmax(1)
                add(cut,gate[:,0]*logits[0]+gate[:,1]*logits[1])
    scores={nm:np.concatenate(a) for nm,a in buf.items()}
    gate=np.concatenate(gates)
    stats={a:measure(q) for a,q in scores.items()}
    abst=stats['full']['bin']
    assert np.allclose(stats['full']['recall'],recall(np.load(folder/'hist.npz')['val'].sum(0)),atol=.01)
    pa,pb=[scores[a]>=stats[a]['bin'] for a in 'AB']
    miss=t&(scores['full']<abst)
    stats['diagnosis']=dict(missed=int(miss.sum()),also_missed_both=float((miss&~pa&~pb).sum()/miss.sum()),
      gate_mean={a:float(gate[x].mean()) for a,x in {**masks,'thin_hit':t&~miss,'thin_miss':miss}.items()},
      thin_A_only=int((pa&~pb&t).sum()),thin_B_only=int((pb&~pa&t).sum()),thin_both_miss=int((~pa&~pb&t).sum()),thin_both_hit=int((pa&pb&t).sum()))
    print(tag,stats['diagnosis'])
    for a in scores: print(a,np.round(stats[a]['recall'],3),round(stats[a]['fp_near'],3))
    np.savez_compressed(R/f'{tag}_val.npz',score=scores['full'],gate=gate.astype('float16'))
    (R/f'{tag}_probe.json').write_text(json.dumps(stats,indent=1))
for tag,folder in [('e1',R.parent/'followup/1201-e1-w6-uniform'),('e5',R.parent/'expert_b')]:
    run(tag,folder)
