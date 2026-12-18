import sys,json
from pathlib import Path
import numpy as np,torch
from scipy.ndimage import uniform_filter, maximum_filter
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
import train_moe_v2 as v
from followup_metrics import recall
torch.set_num_threads(2)
X,Y,T,C,N=v.load('val',('x','y','thin','centre','near'))
y,t,c,n=[m.astype(bool) for m in [Y,T,C,N]]
names=json.load(open(R.parents[1]/'deepcrack-bottleneck/manifest.json'))['files']['val']
m=v.HighResMoEUNet().to('mps').eval()
m.load_state_dict(torch.load(R.parent/'followup/1201-e1-w6-uniform/final.pt',map_location='mps',weights_only=True))
def hist(q):
    return np.array([[np.bincount(a[mask],minlength=2048) for mask in grp] for a,grp in zip(q,zip(~y,y,t,c,n))])
def metrics(h):
    full=h.sum(0)
    leave=recall(full-h)
    return {'fpr06':recall(full).tolist(),'loo_med':np.median(leave,0).tolist(),'without_11168':leave[names.index('train_img/11168.jpg')].tolist(),'max_influence':names[int(np.argmax(abs(leave[:,0]-recall(full)[0])))]}
@torch.inference_mode()
def run():
    stats={};pred=[]
    for k in range(4):
        scores=[]
        for i in range(0,len(X),4):
            x=torch.from_numpy(np.array(X[i:i+4],copy=True)).to('mps').permute(0,3,1,2).float()/255
            with torch.autocast('mps',dtype=torch.float16):
                z=m(torch.rot90(x,k,(-2,-1))).float()
            scores.append(torch.rot90(z,-k,(-2,-1)).cpu().numpy())
        z=np.concatenate(scores)
        pred.append(z)
        stats[f'rot{k}']=metrics(hist(np.rint(2047/(1+np.exp(-z))).astype(int)))
    stats['mean4']=metrics(hist(np.rint(2047/(1+np.exp(-np.mean(pred,0)))).astype(int)))
    for tag in ['e1','e5']:
        st=json.loads((R/f'{tag}_probe.json').read_text())
        q=np.load(R/f'{tag}_val.npz')['score'];p=q>=st['full']['bin']
        fn=t & ~p;fp=~y & p
        gray=X.mean(-1).astype('f')
        diff=uniform_filter(gray,(1,11,11))-gray
        region=maximum_filter(y&~t,(1,7,7))
        stats[tag]=dict(base=metrics(hist(q)),n_fp=int(fp.sum()), n_miss=int(fn.sum()),near_pred=int((fn&maximum_filter(p,(1,5,5))).sum()),n_thin=int(t.sum()),
                       weak=int((t&(diff<10)).sum()),weak_miss=int((fn&(diff<10)).sum()),transition=int((t&region).sum()),transition_miss=int((fn&region).sum()),
                       thin_core=int(c.sum()),thin_core_miss=int((fn&c).sum()),n_near_fp=int((fp&n).sum()),top_fp=int(fp.sum((1,2)).max()))
    print(json.dumps(stats,indent=1));(R/'robust.json').write_text(json.dumps(stats,indent=1))
run()
