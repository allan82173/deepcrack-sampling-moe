"""Post hoc localization of committee disagreement against actual masks; never consumed by acquisition."""
from acquire import *
def audit(name):
    mf=json.loads((ROOT/f'{name}-manifest.json').read_text());data=Dataset(name)
    models=[net(a,17) for a in ('CNN','UNet')];rows=[]
    for i,panel in enumerate(mf['panels']):
        for idx,key in enumerate(panel['ids']):
            views=windows(data.image(key));mm=windows(data.mask(key))
            core=views[:,12:-12,12:-12].astype(float)
            ridge=np.maximum.reduce([np.minimum(np.roll(core,(a,b),axis=(1,2)),np.roll(core,(-a,-b),axis=(1,2)))-core for a,b in ((2,0),(0,2),(2,2),(2,-2))])[:,3:-3,3:-3]
            ranks=[rankdata(logits(m,views)[:,3:-3,3:-3].ravel())/ridge.size for m in models]
            focus=(ridge.ravel()>=np.quantile(ridge,.90))&(np.maximum(*ranks)>=.95)
            diff=np.abs(ranks[0]-ranks[1])
            if focus.any():assert np.isclose(np.mean(diff[focus]),panel['disagreement'][idx],atol=1e-6)
            match=np.stack([nd.binary_dilation(m,iterations=2)[15:-15,15:-15] for m in mm]).ravel()
            idxs=np.flatnonzero(focus);order=idxs[np.argsort(diff[idxs],kind='stable')]
            cut=max(len(order)//4,1);lo=order[:cut];hi=order[-cut:]
            rows.append(dict(pool=i,id=key,focus_n=int(focus.sum()),high_hits=int(match[hi].sum()),high_n=len(hi),low_hits=int(match[lo].sum()),low_n=len(lo),all_hits=int(match.sum()),all_n=match.size))
    return rows
if __name__=='__main__':
    save(ROOT/'focus-audit.json',{d:audit(d) for d in DOMAINS})
