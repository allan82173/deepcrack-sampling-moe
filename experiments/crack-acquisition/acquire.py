"""This stage reads image pixels only. Mask filenames establish paired ID eligibility."""
from core import *
from scipy.stats import rankdata
from scipy.spatial.distance import cdist
def features(x,models):
    views=windows(x);core=views[:,12:-12,12:-12].astype(float)
    ridge=np.maximum.reduce([np.minimum(np.roll(core,(a,b),axis=(1,2)),np.roll(core,(-a,-b),axis=(1,2)))-core for a,b in ((2,0),(0,2),(2,2),(2,-2))])[:,3:-3,3:-3]
    gx=np.abs(np.diff(core,axis=2));gy=np.abs(np.diff(core,axis=1))
    appearance=[core.mean(),core.std(),np.quantile(core,.1),np.quantile(core,.9),gx.mean(),gy.mean(),np.quantile(ridge,.9),np.quantile(ridge,.99)]
    ranks=[rankdata(logits(m,views)[:,3:-3,3:-3].ravel(),method='average')/ridge.size for m in models]
    focus=(ridge.ravel()>=np.quantile(ridge,.90))&(np.maximum(*ranks)>=.95)
    score=np.abs(ranks[0]-ranks[1])[focus].mean() if focus.any() else 0.
    return appearance,float(score)
def clusters(x):
    x=(x-x.mean(0))/np.maximum(x.std(0),1e-6)
    dist=cdist(x,x);chosen=[int(dist.sum(1).argmin())]
    for _ in range(4):
        nearest=dist[:,chosen].min(1);nearest[chosen]=-1;chosen.append(int(nearest.argmax()))
    # PAM-style within-cluster medoid update; medoids stay in distinct clusters.
    for _ in range(20):
        groups=dist[:,chosen].argmin(1);groups[chosen]=np.arange(5)
        new=[]
        for j in range(5):
            ids=np.flatnonzero(groups==j)
            new.append(int(ids[dist[np.ix_(ids,ids)].sum(1).argmin()]))
        if new==chosen:break
        chosen=new
    groups=dist[:,chosen].argmin(1);groups[chosen]=np.arange(5)
    return chosen,groups
def main():
    models=[net(a,17) for a in ('CNN','UNet')]
    seen=set()
    with zipfile.ZipFile('/tmp/deepcrack-study.zip') as z:
        for k in z.namelist():
            if k.startswith(('train_img/','test_img/')) and k.endswith('.jpg'):
                seen.add(hashlib.sha256(r.image(z,k).tobytes()).hexdigest())
    for name in DOMAINS:
        data=Dataset(name);panels,query=manifest_split(data.ids);out=[]
        digests={}
        for k in sum(panels,[])+[v[0] for v in query]:
            h=hashlib.sha256(data.image(k).tobytes()).hexdigest()
            assert h not in seen,(name,k,'duplicate');seen.add(h);digests[k]=h
        for i,panel in enumerate(panels):
            ids=sorted(panel);items=[features(data.image(k),models) for k in ids]
            xx=np.array([v[0] for v in items]);u=np.array([v[1] for v in items])
            med,groups=clusters(xx);top=np.argsort(-u,kind='stable')[:5]
            joint=[int(np.flatnonzero(groups==g)[np.argmax(u[groups==g])]) for g in range(5)]
            policies={tag:sorted(ids[j] for j in js) for tag,js in [('joint',joint),('coverage',med),('uncertainty',top)]}
            rng=np.random.default_rng(17980+i);sets=set()
            while len(sets)<16:sets.add(tuple(sorted(rng.choice(ids,5,replace=False).tolist())))
            policies.update({f'random{j:02d}':list(v) for j,v in enumerate(sorted(sets))})
            out.append(dict(ids=ids,feature=xx.tolist(),disagreement=u.tolist(),clusters=groups.tolist(),policies=policies))
        save(ROOT/f'{name}-manifest.json',dict(domain=name,archive_sha=sha(DOMAINS[name]),n_paired=len(data.ids),query=query,panels=out,image_sha=digests))
        print(name,len(data.ids),len(query),flush=True)
if __name__=='__main__':main()
