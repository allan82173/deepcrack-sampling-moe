from acquire import *
def full_features(x,models):
    ys=np.arange(15,x.shape[0]-15,4);xs=np.arange(15,x.shape[1]-15,4)
    def pixels(a,b):return x[np.ix_(ys+a,xs+b)].astype('float32')
    c=pixels(0,0);gx=abs(pixels(0,1)-c);gy=abs(pixels(1,0)-c)
    ridge=np.maximum.reduce([np.minimum(pixels(a,b),pixels(-a,-b))-c for a,b in ((2,0),(0,2),(2,2),(2,-2))])
    appearance=[np.mean(c,dtype=float),np.std(c,dtype=float),np.quantile(c,.1),np.quantile(c,.9),np.mean(gx,dtype=float),np.mean(gy,dtype=float),np.quantile(ridge,.9),np.quantile(ridge,.99)]
    with torch.inference_mode():
        t=torch.from_numpy(x.copy())[None,None].to(r.device).float()/255
        scores=[model(t)[0,0,15:x.shape[0]-15:4,15:x.shape[1]-15:4].cpu().numpy() for model in models]
    ranks=[rankdata(s.ravel())/ridge.size for s in scores]
    focus=(ridge.ravel()>=np.quantile(ridge,.90))&(np.maximum(*ranks)>=.95)
    return [float(z) for z in appearance],float(abs(ranks[0]-ranks[1])[focus].mean()) if focus.any() else 0.
def select(name):
    data=Dataset(name)
    mf=json.loads((ROOT/f'{name}-manifest.json').read_text());models=[net(a,17) for a in ['CNN','UNet']]
    panels=[]
    for p in mf['panels']:
        ids=p['ids'];items=[full_features(data.image(k),models) for k in ids]
        xx=np.array([v[0] for v in items]);u=np.array([v[1] for v in items]);med,groups=clusters(xx)
        chosen=sorted(ids[np.flatnonzero(groups==g)[np.argmax(u[groups==g])]] for g in range(5))
        panels.append(dict(chosen=chosen,feature=xx.tolist(),disagreement=u.tolist(),groups=groups.tolist()))
    save(ROOT/f'{name}-whole-selection.json',panels)
if __name__=='__main__':
    for domain in DOMAINS:select(domain)
