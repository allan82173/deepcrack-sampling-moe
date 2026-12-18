import hashlib,csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def analyze(name,seed,whole=False):
    mf=json.loads((ROOT/f'{name}-manifest.json').read_text())
    arms=['joint','whole_joint'] if whole else ['joint','coverage','uncertainty','frozen']
    offset=len(arms);policies=arms+[f'random{i:02d}' for i in range(16)]
    folder=f'full-{seed}' if whole else f'results-{seed}'
    groups=np.unique([g for _,g in mf['query']],return_inverse=True)[1]
    records=[[[json.loads((ROOT/folder/f'{name}-{p}-{a}-{m}.json').read_text())
            for m in policies] for a in ['CNN','UNet']] for p in range(4)]
    def data(mode):return np.array([[[v.get("diagnostic_at_1pct",v[mode]) if mode=="diagnostic" else v[mode] for v in models] for models in arches] for arches in records])
    mat=data('diagnostic');op=data('operational')
    assert np.all(mat[:,:,:,:,1]==mat[0,0,0,:,1]); assert np.all(mat[:,:,:,:,3]==mat[0,0,0,:,3])
    den=mat[0,0,0,:,1]; counts=mat[:,:,:,:,0]
    rate=100*counts.sum(-1)/den.sum();rand=rate[:,:,offset:]
    bygroup=np.stack([counts[:,:,:,groups==g].sum(-1) for g in np.unique(groups)],-1)
    denom=np.array([den[groups==g].sum() for g in np.unique(groups)])
    rng=np.random.default_rng(634);ci_samples=[]
    for _ in range(4000):
        group_draw=rng.integers(0,len(denom),len(denom))
        group_weights=np.bincount(group_draw,minlength=len(denom))
        if denom@group_weights==0: continue
        metrics=(bygroup@group_weights)*100/(denom@group_weights)
        pool_draw=rng.integers(0,4,4);ref=[]
        for p in pool_draw:
            panels=rng.integers(offset,offset+16,16)
            ref.append(metrics[p,:2,:][:,panels].mean())
        ci_samples.append(metrics[pool_draw,:,:offset].mean((0,1))-np.mean(ref))
    cis=np.quantile(ci_samples,[.025,.975],axis=0)
    out={}
    def aux(m,idx):
        v=op.sum(3)
        a=100*v[:,:,:,idx]/v[:,:,:,idx+1]
        return (a[:,:,offset:] if m=='random' else a[:,:,policies.index(m)]).mean()
    for j,m in enumerate(arms+['random']):
        if m=='random':
            out[m]=dict(thin=rand.mean(),p10_p90=np.quantile(rand,[.1,.9]).tolist(),op_thin=aux(m,0),op_fpr=aux(m,4))
            continue
        eff=rate[:,:,j]-rand.mean(-1)
        out[m]=dict(thin=rate[:,:,j].mean(),gain=eff.mean(),ci=cis[:,j].tolist(),pools=eff.mean(1).tolist(),
                    learners=eff.mean(0).tolist(),win=(rate[:,:,j,None]>rand).mean(),
                    op_thin=aux(m,0),op_fpr=aux(m,4))
    out['whole_mask_recall']={m:float((100*mat.sum(3)[:,:,:,2]/mat.sum(3)[:,:,:,3])[:,:,j].mean()) for j,m in enumerate(policies)}
    out['whole_mask_recall']['random']=float(np.mean([out['whole_mask_recall'][m] for m in policies[offset:]]))
    out['n_centers']=int(den.sum());out['positive_query_images']=int((den>0).sum());out['valid_bootstraps']=len(ci_samples)
    yields=[]
    for i,p in enumerate(mf['panels']):
        counts=json.loads((ROOT/f'{name}-{i}-yield.json').read_text())
        for m,idx in p['policies'].items():
            total=np.array([counts[k] for k in idx]).sum(0)
            if m not in policies:continue
            n=policies.index(m)
            yields.append(dict(pool=i,method=m,yield_pct=100*total[1]/total[2],thin=rate[i,:,n].mean()))
    metrics=[]
    for i in range(4):
        for a,arch in enumerate(('CNN','UNet')):
            for j,m in enumerate(policies):
                v=op[i,a,j].sum(0)
                metrics.append([name,i,arch,m,rate[i,a,j],100*v[0]/v[1],100*v[4]/v[5]])
    return out,yields,metrics
if __name__=='__main__':
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 29
    whole='--full' in sys.argv; tag=f'full-{seed}' if whole else str(seed)
    out={};ys={};metrics=[]
    for d in ('Edmonton','GAPs'):
        out[d],ys[d],rr=analyze(d,seed,whole);metrics.extend(rr)
    (ROOT/f'summary-{tag}.json').write_text(json.dumps(out,indent=1))
    (ROOT/f'yields-{tag}.json').write_text(json.dumps(ys,indent=1))
    with (ROOT/f'scores-{tag}.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['domain','pool','arch','policy','thin_recall_at_1pct','operational_thin_recall','operational_fpr']);w.writerows(metrics)
