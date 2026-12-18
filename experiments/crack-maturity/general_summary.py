"""Matched site/architecture effects, seed diagnostics and block conditional intervals."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.stats import spearmanr
root=Path(__file__).resolve().parent
def read(folder,name):return json.loads((root/folder/(name+'.json')).read_text())
def grid(rows,key,mode='diagnostic'):
    return np.array([[r[key][mode] for r in line] for line in rows])
def pct(v,idx=4):
    return 100*v[:,:,:,idx].sum(2)/v[:,:,:,idx+1].sum(2)
def stats(diff,den,groups):
    groups=np.array(groups);unique=np.unique(groups);k=len(unique)
    draws=np.random.default_rng(271858).integers(0,k,(4999,k))
    a=np.array([diff.mean((0,1))[groups==i].sum() for i in unique]);b=np.array([den[groups==i].sum() for i in unique])
    eff=100*diff.sum(2)/den.sum()
    return dict(mean=eff.mean(),ci=np.quantile(100*a[draws].sum(1)/b[draws].sum(1),[.025,.975]).tolist(),
                seeds=eff.mean(1).tolist(),panels=eff.mean(0).tolist(),positive=int((eff>0).sum()))
def compute(with_cost):
    result=[];decisions=[];table=[]
    for d,groups in [('CFD',list(range(81))),('Aigle',np.repeat(np.arange(10),2)),('CrackTree',read('.','tree-panels')['blocks'])]:
        for arch in ('dilated','unet'):
            vals={}; raw={}; gate={};all_records={}
            for stage in ('early','mature'):
                rows=[[read('generalization',f'{d}-{arch}-{s}-{stage}-{p}') for p in range(3)] for s in (17,29,43)]
                signal=np.array([[r['signal'] for r in line] for line in rows])
                A=grid(rows,'target');B=grid(rows,'source');F=grid(rows,'frozen')
                den=A[0,0,:,5]
                for X in (A,B,F):assert np.all(X[:,:,:,5]==den)
                raw[stage]=A[:,:,:,4]-B[:,:,:,4]
                vals[stage]=stats(raw[stage],den,groups)
                gap=pct(A)-pct(B);gated=np.where(signal>0,pct(A),pct(B))
                gate[stage]=dict(rho=float(spearmanr(gap.ravel(),signal.ravel()).statistic),selected=int((signal>0).sum()),actual=int((gap>0).sum()),
                    correct=int(((signal>0)==(gap>0)).sum()),vs_target=float((gated-pct(A)).mean()),vs_source=float((gated-pct(B)).mean()))
                for i,seed in enumerate((17,29,43)):
                    for p in range(3):decisions.append([d,arch,stage,seed,p,signal[i,p],gap[i,p]])
                for tag in ('frozen','source','target'):
                    M=grid(rows,tag);op=grid(rows,tag,'operational')
                    table.append([d,arch,stage,tag,pct(M).mean(),pct(M,0).mean(),pct(op).mean(),pct(op,2).mean()])
                all_records[stage]=(A,B,F)
            vals['interaction']=stats(raw['mature']-raw['early'],den,groups)
            vals['mature_vs_frozen']=stats(all_records['mature'][0][:,:,:,4]-all_records['mature'][2][:,:,:,4],den,groups)
            vals['frozen_maturity']=stats(all_records['mature'][2][:,:,:,4]-all_records['early'][2][:,:,:,4],den,groups)
            record=dict(domain=d,arch=arch,contrasts=vals,gate=gate)
            if with_cost:
                rows=[[read('cost',f'{d}-{arch}-{s}-{p}') for p in range(3)] for s in (17,29,43)]
                T=grid(rows,'target');S=all_records['mature'][1];H=grid(rows,'hist');Z=grid(rows,'shift')
                assert np.array_equal(T,all_records['mature'][0])
                record['cost']={tag:stats(a[:,:,:,4]-b[:,:,:,4],den,groups) for tag,a,b in [('target-hist',T,H),('target-shift',T,Z),('hist-source',H,S)]}
            result.append(record)
    (root/('general-summary.json' if with_cost else 'general-preliminary.json')).write_text(json.dumps(result,indent=1))
    for filename,data,headers in [('general-metrics.csv',table,['domain','arch','stage','method','thin_at_1pct','all_at_1pct','operational_thin','operational_fpr']),('gate.csv',decisions,['domain','arch','stage','seed','panel','signal','actual_target_minus_source'])]:
        with (root/filename).open('w') as f:
            w=csv.writer(f);w.writerow(headers);w.writerows(data)
if __name__=='__main__':
    import sys
    compute('--preliminary' not in sys.argv)
