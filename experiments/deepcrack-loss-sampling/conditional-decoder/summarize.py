"""Summarize conditional discrimination and opportunity cost on the very same decision states."""
import json
from pathlib import Path
import numpy as np
from gate import OUT,auc,probability
from reference import SEEDS

def file(p):return json.loads(p.read_text())
models=file(OUT/'model.json');simple=file(OUT/'simple-gate.json')['threshold']
old=file(OUT/'development.json')
for r in old:
    other=[row['cheap']['batch_prior_loss'] for row in old if row['seed']!=r['seed']]
    r['simple_prob']=-r['cheap']['batch_prior_loss'];r['simple_call']=r['cheap']['batch_prior_loss']<np.median(other)
    for typ in models:r[typ+'_prob']=r[typ+'_oof'];r[typ+'_call']=r[typ+'_prob']>=.5

def stat(rows,typ):
    y=np.array([r['y'] for r in rows]);p=np.array([r[typ+'_prob'] for r in rows]);call=np.array([r[typ+'_call'] for r in rows])
    win=y>0
    strat=[];weights=[]
    for block in sorted({(r['seed'],r['epoch']) for r in rows}):
        mask=np.array([(r['seed'],r['epoch'])==block for r in rows]);n=win[mask].sum();w=n*(mask.sum()-n)
        if w:strat.append(auc(y[mask],p[mask]));weights.append(w)
    return dict(n=len(rows),positives=int(win.sum()),auc=auc(y,p),auc_within_epoch=float(np.average(strat,weights=weights)),
                accuracy=float(np.mean(call==win)),accept=int(call.sum()),accepted_wins=int(np.sum(call&win)),rejected_wins=int(np.sum(~call&win)),
                mean_if_always=float(y.mean()),mean_if_gated=float((y*call).mean()),mean_if_oracle=float(np.maximum(y,0).mean()),
                total_gain_vs_always=float(np.sum(y*call-y)),total_gain_vs_random=float(np.sum(y*call)))
def contrast(rows):
    return {k:[float(np.mean([r['rich'][k] for r in rows if (r['y']>0)==v])) for v in (True,False)] for k in rows[0]['rich']}
def byseed(rows):
    return {str(k):dict(comparisons={t:stat(v,t) for t in ('cheap','rich','simple')},difference=contrast(v)) for k,v in [('pooled',rows)]+[(s,[r for r in rows if r['seed']==s]) for s in sorted({r['seed'] for r in rows})]}
def uncertainty(rows):
    # Stratified contiguous within-epoch time blocks. Intervals conditional on the fixed two training seeds.
    groups=[]
    for seed in SEEDS:
        for ep in range(2,6):
            groups.append([[i for i,r in enumerate(rows) if r['seed']==seed and r['epoch']==ep and r['batch']//15==b] for b in range(9)])
    y=np.array([r['y'] for r in rows]);rng=np.random.default_rng(203)
    out={}
    for typ in ('cheap','rich','simple'):
        p=np.array([r[typ+'_prob'] for r in rows]);c=np.array([r[typ+'_call'] for r in rows]);rep=[]
        for _ in range(2500):
            take=[i for bins in groups for j in rng.integers(9,size=9) for i in bins[j]]
            ys=y[take];cs=c[take];rep.append([auc(ys,p[take]),float(np.mean(ys*cs)),float(np.mean(ys*(cs-1)))])
        out[typ]=np.nanquantile(rep,[.025,.975],axis=0).T.tolist()
    return out
def main():
    new=[];usage={};summary={}
    for seed in SEEDS:
        logs=[file(f) for f in sorted((OUT/str(seed)).glob('epoch-*.json'))];assert len(logs)==59
        use={};counts={}
        for arm in ('hard','early','gate','simple'):
            ds=[d for l in logs for d in l['decisions'] if d['arm']==arm]
            use[arm]={'competitive':sum(d['has_alternative'] for d in ds),'invoked':sum(d['invoked'] for d in ds),'changed_slots':sum(l['changed_slots'][arm] for l in logs),
                      'fit_sec':sum(l['fit_seconds'][arm] for l in logs),'selection_sec':sum(l['selection_seconds'][arm] for l in logs),
                      'common_sec':sum(l['common_seconds'] for l in logs)}
        usage[str(seed)]=use
        for log in logs:
            after=log['epoch']>5
            a={k:np.array(v) for k,v in log['selected_ids'].items()}
            assert all(len(set(x))==len(a['hard']) for x in a.values())
            if after:assert all(np.array_equal(x,a['hard']) for x in a.values())
            es=[d for d in log['decisions'] if d['arm']=='early' and d['changed']]
            assert sorted(d['batch'] for d in es)==sorted(d['batch'] for d in log['audits'])
            new.extend(log['audits'])
    for r in new:
        for t in models:r[t+'_prob']=probability(models[t],r[t]);r[t+'_call']=r[t+'_prob']>=.5
        r['simple_prob']=-r['cheap']['batch_prior_loss'];r['simple_call']=r['cheap']['batch_prior_loss']<simple
    summary=dict(development=byseed(old),fresh=byseed(new),fresh_cluster_intervals=uncertainty(new),usage=usage)
    (OUT/'classification.json').write_text(json.dumps(summary,indent=1,allow_nan=False))
    (OUT/'fresh-batches.json').write_text(json.dumps(new,allow_nan=False))
if __name__=='__main__':main()
