from dose import *
first,rest=esar(); all_rows=first+rest
out=ROOT/'esar-rotate';out.mkdir(exist_ok=True)
for panel in (1,2):
    ids=set(range(5*panel,5*panel+5))
    s=[row for j,row in enumerate(all_rows) if j in ids]
    q=[row for j,row in enumerate(all_rows) if j not in ids]
    ms=extend(s,simulate(s),32);centers=[thin(m) for x,m,k in q]
    for seed in SEEDS:
        base=r.sm.model().to(r.device);base.load_state_dict(torch.load(CK/f'{seed}-mature.pt'));base.eval()
        record=dict(support=[k for x,m,k in s],query=[k for x,m,k in q],marks=ms)
        for mode in ('target','bce','rank'):
            net=r.adapt(base,s,seed) if mode=='target' else fit(base,{k:x for x,m,k in s},ms,seed,mode)
            sc=predict(net,q);record[mode]=counts(sc,q,centers,threshold(sc,q))
        (out/f'{panel}-{seed}.json').write_text(json.dumps(record))
        print(panel,seed,flush=True)
