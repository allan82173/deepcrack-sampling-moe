from full import *
for name in DOMAINS:
    ds=Dataset(name);mf=json.loads((ROOT/f'{name}-manifest.json').read_text());panels=json.loads((ROOT/f'{name}-whole-selection.json').read_text())
    qi=[k for k,_ in mf['query']];qx=[ds.image(k) for k in qi];qm=[ds.mask(k) for k in qi];qc=[thin(m) for m in qm]
    for i,panel in enumerate(panels):
        rows=[(ds.image(k),ds.mask(k),k) for k in panel['chosen']]
        for a in ('CNN','UNet'):
            model=r.adapt(net(a,29),rows,29)
            save(ROOT/'full-29'/f'{name}-{i}-{a}-whole_joint.json',full_eval(model,qx,qm,qc,support_t(model,rows)))
