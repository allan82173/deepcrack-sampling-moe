from run import *
src,panels,q,extra=data()
z=zipfile.ZipFile('/tmp/deepcrack-study.zip')
rows=[(image(z,n),image(z,n.replace('_img','_lab').replace('.jpg','.png'))>127,n) for n in json.loads((root/'split.json').read_text())['val']]
qm=np.stack([r[1] for r in q]);results=[]
for seed in [17,29,43]:
    net,t=fit_source(src,seed);s=scores(net,q)
    bg=[];fg=[]
    for row in rows:
        v=scores(net,[row])[0]
        bg.append(v[~row[1]]);fg.append(v[row[1]])
    threshold=float(np.quantile(np.concatenate(bg),.99))
    results.append(dict(seed=seed,patch_t=t,full_t=threshold,source_full_recall=float((np.concatenate(fg)>threshold).mean()),source_full_fpr_patch_t=float((np.concatenate(bg)>t).mean()),external_full_recall=float((s[qm]>threshold).mean()),external_full_fpr=float((s[~qm]>threshold).mean())))
(root/'source_scale.json').write_text(json.dumps(results,indent=1))
