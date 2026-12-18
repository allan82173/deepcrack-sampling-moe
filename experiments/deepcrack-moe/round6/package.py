import json,zipfile,hashlib
from common import R, E1, REFERENCE
import numpy as np
P=R.parent
folders={k:REFERENCE[k] for k in ('unet','unet4','m4u','m6s')}
folders.update(e1=E1,e4=P/'followup/1201-e4-enc128-w6-uniform',e5=P/'expert_b')
folders.update({k:R/('1201-six-'+k) for k in 'ABC'})
counts={}
for k,folder in folders.items():
    for part in ['val','test']:
        file='hist.npz' if k in REFERENCE or part=='val' else 'test.npz'
        with np.load(folder/file) as h:
            a=h[part][:,:4]
            assert a.max()<2**32 and a.min()>=0
            counts[part+'_'+k]=a.astype(np.uint32)
np.savez_compressed(R/'counts.npz',**counts)
manifest=[]
with zipfile.ZipFile(R/'Team5_DeepCrack_6차_제출.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    def add(path,alias=None):
        path=path.resolve()
        name=alias or str(path.relative_to(P.parent))
        z.write(path,name)
        manifest.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+name)
    add(R/'DeepCrack_6차_연구보고서.html','DeepCrack_6차_연구보고서.html')
    add(R/'README.ko.md','README.md')
    z.writestr('requirements.txt','torch==2.10.0\nnumpy==2.4.6\nPillow==13.0.0\nscipy==1.17.1\nscikit-image==0.26.0\n')
    for name in ['train_moe_v2.py','followup_metrics.py','followup_train.py','analyze_moe_v2.py','train_expert_b.py','expert_b/protocol.md','expert_b/isolation.json','expert_b/results.json']:
        add(P/name)
    for name in ['train.py','manifest.json']:
        add(P.parent/'deepcrack-bottleneck'/name)
    add(E1/'final.pt')
    add(R/'1201-six-C/final.pt')
    for name in ['model.py','predict.py','retrain.py','common.py','loop.py','pairs.py','prepare_cache.py','verify_result.py','decision.json','counts.npz','results.json','protocol.md','inference_cost.json','depth.json','post_lock.json','robust.json','e1_probe.json','e5_probe.json','check_pairs.log','A.log','B.log','C.log','eval.log','test_lock.sha256']:
        add(R/name)
    for k in 'ABC':
        d=folders[k]
        for pat in ('log-*.json','comparison.json','robust.json','test_router.json','done.json'):
            for file in d.glob(pat):add(file)
    for d in ['params','data','grad']:
        for pat in ['*.json','*.csv']:
            for file in (R/d).glob(pat):add(file)
    z.writestr('SHA256SUMS','\n'.join(manifest)+'\n')
