"""Run one named, predeclared training. No test-set evaluation in this script."""
from common import R, v, E1, score, group, details
from model import CrackMoE
import torch
import json
import numpy as np
import argparse
torch.set_num_threads(2)
parser=argparse.ArgumentParser()
parser.add_argument('arm',choices=['A','B','C'])
args=parser.parse_args()
arm='six-'+args.arm
out=R/('1201-'+arm)
v.ARMS[arm]=dict(v.ARMS['v2-moe-w6-thinsamp4x'],sampler=None)
v.RUNS=R
if args.arm == 'A':
    v.run(1201,arm,60,model_cls=CrackMoE,validation_only=True)
else:
    import loop
    loop.run(1201,arm,60,model_cls=CrackMoE)
m=CrackMoE().to('mps')
m.load_state_dict(torch.load(out/'final.pt',map_location='mps',weights_only=True))
base=np.load(E1/'hist.npz')['val']
with np.load(out/'hist.npz') as f:
    r={k:score(f[k],base) for k in f.files}
q=details(m)
np.save(out/'score_val.npy',q)
r['group']=group(q)
r['base_group']=group(np.load(R/'e1_val.npz')['score'])
with torch.no_grad():
    m.detail.weight.zero_()
r['detail_off']=score(v.histograms_and_router(m,'val')[0],base)
v.dump(out/'comparison.json',r)
print(json.dumps(r,indent=1))
