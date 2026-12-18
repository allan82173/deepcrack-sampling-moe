import json,time,torch,numpy as np
from common import R,E1,v,REFERENCE
from followup_metrics import UNet
from followup_train import profile
from model import CrackMoE
torch.set_num_threads(2)
winner=json.loads((R/'decision.json').read_text())['primary']
paths={'unet':(UNet,REFERENCE['unet']),'e1':(v.HighResMoEUNet,E1),winner:(CrackMoE,R/('1201-six-'+winner))}
models={};report={}
for k,(cls,p) in paths.items():
    m=cls().to('mps').eval()
    m.load_state_dict(torch.load(p/'final.pt',map_location='mps',weights_only=True))
    models[k]=m
    params,macs=profile(cls)
    report[k]=dict(params=params,macs=macs,ms=[])
x,=v.load('val',('x',))
tiles=torch.from_numpy(np.array(x[:10],copy=True)).to('mps').permute(0,3,1,2).float()/255
@torch.inference_mode()
def bench(m):
    torch.mps.synchronize()
    start=time.perf_counter()
    with torch.autocast('mps',dtype=torch.float16):
        for i in range(10):
            z=m(tiles[i:i+1])
    torch.mps.synchronize()
    return 100*(time.perf_counter()-start)
for m in models.values():bench(m)
keys=list(models)
for i in range(6):
    j=i%3
    for k in keys[j:]+keys[:j]:
        report[k]['ms'].append(bench(models[k]))
for k in models: report[k]['median_ms']=float(np.median(report[k]['ms']))
print(report)
v.dump(R/'inference_cost.json',report)
