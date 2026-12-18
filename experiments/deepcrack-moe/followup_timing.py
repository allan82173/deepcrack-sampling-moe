"""Compare the model's forward/backward work on the same cached training inputs. No optimizer steps."""
import json
import time
import numpy as np
import torch
from followup_metrics import REFERENCE, UNet
from followup_train import ARMS, ROOT, v2

torch.set_num_threads(2)
models = {}
paths = {'unet': REFERENCE['unet'], 'm6s': REFERENCE['m6s']}
paths.update({arm.split('-')[0]: ROOT / ('1201-' + arm) for arm in ARMS})
for key, folder in paths.items():
    cls = UNet if key == 'unet' else v2.HighResMoEUNet if key == 'm6s' else ARMS[folder.name[5:]][0]
    m = cls().to('mps')
    m.load_state_dict(torch.load(folder / 'final.pt', weights_only=True, map_location='mps'))
    models[key] = m.train()
x, = v2.load('train', ('x',))
tiles = torch.from_numpy(np.array(x[:16*4], copy=True)).to('mps').permute(0,3,1,2).contiguous().float()/255
batches = tiles.chunk(4)

def timed(model, n):
    torch.mps.synchronize()
    start = time.perf_counter()
    for i in range(n):
        model.zero_grad(set_to_none=True)
        with torch.autocast('mps', dtype=torch.float16):
            z = model(batches[i%4])
        z.float().mean().backward()
    torch.mps.synchronize()
    return (time.perf_counter()-start)*1000/n

for m in models.values():
    timed(m, 5)
times = {key:[] for key in models}
keys = list(models)
for r in range(len(keys)):
    for key in keys[r:]+keys[:r]:
        times[key].append(timed(models[key], 12))
    print(r+1, {k:round(t[-1],1) for k,t in times.items()}, flush=True)
out = {k:dict(median_ms=float(np.median(t)),block_ms=t) for k,t in times.items()}
print({k:v['median_ms'] for k,v in out.items()})
(ROOT/'timing.json').write_text(json.dumps(out, indent=2)+'\n')
