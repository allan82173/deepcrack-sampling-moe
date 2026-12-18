"""Validation only. Keep the learned encoder filters fixed and intervene on their gate."""
import json
import numpy as np
import torch
from followup_metrics import recall
from followup_train import ROOT, Encoder128, v2

torch.set_num_threads(2)
folder = ROOT / '1201-e3-enc128-w6-sample'
m = Encoder128().to('mps')
m.load_state_dict(torch.load(folder / 'final.pt', map_location='mps', weights_only=True))
gate = m.enc[1][-1].gate
outputs = []
record = gate.register_forward_hook(lambda _, args, logits: outputs.append(logits.sigmoid().float().cpu().numpy()))
val = v2.histograms_and_router(m, 'val')[0]
record.remove()
assert np.array_equal(val, np.load(folder / 'hist.npz')['val'])
g = np.concatenate(outputs)
result = dict(avg=float(g.mean()), std=float(g.std()), learned=recall(val.sum(0)).tolist())
for name, q in [('half',0.5), ('mean',result['avg'])]:
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.fill_(float(np.log(q/(1-q))))
    result[name] = recall(v2.histograms_and_router(m, 'val')[0].sum(0)).tolist()
print(result)
(folder / 'validation-gate.json').write_text(json.dumps(result, indent=2))
