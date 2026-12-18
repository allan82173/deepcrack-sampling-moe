"""Evaluate saved models once, with the original quantization and no model selection on test."""
import argparse
import json
import numpy as np
import torch

from followup_train import ARMS, ROOT, v2, Encoder128
from followup_metrics import measures, recall


def evaluate(part):
    torch.set_num_threads(2)
    for key, (cls, _) in ARMS.items():
        folder = ROOT / ('1201-' + key)
        assert (folder / 'done.json').is_file(), key
        dest = folder / (part + '.npz')
        if dest.exists() and (cls != Encoder128 or 'half' in np.load(dest).files):
            continue
        model = cls().to('mps')
        arrays = {}
        if part == 'test':
            for name, suffix in [('final.pt',''), ('final-ema.pt','_ema')]:
                model.load_state_dict(torch.load(folder / name, map_location='mps', weights_only=True))
                h, a, b, gate = v2.histograms_and_router(model, part)
                arrays[part + suffix] = h
                if not suffix:
                    arrays[part + '_expA'] = a
                    arrays[part + '_expB'] = b
                    (folder / 'test-router.json').write_text(json.dumps(gate, indent=2))
        if (folder / 'matched.pt').exists():
            ck = torch.load(folder / 'matched.pt', map_location='mps', weights_only=True)
            model.load_state_dict(ck['model'])
            arrays['matched'] = v2.histograms_and_router(model, part)[0]
            arrays['step'] = ck['step']
            print(key, part, ck['step'], recall(arrays['matched'].sum(0)))
        if cls == Encoder128:
            for name, source in [('half','final.pt'), ('matched_half','matched.pt')]:
                weights = torch.load(folder / source, map_location='mps', weights_only=True)
                model.load_state_dict(weights['model'] if name == 'matched_half' else weights)
                with torch.no_grad():
                    model.enc[1][-1].gate.weight.zero_()
                    model.enc[1][-1].gate.bias.zero_()
                arrays[name] = v2.histograms_and_router(model, part)[0]
        if arrays:
            np.savez_compressed(dest, **arrays)
    measures(part)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('part', choices=('val', 'test'))
    evaluate(parser.parse_args().part)
