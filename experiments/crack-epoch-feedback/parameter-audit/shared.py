"""Shared checkpoint layout and coordinate-level summaries for paired arms."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
from core import ART, create, parts, logits

OUT = HERE / 'data'
OUT.mkdir(exist_ok=True)
CK = STUDY / 'checkpoints'
PAIRS = json.loads((ART / 'confirmation-test.json').read_text())['arms']


def read(path):
    return json.loads(path.read_text())


def checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def run_pair(pair):
    return [read(ART / item['label'] / 'result.json') for item in pair]


def group(name):
    if name.startswith('segformer.encoder.'):
        return 'encoder_' + str(int(name.split('.')[3]) + 1)
    if '.classifier.' in name:
        return 'classifier'
    return 'decoder'


def schema(model):
    return [(n, p.numel(), tuple(p.shape), group(n)) for n,p in model.named_parameters()]


def vector(model, grad=False):
    values = [p.grad if grad else p.detach() for p in model.parameters()]
    return torch.cat([p.reshape(-1) for p in values]).detach().cpu().numpy()


def state_vector(state, layout):
    return np.concatenate([state[n].numpy().reshape(-1) for n, *_ in layout])


def moments(a, b, layout):
    """Return sums over all coordinates, retaining the original tensor boundaries."""
    rows = []
    start = 0
    for _, size, _, _ in layout:
        x, y = a[start:start+size], b[start:start+size]
        # Accumulate in float64, including the difference before squaring.
        diff = x - y
        dot = lambda u, v: np.einsum('i,i->', u, v, dtype=np.float64)
        rows.append([dot(x,x), dot(y,y), dot(x,y), dot(diff,diff)])
        start += size
    assert start == len(a) == len(b)
    return np.array(rows)


def cosine(terms):
    return terms[...,2] / np.maximum(np.sqrt(terms[...,0] * terms[...,1]), 1e-30)
