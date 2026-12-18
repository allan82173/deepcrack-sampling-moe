"""Held-out loss per training tile: each tile is scored by the model that never saw its photograph.
Used by the rho4x arm as the part of a tile's loss that training on it is not expected to remove."""
import numpy as np, torch
from train import UNet, RUNS, ROOT, N, load, tile_loss
X, Y, _ = load('train'); out = np.zeros(N); SEED = 777
for fold in (0, 1):
    half = np.random.default_rng(20261201).permutation(N // 8)[fold::2]
    held = np.flatnonzero(~np.isin(np.arange(N) // 8, half))
    m = UNet().to('mps'); m.load_state_dict(torch.load(RUNS / f'{SEED}-uniform-fold{fold}' / 'final.pt', map_location='mps')); m.eval()
    with torch.inference_mode():
        for i in range(0, len(held), 16):
            k = held[i:i + 16]
            x = torch.from_numpy(X[k]).to('mps').permute(0, 3, 1, 2).contiguous().float() / 255
            out[k] = tile_loss(m(x).float(), torch.from_numpy(Y[k]).to('mps').float()).cpu().numpy()
assert (out > 0).all(); np.save(ROOT / 'irreducible.npy', out)
print('held-out loss quantiles', np.quantile(out, [.1, .5, .9]).round(3))
