"""Count actual pixel-level prediction changes at the locked native 60-epoch operating points."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.ndimage import binary_dilation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from study import SEEDS, UNet, batch, data

GROUPS = ("thin", "all_crack", "background")
TRANSITIONS = ("both_background", "early_only_crack", "hard_only_crack", "both_crack")


def describe_photos(ds):
    scores = []
    for rgb, y in zip(ds[0], ds[1]):
        y = y.astype(bool)
        ring = binary_dilation(y, iterations=3) & ~y
        gray = rgb.astype(np.float32).mean(axis=2)
        scores.append(float(abs(gray[y].mean() - gray[ring].mean())) if y.any() and ring.any() else 0.)
    scores = np.array(scores)
    has_thin = ds[2].sum(axis=(1, 2)) > 0
    idx = np.flatnonzero(has_thin)
    groups = np.zeros(len(scores), dtype=int)
    for quartile, ids in enumerate(np.array_split(idx[np.argsort(scores[idx])], 4), 1):
        groups[ids] = quartile
    return scores, groups


@torch.inference_mode()
def run_seed(seed, thresholds, test):
    models = []
    for policy in ("hard", "early"):
        state = torch.load(HERE / str(seed) / f"{policy}-60.pt", weights_only=True, map_location="cpu")
        m = UNet().to("mps").eval()
        m.load_state_dict(state)
        models.append(m)
    n = len(test[0])
    transitions = np.empty((n, len(GROUPS), len(TRANSITIONS)), np.int64)
    for start in range(0, n, 4):
        ids = np.arange(start, min(start + 4, n))
        x, _, _ = batch(test, ids, True)
        preds = []
        for model, th in zip(models, thresholds):
            with torch.autocast("mps", dtype=torch.float16):
                z, _ = model(x)
            preds.append(((z.float().sigmoid()*2047).round() >= th).cpu().numpy().astype(np.uint8))
        codes = 2*preds[0] + preds[1]
        for j, idx in enumerate(ids):
            mask = test[1][idx].astype(bool)
            thin = test[2][idx].astype(bool)
            for k, group in enumerate((thin, mask, ~mask)):
                transitions[idx, k] = np.bincount(codes[j][group], minlength=4)
    return transitions


def validate_counts(trans, expected):
    # Per-photo order in analyze.counts is FP, TP, thin TP, total background, crack, thin.
    totals = trans.sum(axis=-1)[:, [2, 1, 0]]
    for arm, included in enumerate(((2, 3), (1, 3))):
        selected = trans[..., included[0]] + trans[..., included[1]]
        observed = np.concatenate((selected[:, [2, 1, 0]], totals), axis=1)
        np.testing.assert_array_equal(observed, expected[arm])


def summarize(trans, ids, names):
    # Pooled raw counts over seeds; photo labels and denominators are the same for both seeds.
    block = trans[:, ids]
    totals = block.sum(axis=(0, 1))
    result = {}
    for k, group in enumerate(GROUPS):
        values = totals[k]
        n = int(values.sum())
        result[group] = dict(pixels_per_seed=n//len(SEEDS), hard_only_pct=100*values[2]/n,
                             early_only_pct=100*values[1]/n, both_detected_pct=100*values[3]/n,
                             neither_pct=100*values[0]/n, net_detection_pp=100*(values[1]-values[2])/n)
    photo = block[:, :, 0].sum(axis=0)
    delta = photo[:, 1]-photo[:, 2]
    sizes = photo.sum(axis=1)
    eligible = sizes > 0
    remove = 100*(delta.sum()-delta)/(sizes.sum()-sizes)
    order = np.argsort(delta, kind="stable")
    def example(pos):
        return dict(file=names[ids[pos]], mean_net_thin_pixels=float(delta[pos])/len(SEEDS),
                    recall_change_pp=float(100*delta[pos]/sizes[pos]) if sizes[pos] else None)
    result["photos"] = dict(n=len(ids), with_thin=int(eligible.sum()), improve=int((delta>0).sum()),
                            worsen=int((delta<0).sum()), tied_with_thin=int(((delta==0)&eligible).sum()),
                            leave_one_photo_out_net_thin_pp=[float(remove.min()),float(remove.max())],
                            largest_gains=[example(p) for p in order[::-1][:5] if delta[p]>0],
                            largest_losses=[example(p) for p in order[:5] if delta[p]<0])
    return result


def main():
    test = data("test")
    e = json.loads((HERE/"endpoint.json").read_text())
    manifest = json.loads((HERE.parent/"manifest.json").read_text())
    names = manifest["files"]["test"]
    overlapping = set(manifest["test_prefix_overlap"])
    assert len(names)==len(test[0])==237 and len(set(names))==len(names)
    contrast, quartiles = describe_photos(test)
    with np.load(HERE/"photo-counts.npz") as z:
        expected = z["epoch60"]
        np.testing.assert_array_equal(np.sort(z["low"]), np.flatnonzero(quartiles==1))
    traces=[]
    for k,seed in enumerate(SEEDS):
        th=np.rint(np.asarray(e["operating_points"][str(seed)]["epoch60"][:2])*2047).astype(int)
        tr = run_seed(seed, th, test)
        validate_counts(tr, expected[k])
        traces.append(tr)
    traces=np.array(traces)
    subsets = dict(all=np.arange(len(names)), strict_filename_prefix=np.array([i for i,f in enumerate(names) if f not in overlapping]))
    subsets.update({f"contrast_Q{q}": np.flatnonzero(quartiles==q) for q in range(1,5)})
    summary = {label: summarize(traces, idx, names) for label,idx in subsets.items()}
    records = []
    for i,name in enumerate(names):
        records.append(dict(file=name, contrast=float(contrast[i]), quartile=int(quartiles[i]) or None,
                            training_prefix_overlap=name in overlapping, counts=traces[:,i].tolist()))
    (HERE/"pixel-change-photos.json").write_text(json.dumps(dict(seeds=list(SEEDS),groups=GROUPS,transitions=TRANSITIONS,photos=records),allow_nan=False))
    (HERE/"pixel-change-summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("Checked all pixels against saved native counts",len(SEEDS),"seeds",len(names),"photos",flush=True)


if __name__=="__main__":
    main()
