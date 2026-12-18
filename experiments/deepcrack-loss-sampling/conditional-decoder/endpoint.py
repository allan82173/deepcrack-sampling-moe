"""Locked segmentation endpoints for the two new seeds; no test-derived rule selection."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from reference import SEEDS

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "source-diversity"))
from evaluate import interpolate, low_ids, refit_interval
from analyze import audit_predictions, counts, summarize_counts
from study import UNet, data

EPOCHS = (5, 60)
ARMS = ("hard", "early", "gate", "simple")
VAL_FPR_TARGET = .006
BOOTSTRAP_DRAWS = 4000


def matched_comparison(photo_counts):
    """Two policies on the very same photos and seeds; aggregate pixels before computing rates."""
    n = photo_counts.shape[2]
    rate = 100 * summarize_counts(photo_counts.sum(axis=2))
    delta = rate[:, 1] - rate[:, 0]
    weights = np.random.default_rng(26).multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_DRAWS)
    boot = 100 * summarize_counts(np.einsum("bn,spin->bspi", weights, photo_counts.transpose(0, 1, 3, 2)))
    boot_delta = boot[:, :, 1] - boot[:, :, 0]
    return {
        "per_seed_percent": rate.tolist(),
        "mean_percent": rate.mean(axis=0).tolist(),
        "per_seed_delta_pp": delta.tolist(),
        "mean_delta_pp": delta.mean(axis=0).tolist(),
        "paired_photo_ci_pp": np.quantile(boot_delta.mean(axis=1), [.025, .975], axis=0).T.tolist(),
        "per_seed_photo_ci_pp": np.quantile(boot_delta, [.025, .975], axis=0).transpose(1, 2, 0).tolist(),
    }


def epoch_result(epoch, val, test, subsets):
    native_rows, gate_hists, operating_points = [], [], []
    for seed in SEEDS:
        models = []
        for arm in ARMS:
            model = UNet().to("mps").eval()
            state = torch.load(OUT / str(seed) / f"{arm}-{epoch:02}.pt", weights_only=True, map_location="cpu")
            model.load_state_dict(state)
            models.append(model)
        val_hist = np.concatenate([audit_predictions(models[:3],val)[0],audit_predictions(models[3:],val)[0][:len(models)-3]])
        bg = val_hist.sum(axis=1)[:, 0]
        background_rates = bg[:, ::-1].cumsum(axis=1)[:, ::-1] / bg.sum(axis=1)[:, None]
        bins = np.abs(background_rates - VAL_FPR_TARGET).argmin(axis=1)
        operating_points.append({
            arm: {"threshold_bin": int(bins[i]), "threshold": float(bins[i] / 2047),
                  "achieved_validation_fpr": float(background_rates[i, bins[i]])}
            for i, arm in enumerate(ARMS)
        })
        test_hist = np.concatenate([audit_predictions(models[:3],test)[0],audit_predictions(models[3:],test)[0][:len(models)-3]])
        native = counts(test_hist, bins)
        assert np.all(native[:, :, 3:] == native[0:1, :, 3:])
        assert np.array_equal(native[0, :, 5], np.sum(test[2], axis=(1, 2)))
        native_rows.append(native)
        gate_hists.append(test_hist[1:].copy())

    native = np.array(native_rows)
    result = {"validation_operating_points": operating_points}
    # Include always-gradient minus random to put conditional value in context.
    pairs = [(0, 2), (1, 2), (0, 1), (0, 3), (1, 3)] if len(ARMS)==4 else [(0, 4), (1, 4)]
    if ARMS[-1] == 'randomgate':
        pairs = [(4, 2), (0, 4)]
    for i, j in pairs:
        key = f"{ARMS[j]}_minus_{ARMS[i]}"
        pair = native[:, [i, j]]
        comparison = {}
        for group, subset in subsets.items():
            comparison[group] = matched_comparison(pair[:, :, subset])
            if group == "different_filename_prefix" or epoch != 60:
                continue
            # Retrospective sensitivity: match actual observed test FPR on this subset.
            samples = [(native[s, i], gate_hists[s][j-1]) for s in range(len(SEEDS))]
            roc = []
            for base, hist in samples:
                part = base[subset]
                target = part[:, 0].sum() / part[:, 3].sum()
                gate = interpolate(hist[subset], target)
                assert abs(gate[:, 0].sum() - part[:, 0].sum()) < 1e-6
                roc.append(np.stack((part, gate)))
            rates = 100 * summarize_counts(np.sum(roc, axis=2))
            delta = rates[:, 1, 0] - rates[:, 0, 0]
            comparison[group]["matched_observed_test_fpr"] = {
                "per_seed_percent": rates.tolist(),
                "per_seed_recall_delta_pp": delta.tolist(),
                "mean_recall_delta_pp": float(delta.mean()),
                "refit_photo_ci_recall_pp": refit_interval(samples, subset),
            }
        result[key] = comparison
    return native, result


def main(suffix=""):
    val, test = data("val"), data("test")
    manifest = json.loads((OUT.parent / "manifest.json").read_text())
    files, overlap = manifest["files"]["test"], set(manifest["test_prefix_overlap"])
    subsets = {
        "all": np.arange(len(files)), "low_contrast": low_ids(test),
        "different_filename_prefix": np.array([i for i, f in enumerate(files) if f not in overlap]),
    }
    assert [len(v) for v in subsets.values()] == [237, 59, 218]
    checked_low = np.load(OUT.parent / "early-decoder/photo-counts.npz")["low"]
    assert np.array_equal(checked_low, subsets["low_contrast"])
    report = {"seeds": SEEDS, "arms": ARMS, "epochs": EPOCHS, "metrics": ["thin_recall", "IoU", "background_FPR"],
              "absolute_validation_FPR_target": VAL_FPR_TARGET, "n_val": len(val[0]),
              "subset_counts": {k: len(v) for k, v in subsets.items()},
              "interval": "95% paired-photo bootstrap; two training seeds fixed, 4000 replicates; observed-FPR sensitivity refits threshold inside bootstrap",
              "epochs_results": {}}
    arrays = {}
    for e in EPOCHS:
        arrays[f"epoch{e:02}"], report["epochs_results"][str(e)] = epoch_result(e, val, test, subsets)
        print("done", e, flush=True)
    np.savez_compressed(OUT / f"photo-counts{suffix}.npz", **arrays, **subsets, seeds=SEEDS, arms=ARMS)
    (OUT / f"endpoint{suffix}.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
