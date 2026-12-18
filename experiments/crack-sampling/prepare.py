"""Convert original S2DS ZIP to local-only tile arrays. No rescaling."""
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ASSETS = Path(os.environ.get("CRACK_ASSETS", "/tmp/crack-sampling-assets"))
ROOT = Path(__file__).resolve().parent
SIZE = 256

def features(rgb, mask, other):
    gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)
    radius = ndimage.distance_transform_edt(mask)
    ridge = mask & (radius == ndimage.maximum_filter(radius, size=3))
    ring = ndimage.binary_dilation(mask, iterations=3) & ~mask
    contrast = abs(gray[mask].mean() - gray[ring].mean()) if ring.any() else 0.
    return [mask.mean(), (2 * radius[ridge]).mean(), contrast,
            ndimage.laplace(gray).var(), float(other)]

def prepare():
    filename = ASSETS / "s2ds.download"
    with filename.open("rb") as src:
        checksum = hashlib.file_digest(src, "sha256").hexdigest()
    summary = {"zip_sha256": checksum}
    seen = set()
    with zipfile.ZipFile(filename) as archive:
        for part in ("train", "val", "test"):
            paths = sorted(n for n in archive.namelist() if n.startswith(part + "/") and n.endswith(".png") and "_lab" not in n)
            unique = [Path(n).stem for n in paths]
            assert seen.isdisjoint(unique)
            seen.update(unique)
            n = len(paths) * 16
            def array(key, shape):
                return np.lib.format.open_memmap(ASSETS / f"{part}-{key}.npy", "w+", np.uint8, shape)
            x = array("x", (n, SIZE, SIZE, 3))
            y = array("y", (n, SIZE, SIZE))
            ft = np.full((n, 5), np.nan)
            counts = np.zeros(n, dtype=int)
            feature_time = 0.
            for j, path in enumerate(paths):
                def read(name):
                    return np.asarray(Image.open(io.BytesIO(archive.read(name))).convert("RGB"))
                rgb = read(path)
                lab = read(path[:-4] + "_lab.png")
                assert rgb.shape == lab.shape == (1024, 1024, 3)
                crack = (lab == 255).all(axis=2)
                # Red, yellow or cyan are spalling, corrosion or efflorescence.
                defect = ((lab[:,:,0] == 255) & (lab[:,:,2] == 0)) | ((lab[:,:,0] == 0) & (lab[:,:,1] == 255) & (lab[:,:,2] == 255))
                for k in range(16):
                    a, b = divmod(k, 4)
                    sl = np.s_[a*SIZE:(a+1)*SIZE, b*SIZE:(b+1)*SIZE]
                    i = j*16+k
                    tile, mask = rgb[sl], crack[sl]
                    x[i], y[i], counts[i] = tile, mask, mask.sum()
                    if counts[i]:
                        start = time.perf_counter()
                        ft[i] = features(tile, mask, defect[sl].any())
                        feature_time += time.perf_counter() - start
            np.savez(ASSETS / f"{part}-meta.npz", features=ft, counts=counts, images=unique)
            summary[part] = dict(images=len(paths), tiles=n, positive_tiles=int((counts>0).sum()), crack_pixels=int(counts.sum()), feature_seconds=feature_time)
            print(part,summary[part],flush=True)
    assert [summary[s]["images"] for s in ("train","val","test")] == [563,87,93]
    (ROOT/"data.json").write_text(json.dumps(summary, indent=2))
if __name__ == "__main__":
    prepare()
