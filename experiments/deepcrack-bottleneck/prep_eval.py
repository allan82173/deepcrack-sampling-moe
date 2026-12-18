"""Add the two evaluation masks the first prepare step did not store."""
import numpy as np
from pathlib import Path
from scipy import ndimage as nd
from skimage.morphology import skeletonize
C = Path.home() / '.cache/deepcrack-study/cache'
for part in ('val', 'test'):
    y = np.load(C / f'{part}-y.npy').astype(bool); thin = np.load(C / f'{part}-thin.npy').astype(bool)
    centre = np.stack([skeletonize(a) for a in y]) & thin          # centreline pixels of cracks <= 3 px wide
    near = np.stack([nd.binary_dilation(a, iterations=2) & ~a for a in y])
    np.save(C / f'{part}-centre.npy', centre.astype('u1')); np.save(C / f'{part}-near.npy', near.astype('u1'))
    print(part, 'thin px', thin.sum(), 'thin centreline px', centre.sum(), 'near-bg share', near.sum() / (~y).sum())
