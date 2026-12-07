import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.segmentation import clear_border
from skimage.morphology import remove_small_holes


def lung_mask(ct):
    """
    Lung mask from a CT volume (x, y, slices), without HU-specific values.

    1. Otsu on the whole volume splits air-like pixels from tissue.
    2. Air touching the image border (outside the body) is removed, slice by slice.
    3. The two largest connected 3D regions are kept (left and right lung).
       If the second is much smaller than the first, the lungs are touching
       and only the largest is kept.
    4. Holes left by vessels are filled, slice by slice.

    Returns the mask and the Otsu threshold used.
    """
    t = threshold_otsu(ct)
    air = ct < t

    for z in range(ct.shape[2]):
        air[:, :, z] = clear_border(air[:, :, z])

    labels, n = ndi.label(air)
    if n == 0:
        return air, t
    sizes = ndi.sum(air, labels, range(1, n + 1))
    order = np.argsort(sizes)[::-1] + 1
    keep = order[:2] if n > 1 and sizes[order[1] - 1] > 0.2 * sizes[order[0] - 1] else order[:1]
    mask = np.isin(labels, keep)

    for z in range(ct.shape[2]):
       mask[:, :, z] = remove_small_holes(mask[:, :, z], area_threshold=500)
    return mask, t


def dice(a, b):
    """Overlap between two binary masks: 1 = identical, 0 = no overlap."""
    inter = np.logical_and(a, b).sum()
    total = a.sum() + b.sum()
    return 2 * inter / total if total else 1.0