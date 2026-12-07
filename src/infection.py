import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu
import maxflow


def smooth_in_mask(ct, mask, sigma):
    """
    Gaussian average of the image using only pixels inside the mask, slice by slice.
    Pixels outside the mask (chest wall, heart) don't leak into the lung values.
    blur(image * mask) / blur(mask) gives the local average over lung pixels only.
    sigma = 0 returns the image unchanged.
    """
    if sigma == 0:
        return ct.astype(np.float32)
    out = np.zeros(ct.shape, dtype=np.float32)
    for z in range(ct.shape[2]):
        m = mask[:, :, z]
        if not m.any():
            continue
        mf = m.astype(np.float32)
        num = gaussian_filter(ct[:, :, z] * mf, sigma)
        den = gaussian_filter(mf, sigma)
        out[:, :, z] = np.where(m, num / np.maximum(den, 1e-6), 0)
    return out


def otsu_infection(ct, lung, sigma=0):
    """
    Baseline: Otsu threshold computed from lung pixels only.
    Lung pixels brighter than the threshold are labeled infected.
    """
    img = smooth_in_mask(ct, lung, sigma)
    t = threshold_otsu(img[lung])
    return (img > t) & lung, t


def involvement(inf, lung_labels):
    """Percent of each lung that is infected. lung_labels: 0 = outside, 1 and 2 = the two lungs."""
    out = {}
    for lab in (1, 2):
        l = lung_labels == lab
        out[f"lung{lab}"] = 100 * (inf & l).sum() / l.sum() if l.any() else np.nan
    l = lung_labels > 0
    out["total"] = 100 * (inf & l).sum() / l.sum()
    return out

def healthy_stats(values):
    """
    Peak and spread of healthy lung for one scan.
    The peak is the histogram's highest bin (healthy lung is the majority of lung pixels).
    The spread is measured on the dark side of the peak only, where infection doesn't reach.
    Values at the scan's maximum are ignored (the clipped spike at 255 in 0-255 scans).
    """
    v = values[values < values.max()]
    hist, edges = np.histogram(v, bins=256)
    i = hist.argmax()
    peak = (edges[i] + edges[i + 1]) / 2
    below = v[v <= peak]
    spread = np.sqrt(np.mean((below - peak) ** 2))
    return peak, max(spread, 1e-6)


def edge_beta(img, lung):
    """Average squared brightness difference between neighboring lung pixels, used to scale the smoothness weights."""
    d = img[:, 1:, :] - img[:, :-1, :]
    m = lung[:, 1:, :] & lung[:, :-1, :]
    return float(np.mean(d[m] ** 2)) if m.any() else 1.0


def graph_cut_slice(img, lung, peak, spread, k, lam, beta, contrast=True):
    """
    Label one slice. Returns True where infected.
    Data term:  healthy cost = min(max(z, 0), 2k), infected cost = k,
                where z = (pixel - healthy peak) / spread.
                Without smoothness, a pixel is infected when z > k.
                The cap at 2k stops a single very bright pixel (a vessel)
                from outweighing its neighbors.
    Smoothness: penalty lam between right and down neighbors that get different labels,
                only between two lung pixels.
                contrast=True:  penalty scaled by exp(-(difference)^2 / (2 * beta)),
                                so cutting across a strong edge is cheap.
                contrast=False: the same penalty lam for every neighbor pair.
    Solved exactly with max-flow / min-cut.
    """
    out = np.zeros(lung.shape, dtype=bool)
    if not lung.any():
        return out
    rows = np.flatnonzero(lung.any(axis=1))
    cols = np.flatnonzero(lung.any(axis=0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    im, lu = img[r0:r1, c0:c1], lung[r0:r1, c0:c1]

    z = (im - peak) / spread
    cost_healthy = np.minimum(np.maximum(z, 0), 2 * k)
    cost_infected = np.full(im.shape, float(k))
    cost_healthy[~lu] = 0
    cost_infected[~lu] = 1e9

    if lam == 0:
        out[r0:r1, c0:c1] = (cost_infected < cost_healthy) & lu
        return out

    g = maxflow.Graph[float]()
    ids = g.add_grid_nodes(im.shape)

    w_right = np.zeros(im.shape)
    both = lu[:, 1:] & lu[:, :-1]
    edge = np.exp(-(im[:, 1:] - im[:, :-1]) ** 2 / (2 * beta)) if contrast else 1.0
    w_right[:, :-1] = lam * edge * both
    g.add_grid_edges(ids, weights=w_right, structure=np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]]), symmetric=True)

    w_down = np.zeros(im.shape)
    both = lu[1:, :] & lu[:-1, :]
    edge = np.exp(-(im[1:, :] - im[:-1, :]) ** 2 / (2 * beta)) if contrast else 1.0
    w_down[:-1, :] = lam * edge * both
    g.add_grid_edges(ids, weights=w_down, structure=np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0]]), symmetric=True)

    g.add_grid_tedges(ids, cost_infected, cost_healthy)
    g.maxflow()
    out[r0:r1, c0:c1] = g.get_grid_segments(ids) & lu
    return out


def graph_cut_infection(ct, lung, sigma, k, lam, contrast=True, slices=None):
    """
    Graph-cut infection mask for a whole scan, slice by slice.
    contrast: passed to graph_cut_slice (True = edge-aware smoothness, False = plain).
    slices: limits which slices are processed (used for faster tuning).
    """
    img = smooth_in_mask(ct, lung, sigma)
    peak, spread = healthy_stats(img[lung])
    beta = edge_beta(img, lung)
    pred = np.zeros(lung.shape, dtype=bool)
    zs = slices if slices is not None else range(ct.shape[2])
    for z in zs:
        pred[:, :, z] = graph_cut_slice(img[:, :, z], lung[:, :, z], peak, spread, k, lam, beta, contrast)
    return pred

def solve_cut(im, lu, cost_healthy, cost_infected, lam, beta, contrast):
    """Max-flow / min-cut for one cropped slice. Returns True where infected."""
    if lam == 0:
        return (cost_infected < cost_healthy) & lu
    g = maxflow.Graph[float]()
    ids = g.add_grid_nodes(im.shape)

    w_right = np.zeros(im.shape)
    both = lu[:, 1:] & lu[:, :-1]
    edge = np.exp(-(im[:, 1:] - im[:, :-1]) ** 2 / (2 * beta)) if contrast else 1.0
    w_right[:, :-1] = lam * edge * both
    g.add_grid_edges(ids, weights=w_right, structure=np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]]), symmetric=True)

    w_down = np.zeros(im.shape)
    both = lu[1:, :] & lu[:-1, :]
    edge = np.exp(-(im[1:, :] - im[:-1, :]) ** 2 / (2 * beta)) if contrast else 1.0
    w_down[:-1, :] = lam * edge * both
    g.add_grid_edges(ids, weights=w_down, structure=np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0]]), symmetric=True)

    g.add_grid_tedges(ids, cost_infected, cost_healthy)
    g.maxflow()
    return g.get_grid_segments(ids) & lu


def otsu_graph_cut(ct, lung, sigma, lam, cap=3.0, contrast=False, slices=None):
    """
    Otsu threshold as the data term, graph-cut smoothness on top.
    d = (pixel - Otsu threshold) / spread, measured inside the lungs.
    Healthy cost = min(max(d, 0), cap); infected cost = min(max(-d, 0), cap).
    With lam = 0 this gives exactly the Otsu result (infected where d > 0).
    """
    img = smooth_in_mask(ct, lung, sigma)
    t = threshold_otsu(img[lung])
    _, spread = healthy_stats(img[lung])
    beta = edge_beta(img, lung)
    pred = np.zeros(lung.shape, dtype=bool)
    zs = slices if slices is not None else range(ct.shape[2])
    for z in zs:
        lu_full = lung[:, :, z]
        if not lu_full.any():
            continue
        rows = np.flatnonzero(lu_full.any(axis=1))
        cols = np.flatnonzero(lu_full.any(axis=0))
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        im, lu = img[r0:r1, c0:c1, z], lu_full[r0:r1, c0:c1]
        d = (im - t) / spread
        cost_healthy = np.clip(d, 0, cap)
        cost_infected = np.clip(-d, 0, cap)
        cost_healthy[~lu] = 0
        cost_infected[~lu] = 1e9
        pred[r0:r1, c0:c1, z] = solve_cut(im, lu, cost_healthy, cost_infected, lam, beta, contrast)
    return pred