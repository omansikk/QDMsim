"""From raw tiles to one vector field map: flat-field, masking, stitching.

Steps
1. Flat-field: divide out the calibrated light-dependent gain.
2. Mask: pixels with too little light (scratches, dust) are dropped. Their
   values are junk and the instrument's own noise estimate does not cover it.
3. Stitch: per-tile, per-axis offsets are solved by least squares on the
   overlaps (one gauge per axis is fixed by a zero-sum constraint).
   The tiles  are blended with inverse-variance weights.
4. Vector: the four NV projections are combined into (Bx, By, Bz) per pixel.

The remaining global constant per axis is not identifiable from overlaps.
It is left in the map and is fitted later as a nuisance parameter.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .instrument import NV_AXES, Tile


def flat_field(tile: Tile, gain_error: float) -> np.ndarray:
    return tile.nv / (1 + gain_error * (tile.light - 1))


def light_mask(tile: Tile, threshold: float = 0.25, grow: int = 1) -> np.ndarray:
    """True where the pixel is usable."""
    bad = tile.light < threshold
    if grow:
        bad = ndi.binary_dilation(bad, iterations=grow)

    return ~bad


def stitch(tiles: list[Tile], shape, gain_error: float = 0.0, fit_offsets: bool = True,
           light_threshold: float = 0.25):
    """Return (nv, sigma, valid): stitched projections (4, ny, nx), noise and mask."""
    data = [flat_field(t, gain_error) for t in tiles]
    masks = [light_mask(t, light_threshold) for t in tiles]
    T = len(tiles)

    offsets = np.zeros((T, 4))
    if fit_offsets:
        rows, rhs, wts = [], [], []
        for a in range(T):
            for b in range(a + 1, T):
                ta, tb = tiles[a], tiles[b]
                r0, r1 = max(ta.rows.start, tb.rows.start), min(ta.rows.stop, tb.rows.stop)
                c0, c1 = max(ta.cols.start, tb.cols.start), min(ta.cols.stop, tb.cols.stop)
                if r1 <= r0 or c1 <= c0:
                    continue

                sa = (slice(r0 - ta.rows.start, r1 - ta.rows.start), slice(c0 - ta.cols.start, c1 - ta.cols.start))
                sb = (slice(r0 - tb.rows.start, r1 - tb.rows.start), slice(c0 - tb.cols.start, c1 - tb.cols.start))
                ok = masks[a][sa] & masks[b][sb]
                if ok.sum() < 10:
                    continue

                diff = np.median((data[a][(slice(None),) + sa] - data[b][(slice(None),) + sb])[:, ok], axis=1)
                rows.append((a, b))
                rhs.append(diff)
                wts.append(np.sqrt(ok.sum()))

        if rows:
            M = np.zeros((len(rows) + 1, T))
            for i, (a, b) in enumerate(rows):
                M[i, a], M[i, b] = wts[i], -wts[i]

            M[-1, :] = 1.0  # gauge: offsets sum to zero
            R = np.vstack([np.array(rhs) * np.array(wts)[:, None], np.zeros((1, 4))])
            offsets = np.linalg.lstsq(M, R, rcond=None)[0]

    num = np.zeros((4,) + tuple(shape))
    den = np.zeros(tuple(shape))
    for t, d, m, o in zip(tiles, data, masks, offsets):
        w = np.where(m, 1.0 / t.sigma ** 2, 0.0)
        num[:, t.rows, t.cols] += w * (d - o[:, None, None])
        den[t.rows, t.cols] += w

    valid = den > 0
    nv = np.where(valid, num / np.where(valid, den, 1), 0.0)
    sigma = np.where(valid, 1.0 / np.sqrt(np.where(valid, den, 1)), np.inf)

    return nv, sigma, valid


def to_vector(nv: np.ndarray, sigma: np.ndarray):
    """Least-squares (Bx, By, Bz) from four NV projections, with per-component sigma."""
    P = np.linalg.pinv(NV_AXES)
    B = np.einsum("ca,ayx->cyx", P, nv)
    s = np.sqrt((P ** 2).sum(axis=1))

    return B, s[:, None, None] * sigma[None]


def inpaint(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Harmonic (Laplace) fill of invalid pixels; used before Fourier methods."""
    out = img.copy()
    hole = ~valid
    if not hole.any():
        return out

    ny, nx = img.shape
    idx = -np.ones(img.shape, dtype=np.int64)
    idx[hole] = np.arange(hole.sum())
    rows, cols, vals = [], [], []
    rhs = np.zeros(hole.sum())
    for (y, x), i in zip(np.argwhere(hole), idx[hole]):
        nb = [(y + dy, x + dx) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= y + dy < ny and 0 <= x + dx < nx]
        rows.append(i); cols.append(i); vals.append(float(len(nb)))
        for yy, xx in nb:
            if hole[yy, xx]:
                rows.append(i); cols.append(idx[yy, xx]); vals.append(-1.0)

            else:
                rhs[i] += img[yy, xx]

    A = sp.csr_matrix((vals, (rows, cols)), shape=(hole.sum(),) * 2)
    out[hole] = spla.spsolve(A, rhs)

    return out
