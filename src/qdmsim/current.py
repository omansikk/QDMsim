"""Current flow in a thin metal sheet from a resistor-network solvution.

Each metal pixel is a node; neighbouring metal pixels are joined by a conductance set by their sheet resistances
(default: all equal). Pads are Dirichlet nodes. A tiny leak to ground keeps floating islands well posed.
The result is scaled so the total current leaving the source pads equals ``current``.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .layout import Layout

_LEAK = 1e-9


def solve_current(layout: Layout, current: float = 1e-3) -> np.ndarray:
    """Return the sheet current density J = (Jx, Jy) in A/m, shape (2, ny, nx).

    Axis convention: index 0 of an image is y (rows), index 1 is x (columns).
    """
    metal, src, snk = layout.metal, layout.source & layout.metal, layout.sink & layout.metal
    ny, nx = metal.shape
    idx = -np.ones(metal.shape, dtype=np.int64)
    idx[metal] = np.arange(metal.sum())
    n = int(metal.sum())

    # edges between horizontally / vertically adjacent metal pixels
    # (faces between two pads are the battery itself and carry no sheet current)
    fixed_px = src | snk
    ex = metal[:, :-1] & metal[:, 1:] & ~(fixed_px[:, :-1] & fixed_px[:, 1:])
    ey = metal[:-1, :] & metal[1:, :] & ~(fixed_px[:-1, :] & fixed_px[1:, :])
    a = np.concatenate([idx[:, :-1][ex], idx[:-1, :][ey]])
    b = np.concatenate([idx[:, 1:][ex], idx[1:, :][ey]])
    # face conductance: two half-pixels of sheet resistance in series
    R = layout.sheet_resistance()
    gx = np.where(ex, 2.0 / (R[:, :-1] + R[:, 1:]), 0.0)
    gy = np.where(ey, 2.0 / (R[:-1, :] + R[1:, :]), 0.0)
    cond = np.concatenate([gx[ex], gy[ey]])
    L = sp.coo_matrix((np.r_[-cond, -cond], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    L = L + sp.diags(-np.asarray(L.sum(axis=1)).ravel() + _LEAK)

    V = np.zeros(n)
    fixed = np.zeros(n, dtype=bool)
    fixed[idx[src]] = True
    fixed[idx[snk]] = True
    V[idx[src]] = 1.0
    free = ~fixed
    rhs = -L[free][:, fixed] @ V[fixed]
    V[free] = spla.spsolve(L[free][:, free].tocsc(), rhs)

    phi = np.zeros(metal.shape)
    phi[metal] = V

    # face currents: positive in +x / +y
    fx = gx * (phi[:, :-1] - phi[:, 1:])
    fy = gy * (phi[:-1, :] - phi[1:, :])

    # total current injected = net flow out of source pads into the network
    out = 0.0
    out += fx[src[:, :-1] & ~src[:, 1:]].sum() - fx[~src[:, :-1] & src[:, 1:]].sum()
    out += fy[src[:-1, :] & ~src[1:, :]].sum() - fy[~src[:-1, :] & src[1:, :]].sum()
    if abs(out) < 1e-30:
        raise ValueError("no current flows between source and sink")

    scale = current / out

    # cell-centred sheet current density: average of the two faces, per pixel width
    Jx = np.zeros(metal.shape)
    Jy = np.zeros(metal.shape)
    Jx[:, :-1] += 0.5 * fx
    Jx[:, 1:] += 0.5 * fx
    Jy[:-1, :] += 0.5 * fy
    Jy[1:, :] += 0.5 * fy

    return np.stack([Jx, Jy]) * scale / layout.dx
