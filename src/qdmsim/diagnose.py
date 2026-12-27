"""From reconstructed current to a diagnosis.

Two complementary checks against the design:

* ``net_currents``: total current through a cross-section of each net. It is
  conserved, so it survives the blurring that standoff causes, and a missing
  current (an open) or a current where none is expected (a short) shows up
  as a number with an error bar.

* ``anomaly_map``: reconstruct the *difference* between the measured field
  and the field the design predicts, and divide by the estimator's noise
  std (``posterior_samples(..., include_prior=False)``). Where |z| is large,
  current flows where the design says it should not, or fails to flow where it should.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi

from .layout import Layout


def net_cuts(layout: Layout) -> dict[str, tuple[slice, int]]:
    """Vertical cuts (row band, column) in FOV pixels for the demo layout's nets."""
    n = layout.fov_metal.shape[0]
    w = max(4, n // 20)
    rA = int(0.18 * n)
    rC = rA + 3 * w
    rB = int(0.50 * n)
    gapAC = (rA + w + rC) // 2
    return {
        "A": (slice(max(rA - 2 * w, 0), gapAC), int(0.15 * n)),
        "C": (slice(gapAC, rC + 2 * w), int(0.85 * n)),
        "B": (slice(rB - 2 * w, rB + 3 * w), int(0.15 * n)),
    }


def net_currents(J: np.ndarray, layout: Layout, samples: np.ndarray | None = None):
    """Current [A] in +x through each net's cut, with a std if samples are given."""
    out = {}
    for name, (rows, col) in net_cuts(layout).items():
        val = J[0, rows, col].sum() * layout.dx
        std = None
        if samples is not None:
            std = (samples[:, 0, rows, col].sum(axis=1) * layout.dx).std(ddof=1)

        out[name] = (val, std)

    return out


def anomaly_map(dJ: np.ndarray, dJ_std: np.ndarray, smooth_px: float = 1.5, std_smooth_px: float = 3.0):
    """|z| map of a current-difference reconstruction and its noise std.

    The std comes from a handful of posterior samples, so it is itself noisy.
    The true std varies slowly in space, so its variance is smoothed over
    ``std_smooth_px`` before dividing.
    """
    if std_smooth_px:
        dJ_std = np.sqrt(np.stack([ndi.gaussian_filter(s ** 2, std_smooth_px) for s in dJ_std]))

    z = np.hypot(dJ[0] / dJ_std[0].clip(1e-30), dJ[1] / dJ_std[1].clip(1e-30)) / np.sqrt(2)

    return ndi.gaussian_filter(z, smooth_px) if smooth_px else z


def flag_regions(z: np.ndarray, threshold: float = 5.0, min_px: int = 6):
    """Connected regions with |z| above ``threshold``: list of (centroid, peak z, size)."""
    lab, n = ndi.label(z > threshold)
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < min_px:
            continue

        out.append((tuple(np.argwhere(m).mean(axis=0)), float(z[m].max()), int(m.sum())))

    return sorted(out, key=lambda r: -r[1])
