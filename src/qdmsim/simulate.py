"""Ground truth for a layout: the current and field inside the field of view."""
from __future__ import annotations

import numpy as np

from .current import solve_current
from .field import crop, divergence_free, forward
from .layout import Layout


def ground_truth(layout: Layout, current: float, standoff, pad: int = 64, thickness: float = 0.0):
    """Return (J, B) cropped to the FOV.

    J [A/m] is the divergence-free part of the sheet current (what a magnetometer can see).
    B [T] includes the field of currents in the margin, outside the FOV, as in a real measurement.

    ``standoff`` is a scalar or a FOV-shaped map (tilted or bowed sensor);
    ``thickness`` is the NV layer thickness (0: a single plane).
    """
    J = solve_current(layout, current)
    Jdf = divergence_free(J, layout.dx, pad)
    m = layout.margin
    if np.ndim(standoff):
        standoff = np.pad(np.asarray(standoff, float), m, mode="edge")

    B = forward(J, layout.dx, standoff, pad, thickness=thickness)

    return crop(Jdf, m), crop(B, m)
