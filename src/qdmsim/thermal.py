"""Joule heating and steady-state surface temperature.

Power per area p = R_s |J|^2 (W/m^2), with R_s the local sheet resistance.
The chip is a semi-infinite substrate with a surface heat source.
Heat sinking through the back side is lumped into a length ``ell``.
The surface temperature rise is then (Fourier)

    dT(k) = p(k) / (kappa * sqrt(k^2 + 1/ell^2))

which is the 2D analogue of 1/r spreading, cut off beyond ``ell``.
"""
from __future__ import annotations

import numpy as np

from .current import solve_current
from .field import crop, kgrid
from .layout import Layout


def joule_power(layout: Layout, J: np.ndarray, sheet_resistance: float = 0.03) -> np.ndarray:
    """Dissipated power per area [W/m^2] on the layout's full grid."""
    R = np.where(layout.metal, layout.sheet_resistance(), 0.0) * sheet_resistance

    return R * (J[0] ** 2 + J[1] ** 2)


def temperature_rise(p: np.ndarray, dx: float, kappa: float = 150.0, ell: float = 40e-6,
                     pad: int = 64) -> np.ndarray:
    """Surface temperature rise [K] for surface power density p [W/m^2]."""
    P = np.fft.fft2(np.pad(p, pad))
    _, _, k = kgrid(P.shape, dx)
    T = np.fft.ifft2(P / (kappa * np.sqrt(k ** 2 + ell ** -2))).real

    return crop(T, pad)


def thermal_truth(layout: Layout, current: float, **kw):
    """(power, dT) on the full grid (FOV + margin) for a drive current."""
    J = solve_current(layout, current)
    p = joule_power(layout, J, **{k: v for k, v in kw.items() if k == "sheet_resistance"})
    dT = temperature_rise(p, layout.dx, **{k: v for k, v in kw.items() if k in ("kappa", "ell")})

    return p, dT
