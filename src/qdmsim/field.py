"""Fourier-space forward model: thin current sheet -> magnetic field at a standoff z.

A divergence-free sheet current can be written with a stream function g,
J = curl(g z_hat), i.e. Jx = dg/dy, Jy = -dg/dx. Above the sheet (z = d > 0)
the field is harmonic, which gives (Roth, Sepulveda & Wikswo, JAP 65, 361, 1989)

    Bz(k) = (mu0 / 2) k exp(-k d) g(k)
    Bx(k) = -i kx / k * Bz(k)
    By(k) = -i ky / k * Bz(k)

The exp(-k d) factor is why inversion is ill-posed: going back multiplies by
exp(+k d), amplifying noise at spatial frequencies above ~1/d.
"""
from __future__ import annotations

import numpy as np

MU0 = 4e-7 * np.pi


def kgrid(shape, dx):
    ky = 2 * np.pi * np.fft.fftfreq(shape[0], dx)[:, None]
    kx = 2 * np.pi * np.fft.fftfreq(shape[1], dx)[None, :]
    k = np.hypot(kx, ky)

    return kx, ky, k


def layer_factor(k, standoff, thickness=0.0):
    """exp(-k z) averaged over an NV layer from ``standoff`` to ``standoff + thickness``."""
    if not thickness:
        return np.exp(-k * standoff)

    kt = k * thickness
    small = kt < 1e-6
    avg = np.where(small, 1.0 - kt / 2, -np.expm1(-kt) / np.where(small, 1.0, kt))

    return np.exp(-k * standoff) * avg


def transfer(k, standoff, thickness=0.0):
    """g(k) -> Bz(k) transfer function H(k)."""
    return 0.5 * MU0 * k * layer_factor(k, standoff, thickness)


def height_stack(dmap, step):
    """Heights spanning ``dmap`` at most ``step`` apart, and per-pixel linear
    interpolation weights: (heights (n,), weights (n, *dmap.shape))."""
    lo, hi = float(np.min(dmap)), float(np.max(dmap))
    n = max(int(np.ceil((hi - lo) / step)) + 1, 2)
    h = np.linspace(lo, hi, n) if hi > lo else np.array([lo, lo + step])
    pos = np.clip((dmap - h[0]) / (h[1] - h[0]), 0, n - 1 - 1e-12)
    i0 = np.floor(pos).astype(int)
    f = pos - i0
    W = np.zeros((n,) + np.shape(dmap))
    np.put_along_axis(W, i0[None], (1 - f)[None], axis=0)
    np.put_along_axis(W, (i0 + 1)[None], f[None], axis=0)

    return h, W


def padded(a, pad):
    return np.pad(a, [(0, 0)] * (a.ndim - 2) + [(pad, pad), (pad, pad)])


def crop(a, pad):
    return a[..., pad:a.shape[-2] - pad, pad:a.shape[-1] - pad] if pad else a


def stream_function_k(J, dx):
    """Stream function (Fourier) of the divergence-free part of J."""
    kx, ky, k = kgrid(J.shape[-2:], dx)
    Jx, Jy = np.fft.fft2(J[0]), np.fft.fft2(J[1])
    k2 = np.where(k == 0, 1.0, k ** 2)
    g = -1j * (ky * Jx - kx * Jy) / k2
    g[0, 0] = 0.0

    return g


def current_from_g_k(g, dx):
    kx, ky, _ = kgrid(g.shape, dx)

    return np.stack([np.fft.ifft2(1j * ky * g).real, np.fft.ifft2(-1j * kx * g).real])


def field_from_g_k(g, dx, standoff, thickness=0.0):
    kx, ky, k = kgrid(g.shape, dx)
    Bz = transfer(k, standoff, thickness) * g
    ks = np.where(k == 0, 1.0, k)
    Bx = -1j * kx / ks * Bz
    By = -1j * ky / ks * Bz

    return np.stack([np.fft.ifft2(c).real for c in (Bx, By, Bz)])


def divergence_free(J, dx, pad=64):
    """Project J onto its divergence-free part."""
    g = stream_function_k(padded(J, pad), dx)

    return crop(current_from_g_k(g, dx), pad)


def forward(J, dx, standoff, pad=64, thickness=0.0, z_step=0.1e-6):
    """Field B = (Bx, By, Bz) [T] at height ``standoff`` above sheet current J [A/m].

    ``standoff`` is a scalar, or an array of J's shape for a tilted or bowed
    sensor (evaluated on heights ``z_step`` apart with linear interpolation in z).
    ``thickness`` thickness of the NV layer to average over
    """
    g = stream_function_k(padded(J, pad), dx)
    if np.ndim(standoff) == 0:
        return crop(field_from_g_k(g, dx, standoff, thickness), pad)

    h, W = height_stack(np.asarray(standoff), z_step)

    return sum(w * crop(field_from_g_k(g, dx, hj, thickness), pad) for hj, w in zip(h, W))
