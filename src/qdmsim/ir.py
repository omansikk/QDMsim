"""A toy IR (lock-in thermography) camera and its registration to the chip.

Geometry
--------
Chip coordinates are in metres, with the origin at the centre of the layout's full grid (FOV + margin).
An IR pixel (i, j) sits at camera coordinates

    u = ((j, i) - centre) * pitch,

and maps to the chip by a similarity transform

    X = s * R(theta) @ u + t

Images
------
* static : emissivity x ambient temperature. Metal is dark in IR (low emissivity), so this image shows the layout.
* lockin : emissivity x temperature rise at the modulation frequency. Shows hot spots, modulated by the same emissivity.
Both are blurred by the optics, anti-aliased by pixel integration, and noisy.

Registration
------------
A coarse grid over (theta, s), with phase correlation for the translation,
followed by Nelder-Mead refinement of normalised cross-correlation (NCC).
The model image is the layout rendered as emissivity. The hot spot is then
located in the lock-in image divided by the static image (which cancels
emissivity) and mapped to chip coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi
from scipy.optimize import minimize

from .layout import Layout

EPS_METAL = 0.3
EPS_DIELECTRIC = 0.8


@dataclass
class Similarity:
    theta: float  # rad
    scale: float  # chip metres per camera metre
    tx: float     # m
    ty: float     # m

    def as_array(self):
        return np.array([self.theta, self.scale, self.tx, self.ty])

    def apply(self, u, v):
        c, s = np.cos(self.theta), np.sin(self.theta)
        return (self.scale * (c * u - s * v) + self.tx,
                self.scale * (s * u + c * v) + self.ty)


@dataclass
class IRCamera:
    shape: tuple[int, int] = (96, 96)
    pitch: float = 2.0e-6        # camera pixel pitch referred to the sample, before scaling
    psf_sigma: float = 2.0e-6    # optical blur (diffraction at 3-5 um wavelength)
    static_noise: float = 0.01   # relative to emissivity contrast ~0.5
    lockin_noise: float = 0.02   # relative to the lock-in peak

    # what the real camera does that the registration model does not know about
    true_psf_sigma: float = 2.6e-6   # actual blur differs from the nominal one
    vignetting: float = 0.15         # relative brightness drop at the corners
    gradient: float = 0.05           # background tilt across the field
    texture: float = 0.03            # rms emissivity texture (grain, residue)
    distortion: float = 2e-3         # radial (barrel) distortion at the field edge

    def coords(self):
        ny, nx = self.shape
        j, i = np.meshgrid(np.arange(nx), np.arange(ny))

        return (j - (nx - 1) / 2) * self.pitch, (i - (ny - 1) / 2) * self.pitch


def emissivity(layout: Layout) -> np.ndarray:
    return np.where(layout.metal, EPS_METAL, EPS_DIELECTRIC)


def render(chip_img: np.ndarray, dx: float, T: Similarity, cam: IRCamera, cval: float, blur: bool = True) -> np.ndarray:
    """Sample a chip-grid image into the camera's pixel grid under transform T."""
    img = chip_img
    if blur:
        # optics plus pixel integration (box of width pitch*scale ~ gaussian)
        sig = np.hypot(cam.psf_sigma, 0.4 * cam.pitch * T.scale) / dx
        img = ndi.gaussian_filter(chip_img, sig, mode="nearest")

    u, v = cam.coords()
    X, Y = T.apply(u, v)
    N0, N1 = chip_img.shape
    rows = Y / dx + (N0 - 1) / 2
    cols = X / dx + (N1 - 1) / 2

    return ndi.map_coordinates(img, [rows, cols], order=1, mode="constant", cval=cval)


def acquire(layout: Layout, dT: np.ndarray, T: Similarity, cam: IRCamera = IRCamera(), seed: int = 0):
    """Return (static, lockin) camera images for the true transform T.
    """
    rng = np.random.default_rng(seed)
    eps = emissivity(layout)
    eps = eps * (1 + cam.texture * ndi.gaussian_filter(rng.standard_normal(eps.shape), 1.5) / 0.19)
    # lens distortion: warp the transform's input coordinates radially
    u, v = cam.coords()
    r2 = (u ** 2 + v ** 2) / max((u ** 2 + v ** 2).max(), 1e-30)
    ud, vd = u * (1 + cam.distortion * r2), v * (1 + cam.distortion * r2)
    X, Y = T.apply(ud, vd)
    sig = np.hypot(cam.true_psf_sigma, 0.4 * cam.pitch * T.scale) / layout.dx
    N0, N1 = eps.shape
    rows, cols = Y / layout.dx + (N0 - 1) / 2, X / layout.dx + (N1 - 1) / 2

    def sample(img, cval):
        return ndi.map_coordinates(ndi.gaussian_filter(img, sig, mode="nearest"), [rows, cols],
                                   order=1, mode="constant", cval=cval)

    shade = (1 - cam.vignetting * r2) * (1 + cam.gradient * (u + 0.5 * v) / np.abs(u).max())
    static = sample(eps, EPS_DIELECTRIC) * shade
    lockin = sample(eps * dT, 0.0) * shade
    lockin = lockin / max(lockin.max(), 1e-30)
    static = static + cam.static_noise * rng.standard_normal(static.shape)
    lockin = lockin + cam.lockin_noise * rng.standard_normal(lockin.shape)

    return static, lockin


def _ncc(a, b):
    a = a - a.mean(); b = b - b.mean()

    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))


def _phase_corr(a, b):
    """Integer shift d (rows, cols) maximising correlation of a(x) with b(x + d)."""
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A = np.fft.fft2((a - a.mean()) * w)
    B = np.fft.fft2((b - b.mean()) * w)
    R = A * np.conj(B)
    r = np.fft.ifft2(R / (np.abs(R) + 1e-12)).real
    p = np.array(np.unravel_index(np.argmax(r), r.shape))
    p = np.where(p > np.array(a.shape) // 2, p - np.array(a.shape), p)

    return -p, float(r.max())


def register(static: np.ndarray, layout: Layout, cam: IRCamera = IRCamera(), thetas=np.deg2rad(np.arange(-8, 8.1, 1.0)),
             scales=np.arange(0.85, 1.151, 0.025), refine: bool = True):
    """Estimate the camera-to-chip similarity from a static IR image."""
    eps = emissivity(layout)
    dx = layout.dx
    blurred = {}
    best = []
    for s in scales:
        sig = np.hypot(cam.psf_sigma, 0.4 * cam.pitch * s) / dx
        if round(sig, 2) not in blurred:
            blurred[round(sig, 2)] = ndi.gaussian_filter(eps, sig, mode="nearest")

        img = blurred[round(sig, 2)]
        for th in thetas:
            T0 = Similarity(th, s, 0.0, 0.0)
            model = render(img, dx, T0, cam, cval=EPS_DIELECTRIC, blur=False)
            d, _ = _phase_corr(static, model)
            # model(x + d) ~ static(x): translate the camera footprint by d pixels
            du, dv = d[1] * cam.pitch, d[0] * cam.pitch
            c, sn = np.cos(th), np.sin(th)
            for sign in (1, -1):
                T = Similarity(th, s, sign * s * (c * du - sn * dv), sign * s * (sn * du + c * dv))
                score = _ncc(static, render(img, dx, T, cam, cval=EPS_DIELECTRIC, blur=False))
                best.append((score, T))

    best.sort(key=lambda r: -r[0])
    T = best[0][1]
    if not refine:
        return T, best[0][0]

    scale_vec = np.array([np.deg2rad(0.5), 0.01, cam.pitch, cam.pitch])

    def loss(x):
        Tx = Similarity(*(x * scale_vec))

        return -_ncc(static, render(eps, dx, Tx, cam, cval=EPS_DIELECTRIC))

    results = []
    for score, T0 in best[:3]:
        r = minimize(loss, T0.as_array() / scale_vec, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-6, maxiter=600))
        results.append((r.fun, Similarity(*(r.x * scale_vec))))

    results.sort(key=lambda r: r[0])

    return results[0][1], -results[0][0]


def registration_error(T_est: Similarity, T_true: Similarity, cam: IRCamera = IRCamera()) -> float:
    """RMS displacement [m] over the camera's field between two transforms."""
    u, v = cam.coords()
    X1, Y1 = T_est.apply(u, v)
    X2, Y2 = T_true.apply(u, v)

    return float(np.sqrt(np.mean((X1 - X2) ** 2 + (Y1 - Y2) ** 2)))


def hot_spot(static: np.ndarray, lockin: np.ndarray, T: Similarity, cam: IRCamera = IRCamera(),
             frac: float = 0.6):
    """Hot-spot location in chip coordinates [m] and its peak (emissivity-corrected).

    Lock-in / static cancels emissivity. The location is the centroid of the
    pixels above ``frac`` x peak, in the connected blob around the peak.
    """
    ratio = ndi.gaussian_filter(lockin, 1.0) / np.clip(ndi.gaussian_filter(static, 1.0), 0.05, None)
    pk = np.unravel_index(np.argmax(ratio), ratio.shape)
    lab, _ = ndi.label(ratio > frac * ratio[pk])
    blob = lab == lab[pk]
    w = ratio * blob
    i = (w * np.arange(ratio.shape[0])[:, None]).sum() / w.sum()
    j = (w * np.arange(ratio.shape[1])[None, :]).sum() / w.sum()
    u = (j - (cam.shape[1] - 1) / 2) * cam.pitch
    v = (i - (cam.shape[0] - 1) / 2) * cam.pitch
    X, Y = T.apply(u, v)

    return (X, Y), float(ratio[pk]), ratio


def chip_to_fov_px(X, Y, layout: Layout):
    """Chip metres -> (row, col) pixel in the FOV image."""
    N0, N1 = layout.shape
    m = layout.margin

    return Y / layout.dx + (N0 - 1) / 2 - m, X / layout.dx + (N1 - 1) / 2 - m
