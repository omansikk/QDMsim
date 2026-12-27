"""Stand-alone denoising of a stitched vector field map B (3, ny, nx).

* ``harmonic``: above the chip the field is source-free, so Bx, By and Bz
  are three views of one scalar: Bx(k) = -i kx/k Bz(k), By(k) = -i ky/k Bz(k).
  A weighted least-squares fit of the model (with per-component offsets)
  keeps the part of the noise that is consistent across components and drops
  the rest. It also fills masked pixels (scratches) from the other components
  and from the field's analytic continuation.

* ``wiener``: harmonic projection plus a radial Wiener filter on its Bz,
  with signal and noise power estimated from the data itself (noise from the
  high-k plateau). It also fills masked pixels properly: the projection alone
  leaves them poorly determined, because nothing limits their bandwidth.

* ``tv``: weighted total-variation (ROF) per component, Chambolle-Pock, with
  strength set by the discrepancy principle (residual chi^2 = number of valid data).
  Can result in staircases or flats with non-piecewise-constant images.

* ``bm3d``: block-matching 3D collaborative filtering on sigma-normalised
  components. Copies patches across the image, so in principle it can paste
  structure where it doesn't belong.

* Learned: ``qdmsim.learn.n2n``.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator

from .field import crop, kgrid
from .processing import inpaint
from .reconstruct import _cg


def _weights(sigma):
    ok = np.isfinite(sigma)
    return np.where(ok, 1.0 / np.where(ok, sigma, 1.0), 0.0)


def _riesz(shape, dx):
    kx, ky, k = kgrid(shape, dx)
    ks = np.where(k == 0, 1.0, k)
    return [-1j * kx / ks, -1j * ky / ks, np.ones(shape)], k


def harmonic(B, sigma, dx, pad: int = 64, kmax: float | None = None, eps: float = 1e-6,
             maxiter: int = 3000, tol: float = 1e-7, return_scalar: bool = False):
    """Closest source-free field to B in the weighted least-squares sense.

    Fits a scalar u (the Bz of the model) on a grid padded by
    ``pad`` adds pixels to the FOV, to allow sources from outside.
    ``kmax`` [rad/m] optionally restricts u to |k| < kmax.
    ``eps`` is a small ridge (relative to the mean weight) that pins
    u where no data constrain it (deep in the padding).

    Returns (B_hat, offsets) with B_hat (3, ny, nx) without the offsets,
    i.e. comparable to the true field up to the per-component constant.
    """
    ny, nx = B.shape[1:]
    shape = (ny + 2 * pad, nx + 2 * pad)
    R, k = _riesz(shape, dx)
    M = np.ones(shape) if kmax is None else (k < kmax).astype(float)
    w2 = _weights(sigma) ** 2
    b = np.where(np.isfinite(sigma), B, 0.0)
    s = np.sqrt(w2.reshape(3, -1).sum(axis=1)).clip(1e-30)
    ridge = eps * float(w2[w2 > 0].mean())
    ng = shape[0] * shape[1]

    def A(u):
        U = np.fft.fft2(u) * M

        return np.stack([crop(np.fft.ifft2(r * U).real, pad) for r in R])

    def At(r_):
        acc = np.zeros(shape, complex)
        for r, rc in zip(R, r_):
            acc += np.conj(r) * np.fft.fft2(np.pad(rc, pad))

        return np.fft.ifft2(acc * M).real

    def matvec(x):
        u, c = x[:ng].reshape(shape), x[ng:] / s
        r = w2 * (A(u) + c[:, None, None])

        return np.r_[(At(r) + ridge * u).ravel(), r.reshape(3, -1).sum(axis=1) / s]

    rhs = np.r_[At(w2 * b).ravel(), (w2 * b).reshape(3, -1).sum(axis=1) / s]
    x, _ = _cg(LinearOperator((ng + 3, ng + 3), matvec=matvec), rhs, rtol=tol, maxiter=maxiter, what="harmonic")
    u, c = x[:ng].reshape(shape), x[ng:] / s
    Bh = A(u)

    return (Bh, c, u) if return_scalar else (Bh, c)



def radial_profile(P, k, nbins=80):
    edges = np.linspace(0, k.max() * (1 + 1e-9), nbins + 1)
    idx = np.digitize(k.ravel(), edges) - 1
    cnt = np.bincount(idx, minlength=nbins)[:nbins]
    prof = np.bincount(idx, P.ravel(), minlength=nbins)[:nbins] / np.maximum(cnt, 1)

    return prof, idx.reshape(k.shape), edges


def wiener(B, sigma, dx, pad: int = 64, noise_frac: float = 0.25, Bh=None, **kw):
    """Harmonic projection, then a radial Wiener filter on its Bz.

    Bz of the projected field is inpainted over masked pixels, ramp-padded,
    and filtered with G(k) = max(P(k) - N, 0) / P(k), where P is its radially
    averaged power and N the noise power, taken as the median of P over the
    top ``noise_frac`` of |k|. The same radial filter is applied to Bx and By.
    A radial filter commutes with the harmonic relation, so the output stays
    source-free (up to edge effects of the padding).
    ``Bh``: a pre-computed harmonic projection.

    Returns (B_hat, offsets, info).
    """
    from .reconstruct import _pad_field

    c = None
    if Bh is None:
        Bh, c = harmonic(B, sigma, dx, pad=pad, **kw)

    valid = np.isfinite(sigma).all(axis=0)
    bz = inpaint(Bh[2], valid)
    U = np.fft.fft2(_pad_field(bz, pad))
    _, _, k = kgrid(U.shape, dx)
    prof, idx, edges = radial_profile(np.abs(U) ** 2, k)
    kc = 0.5 * (edges[1:] + edges[:-1])
    N = float(np.median(prof[kc > (1 - noise_frac) * kc.max()]))
    G = np.clip((prof - N) / np.maximum(prof, 1e-300), 0, 1)
    G[0] = 1.0
    Gk = G[np.clip(idx, 0, len(G) - 1)]
    out = np.empty_like(Bh)
    for comp in range(3):
        x = inpaint(Bh[comp], valid)
        m = x.mean()
        out[comp] = crop(np.fft.ifft2(np.fft.fft2(_pad_field(x, pad)) * Gk).real, pad) + m

    k_half = float(kc[np.argmax(G < 0.5)]) if (G < 0.5).any() else float(kc[-1])

    return out, c, dict(noise_power=N, k_half=k_half)


def _grad(a):
    gy = np.zeros_like(a); gx = np.zeros_like(a)
    gy[:-1] = a[1:] - a[:-1]
    gx[:, :-1] = a[:, 1:] - a[:, :-1]

    return gy, gx


def _div(py, px):
    d = np.zeros_like(py)
    d[:-1] += py[:-1]; d[1:] -= py[:-1]
    d[:, :-1] += px[:, :-1]; d[:, 1:] -= px[:, :-1]

    return d


def tv_rof(b, w, lam, iters: int = 300):
    """min_x 0.5 sum w^2 (x - b)^2 + lam TV(x)  (isotropic TV), Chambolle-Pock.

    Pixels with w = 0 are filled by the TV term alone.
    """
    x = b.copy(); xb = x.copy()
    py = np.zeros_like(b); px = np.zeros_like(b)
    L = np.sqrt(8.0)
    tau = sigma_ = 1.0 / L
    w2 = w ** 2
    for _ in range(iters):
        gy, gx = _grad(xb)
        py += sigma_ * gy; px += sigma_ * gx
        nrm = np.maximum(1.0, np.hypot(py, px) / lam)
        py /= nrm; px /= nrm
        x_old = x
        v = x + tau * _div(py, px)
        x = (v + tau * w2 * b) / (1 + tau * w2)
        xb = 2 * x - x_old

    return x


def tv(B, sigma, iters: int = 300, target: float = 1.0, lam_range=(1e-3, 1e2), steps: int = 14):
    """Per-component TV with lam from the discrepancy principle.

    ``lam`` is in units of sigma (data are sigma-normalised inside), searched by bisection
    in log space for mean w^2 (x - b)^2 = ``target`` over valid pixels.
    Returns (B_hat, info).
    """
    w = _weights(sigma)
    out = np.empty_like(B)
    lams = []
    for c in range(3):
        ok = w[c] > 0
        m = B[c][ok].mean()
        s0 = float(np.median(1 / w[c][ok]))          # work in units of a typical sigma
        b = np.where(ok, B[c] - m, 0.0) / s0
        wn = w[c] * s0
        lo, hi = np.log(lam_range[0]), np.log(lam_range[1])
        best = None
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            x = tv_rof(b, wn, np.exp(mid), iters)
            chi = float(((wn * (x - b)) ** 2)[ok].mean())
            if best is None or abs(np.log(chi / target)) < abs(np.log(best[2] / target)):
                best = (x, np.exp(mid), chi)
            if chi > target:
                hi = mid
            else:
                lo = mid
        out[c] = best[0] * s0 + m
        lams.append(best[1])
    return out, dict(lam=lams)


# ------------------------------------------------------------------- BM3D ---

def bm3d_denoise(B, sigma, valid=None):
    """BM3D on each component after dividing by its noise map (unit noise).

    Masked pixels are inpainted first (BM3D doesn't handle missing data).
    Returns (B_hat, info). Needs ``pip install bm3d``.
    """
    import bm3d as _bm3d

    ok = np.isfinite(sigma) if valid is None else np.broadcast_to(valid, sigma.shape)
    out = np.empty_like(B)
    for c in range(3):
        sg = np.where(ok[c], sigma[c], np.nan)
        sg = inpaint(np.nan_to_num(sg, nan=np.nanmedian(sg)), ok[c])
        z = inpaint(np.where(ok[c], B[c], 0.0), ok[c])
        m = z.mean()
        out[c] = np.asarray(_bm3d.bm3d((z - m) / sg, sigma_psd=1.0)) * sg + m

    return out, {}


# ---------------------------------------------------------------- metrics ---

def remove_offsets(X, ref, valid):
    """Subtract the per-component mean difference to ``ref`` over valid pixels."""
    out = X.copy()
    for c in range(3):
        out[c] -= (X[c] - ref[c])[valid].mean()

    return out


def whiteness(r, valid, dx, nbins: int = 30):
    """Radial power spectrum of a residual map, normalised to mean 1, and the
    ratio of its low-k (lowest third) to high-k (top third) power.
    White noise gives ~1."""
    rr = np.where(valid, r - r[valid].mean(), 0.0)
    P = np.abs(np.fft.fft2(rr)) ** 2
    _, _, k = kgrid(r.shape, dx)
    prof, _, edges = radial_profile(P, k, nbins)
    prof = prof[1:]
    prof = prof / prof.mean()
    n = len(prof) // 3

    return prof, float(prof[:n].mean() / prof[-n:].mean())


def correlation_length(img, valid):
    """Distance [px] at which the autocorrelation of ``img`` drops to 1/e."""
    a = np.where(valid, img - img[valid].mean(), 0.0)
    F = np.fft.fft2(a)
    ac = np.fft.ifft2(np.abs(F) ** 2).real
    ac /= ac[0, 0]
    ny, nx = a.shape
    yy, xx = np.meshgrid(np.fft.fftfreq(ny) * ny, np.fft.fftfreq(nx) * nx, indexing="ij")
    r = np.hypot(yy, xx).round().astype(int)
    prof = np.bincount(r.ravel(), ac.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    below = np.nonzero(prof < np.exp(-1))[0]

    return float(below[0]) if below.size else float("nan")
