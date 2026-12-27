"""B -> J reconstruction: three classical baselines plus a layout-aware solver.

All methods estimate the stream function g on a zero-padded grid and return
J = curl(g z_hat) cropped to the field of view.

* ``fourier``   : direct Bz inversion with a Hann low-pass window (Roth 1989).
* ``tikhonov``  : Bz-only Wiener/Tikhonov filter, penalising ||J||^2.
* ``iterative`` : weighted least squares on all three components with CG.
                  Handles masked pixels, non-uniform noise, the finite field of
                  view and unknown per-component offsets. An optional layout
                  prior penalises current outside the designed metal.

Yhe Fourier cutoff is where the data spectrum meets the noise floor.
Tikhonov strength comes from generalised cross-validation (GCV), taking the smoothest lambda within 0.3 %
of the GCV minimum (the exact minimum is unreliable on flat curves).
Uncertainty for the iterative solver comes from randomise-then-optimise samples,
which are exact posterior samples for this linear-Gaussian model.
"""
from __future__ import annotations

from dataclasses import dataclass

import warnings

import numpy as np
import scipy.ndimage as ndi
from scipy.sparse.linalg import LinearOperator, cg

from .field import MU0, crop, current_from_g_k, height_stack, kgrid, transfer


def _pad_field(img, pad):
    """Remove the mean and pad with a linear ramp to zero (limits edge ringing)."""
    return np.pad(img - img.mean(), pad, mode="linear_ramp", end_values=0)



def noise_floor_cutoff(b, k, floor, factor=2.0, nbins=200):
    """Smallest k where the radially averaged power of b drops below factor x
    the white-noise floor. Beyond it, the data hold mostly noise."""
    edges = np.linspace(0, k.max(), nbins + 1)
    idx = np.clip(np.digitize(k.ravel(), edges) - 1, 0, nbins - 1)
    P = np.bincount(idx, (np.abs(b) ** 2).ravel(), nbins) / np.maximum(np.bincount(idx, minlength=nbins), 1)
    below = np.nonzero(P[1:] < factor * floor)[0]

    return edges[below[0] + 1] if below.size else edges[-1]


def hann(k, kc):
    return np.where(k < kc, 0.5 * (1 + np.cos(np.pi * k / kc)), 0.0)


def fourier(Bz, dx, standoff, sigma, kc=None, pad=64):
    """Windowed direct inversion of Bz. Returns (J, kc)."""
    b = np.fft.fft2(_pad_field(Bz, pad))
    kx, ky, k = kgrid(b.shape, dx)
    H = transfer(k, standoff)
    Hs = np.where(H == 0, 1.0, H)
    n_data = Bz.size
    if kc is None:
        kc = noise_floor_cutoff(b, k, n_data * sigma ** 2)

    g = np.where(H == 0, 0.0, b / Hs) * hann(k, kc)
    return crop(current_from_g_k(g, dx), pad), kc



def tikhonov(Bz, dx, standoff, sigma, lam=None, pad=64, noise_samples=16, gcv_tol=0.003):
    """g = H b / (H^2 + lam sigma^2 k^2).

    Returns (J, lam, stds) where stds holds the per-component
    ``posterior_std`` and ``noise_std`` (see below) of J.
    """
    b = np.fft.fft2(_pad_field(Bz, pad))
    kx, ky, k = kgrid(b.shape, dx)
    H = transfer(k, standoff)

    def filt(lam_):
        return H ** 2 + lam_ * sigma ** 2 * k ** 2

    if lam is None:
        # generalised cross-validation over a log grid, refined once
        N = b.size

        def gcv(lam_):
            f = np.where(k == 0, 0.0, H ** 2 / np.where(k == 0, 1, filt(lam_)))
            r = (np.abs((1 - f) * b) ** 2).sum() / N

            return N * r / (N - f.sum()) ** 2

        grid = 10.0 ** np.arange(-8, 4, 0.125)
        g = np.array([gcv(l) for l in grid])
        # GCV curves are often flat towards weak regularisation; the exact
        # minimum can then sit far into the under-smoothed region (seen on
        # random chips at 10 um: map error 1.9 instead of 0.5). Take the
        # strongest lambda whose GCV is within ``gcv_tol`` of the minimum.
        lam = grid[np.nonzero(g <= g.min() * (1 + gcv_tol))[0].max()]

    D = np.where(k == 0, 1.0, filt(lam))
    g = np.where(k == 0, 0.0, H * b / D)
    J = crop(current_from_g_k(g, dx), pad)
    # Two different spreads:
    #  * posterior_std (closed form, stationary): includes detail the data
    #    cannot pin down, so it is large at the pixel scale.
    #  * noise_std: sampling std of this estimator under white data noise needed by the z test.
    #    The ramp padding and mean removal make the operator non-shift-invariant, so this is estimated by
    #    propagating ``noise_samples`` noise draws (median over the FOV centre).
    N = b.size
    post = [(sigma ** 2 / N) * np.where(k == 0, 0, kk ** 2 / D).sum() for kk in (ky, kx)]
    filt_g = np.where(k == 0, 0.0, H / D)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(noise_samples):
        nb = np.fft.fft2(_pad_field(sigma * rng.standard_normal(Bz.shape), pad))
        draws.append(crop(current_from_g_k(filt_g * nb, dx), pad))

    noise = np.full(2, np.nan)
    if len(draws) > 1:
        sd = np.std(np.stack(draws), axis=0, ddof=1)
        ny, nx = Bz.shape
        noise = np.median(sd[:, ny // 4:3 * ny // 4, nx // 4:3 * nx // 4], axis=(1, 2))

    return J, lam, {"posterior_std": np.sqrt(post), "noise_std": noise}


@dataclass
class Problem:
    """Measured field and everything the iterative solver needs to know."""
    B: np.ndarray        # (3, ny, nx) [T]
    sigma: np.ndarray    # (3, ny, nx) [T], inf where invalid
    dx: float
    standoff: float      # [m]; or a (ny, nx) map for a tilted/bowed sensor
    pad: int = 48
    thickness: float = 0.0   # NV layer thickness [m]; 0 = a single plane


def _cg(A, b, x0=None, rtol=1e-5, maxiter=1000, what="solve"):
    """CG that warns if it stops early.

    The plain least-squares problem is ill-conditioned (due to physics: exp(-kd)),
    so its residual can stall around 1e-5 while the solution no longer changes.
    """
    x, info = cg(A, b, x0=x0, rtol=rtol, maxiter=maxiter)
    if info > 0:
        r = np.linalg.norm(A.matvec(x) - b) / max(np.linalg.norm(b), 1e-300)
        if r > 10 * rtol:
            warnings.warn(f"{what}: CG stopped after {info} iterations at relative residual {r:.1e}",
                          RuntimeWarning, stacklevel=3)

    return x, info


def _to_padded(mask, shape, fov_shape):
    """Centre a support mask on the solver grid.

    A FOV-sized mask leaves everything outside the FOV free (True).
    A larger mask (e.g. FOV plus the layout's margin) is padded with False.
    """
    py, px = (shape[0] - mask.shape[0]) // 2, (shape[1] - mask.shape[1]) // 2
    if py < 0 or px < 0:
        raise ValueError("support mask is larger than the solver grid")

    fill = tuple(mask.shape) == tuple(fov_shape)

    return np.pad(mask, ((py, py), (px, px)), constant_values=fill)


class _Ops:
    def __init__(self, prob: Problem, out_of_metal=None):
        self.p = prob
        ny, nx = prob.B.shape[1:]
        self.shape = (ny + 2 * prob.pad, nx + 2 * prob.pad)
        kx, ky, k = kgrid(self.shape, prob.dx)
        ks = np.where(k == 0, 1.0, k)
        def comps(d):
            H = transfer(k, d, prob.thickness)

            return [-1j * kx / ks * H, -1j * ky / ks * H, H]    # g -> Bx, By, Bz

        self.stack = None
        if np.ndim(prob.standoff):
            # variable standoff: B is a per-pixel linear interpolation between
            # fields evaluated on a stack of heights (still linear in g)
            h, W = height_stack(np.asarray(prob.standoff), 0.5e-6)
            self.stack = (W, [comps(hj) for hj in h])
            self.T = comps(float(np.mean(prob.standoff)))

        else:
            self.T = comps(prob.standoff)

        self.Jt = [1j * ky, -1j * kx]
        self.w = np.where(np.isfinite(prob.sigma), 1.0 / np.where(np.isfinite(prob.sigma), prob.sigma, 1), 0.0)
        self.ng = self.shape[0] * self.shape[1]
        self.out = out_of_metal

    def A(self, g):
        G = np.fft.fft2(g)
        if self.stack is not None:
            W, Ts = self.stack

            return sum(w * np.stack([crop(np.fft.ifft2(T * G).real, self.p.pad) for T in Tj]) for w, Tj in zip(W, Ts))

        return np.stack([crop(np.fft.ifft2(T * G).real, self.p.pad) for T in self.T])

    def At(self, r):
        acc = np.zeros(self.shape, complex)
        if self.stack is not None:
            W, Ts = self.stack
            for w, Tj in zip(W, Ts):
                for T, rc in zip(Tj, r):
                    acc += np.conj(T) * np.fft.fft2(np.pad(w * rc, self.p.pad))

            return np.fft.ifft2(acc).real

        for T, rc in zip(self.T, r):
            acc += np.conj(T) * np.fft.fft2(np.pad(rc, self.p.pad))

        return np.fft.ifft2(acc).real

    def J(self, g):
        G = np.fft.fft2(g)

        return np.stack([np.fft.ifft2(T * G).real for T in self.Jt])

    def Jtr(self, j):
        acc = sum(np.conj(T) * np.fft.fft2(jc) for T, jc in zip(self.Jt, j))

        return np.fft.ifft2(acc).real


def iterative(prob: Problem, lam: float, noise=None, prior_noise=None,
              maxiter: int = 1000, tol: float = 1e-5, return_g: bool = False):
    """Solve min ||W(Ag + c - b)||^2 + lam ||J||^2 over g and offsets c.

    ``noise`` / ``prior_noise``: perturbations for randomise-then-optimise.
    Returns (J, offsets c), or (J, c, g) with ``return_g``.
    """
    ops = _Ops(prob)
    pad = prob.pad
    w2 = ops.w ** 2
    s = np.sqrt(w2.reshape(3, -1).sum(axis=1)).clip(1e-30)  # offset scaling

    b = np.where(np.isfinite(prob.sigma), prob.B, 0.0)
    if noise is not None:
        b = b + noise

    def split(x):
        return x[:ops.ng].reshape(ops.shape), x[ops.ng:] / s

    def matvec(x):
        g, c = split(x)
        r = w2 * (ops.A(g) + c[:, None, None])
        hg = ops.At(r) + lam * ops.Jtr(ops.J(g))
        hc = r.reshape(3, -1).sum(axis=1) / s

        return np.r_[hg.ravel(), hc]

    rhs_g = ops.At(w2 * b)
    if prior_noise is not None:
        rhs_g = rhs_g + ops.Jtr(np.sqrt(lam) * prior_noise)

    rhs = np.r_[rhs_g.ravel(), (w2 * b).reshape(3, -1).sum(axis=1) / s]
    n = ops.ng + 3
    x, info = _cg(LinearOperator((n, n), matvec=matvec), rhs, rtol=tol, maxiter=maxiter, what="iterative")
    g, c = split(x)
    J = crop(ops.J(g), pad)

    return (J, c, g) if return_g else (J, c)


def posterior_samples(prob: Problem, lam: float, n: int = 8, seed: int = 0,
                      solver=None, include_prior: bool = True, **kw):
    """Randomise-then-optimise samples of J; returns (mean, std, samples).

    With ``include_prior`` (default) these are posterior samples.
    With ``include_prior=False`` only the data noise is perturbed.
    The spread is then the sampling noise of the estimator itself.

    ``solver`` is ``iterative`` (default) or ``layout_constrained``; extra
    keyword arguments are passed on to it.
    """
    solver = solver or iterative
    rng = np.random.default_rng(seed)
    ops = _Ops(prob)
    sig = np.where(np.isfinite(prob.sigma), prob.sigma, 0.0)
    out = []
    for _ in range(n):
        e = sig * rng.standard_normal(prob.B.shape)
        eta = rng.standard_normal((2,) + ops.shape) if include_prior else None
        J, _ = solver(prob, lam, noise=e, prior_noise=eta, **kw)
        out.append(J)

    S = np.stack(out)

    return S.mean(axis=0), S.std(axis=0, ddof=1), S



def _grad(g):
    """Forward-difference gradient (per pixel), zero at the far edge."""
    return np.stack([np.diff(g, axis=0, append=g[-1:, :]), np.diff(g, axis=1, append=g[:, -1:])])


def _grad_T(d):
    """Adjoint of ``_grad``."""
    dy, dx_ = d
    out = np.zeros_like(dy)
    out[:-1, :] -= dy[:-1, :]
    out[1:, :] += dy[:-1, :]
    out[:, :-1] -= dx_[:, :-1]
    out[:, 1:] += dx_[:, :-1]

    return out


def curl_fd(g, dx):
    """J = (dg/dy, -dg/dx) with central differences, in A/m."""
    gy, gx = np.gradient(g, dx)

    return np.stack([gy, -gx])


def layout_constrained(prob: Problem, lam: float, support: np.ndarray,
                       noise=None, prior_noise=None, maxiter: int = 1000, tol: float = 1e-7,
                       return_g: bool = False, dilate: int = 1, state: dict | None = None):
    """Reconstruct J allowing current only on the design's metal.

    ``support``: bool mask of metal, on the FOV grid or on a larger grid
    centred on it (e.g. ``Layout.metal`` including its margin).

    ``state``: a dict for warm starts across related solves (e.g. a scan over standoff):
    the previous solution is read from and written to ``state["x"]``.
    Returns (J, offsets c), or (J, c, g) with ``return_g``.
    """
    ops = _Ops(prob)
    pad = prob.pad
    sup = _to_padded(support, ops.shape, prob.B.shape[1:])
    if dilate:
        sup = ndi.binary_dilation(sup, iterations=dilate)

    labels, nreg = ndi.label(~sup)
    outer = labels[0, 0]
    regions = [r for r in range(1, nreg + 1) if r != outer]
    sizes = np.array([(labels == r).sum() for r in regions], dtype=float)
    rscale = 1.0 / np.sqrt(np.maximum(sizes, 1.0))
    ns, nr = int(sup.sum()), len(regions)
    lab_flat = labels.ravel()

    w2 = ops.w ** 2
    s = np.sqrt(w2.reshape(3, -1).sum(axis=1)).clip(1e-30)

    def to_g(x):
        g = np.zeros(ops.shape)
        g[sup] = x[:ns]
        if nr:
            lut = np.zeros(nreg + 1)
            lut[regions] = x[ns:ns + nr] * rscale
            g += lut[labels]

        return g

    def from_g(h):
        out = np.empty(ns + nr)
        out[:ns] = h[sup]
        if nr:
            sums = np.bincount(lab_flat, h.ravel(), minlength=nreg + 1)
            out[ns:] = sums[regions] * rscale

        return out

    def matvec(x):
        g = to_g(x[:ns + nr])
        c = x[ns + nr:] / s
        r = w2 * (ops.A(g) + c[:, None, None])
        h = ops.At(r) + lam * _grad_T(_grad(g)) / prob.dx ** 2

        return np.r_[from_g(h), r.reshape(3, -1).sum(axis=1) / s]

    b = np.where(np.isfinite(prob.sigma), prob.B, 0.0)
    if noise is not None:
        b = b + noise

    h = ops.At(w2 * b)
    if prior_noise is not None:
        h = h + np.sqrt(lam) * _grad_T(prior_noise) / prob.dx

    rhs = np.r_[from_g(h), (w2 * b).reshape(3, -1).sum(axis=1) / s]
    n = ns + nr + 3
    x0 = state.get("x") if state is not None else None
    x0 = x0 if x0 is not None and x0.shape == (n,) else None
    x, info = _cg(LinearOperator((n, n), matvec=matvec), rhs, x0=x0, rtol=tol, maxiter=maxiter, what="layout_constrained")
    if state is not None:
        state["x"] = x

    g = to_g(x[:ns + nr])
    J = crop(curl_fd(g, prob.dx), pad)
    c = x[ns + nr:] / s

    return (J, c, g) if return_g else (J, c)


def fourier_xy(Bx, By, dx, standoff, sigma, kc=None, pad=64):
    """Direct inversion from the in-plane components (the paper's F_XY).

    For a sheet current, Bx(k) = (mu0/2) e^{-kd} Jy(k) and By(k) = -(mu0/2) e^{-kd} Jx(k).
    No division by k, so it behaves better than Bz-only inversion at small standoff.
    Cutoff: noise floor of Bx, By.
    Returns (J, kc).
    """
    bx = np.fft.fft2(_pad_field(Bx, pad))
    by = np.fft.fft2(_pad_field(By, pad))
    _, _, k = kgrid(bx.shape, dx)
    if kc is None:
        floor = Bx.size * sigma ** 2
        kc = min(noise_floor_cutoff(bx, k, floor), noise_floor_cutoff(by, k, floor))

    G = 0.5 * MU0 * np.exp(-k * standoff)
    W = hann(k, kc)
    Jx = np.fft.ifft2(-by / G * W).real
    Jy = np.fft.ifft2(bx / G * W).real

    return crop(np.stack([Jx, Jy]), pad), kc



def _fd_grad(a):
    """Forward differences with replicated edge (zero gradient at the far edge)."""
    return np.diff(a, axis=0, append=a[-1:, :]), np.diff(a, axis=1, append=a[:, -1:])


def _fd_grad_T(gy, gx):
    out = np.zeros_like(gy)
    out[:-1, :] -= gy[:-1, :]
    out[1:, :] += gy[:-1, :]
    out[:, :-1] -= gx[:, :-1]
    out[:, 1:] += gx[:, :-1]

    return out


def tv(prob: Problem, lam: float, components=(2,), eps: float | None = None,
       outer: int = 12, inner: int = 120, g0=None, return_g: bool = False):
    """Total-variation regularised reconstruction (cf. arXiv:2402.17781).

    min_g  sum_c ||W_c (A_c g + c_c - b_c)||^2 + lam * sum_px sqrt(|grad Jx|^2 + |grad Jy|^2 + eps^2)

    with J = curl g, so J is exactly divergence-free. TV favours piecewise-constant current,
    i.e. uniform flow in a trace with sharp edges. It is solved by iteratively reweighted
    least squares (lagged diffusivity), with CG inner solves warm-started from the previous iterate.
    ``components`` picks which field components enter the fit: (2,) is Bz only, as in the paper.
    ``lam`` is in the same units as the Tikhonov lambda times |grad J| / |J|, so choose it with ``tv_lcurve``.
    Returns (J, offsets), or (J, offsets, g) with ``return_g``.
    """
    if np.ndim(prob.standoff):
        raise NotImplementedError("tv() assumes a single standoff")

    ops = _Ops(prob)
    pad = prob.pad
    comp = list(components)
    w2 = ops.w[comp] ** 2
    nC = len(comp)
    s = np.sqrt(w2.reshape(nC, -1).sum(axis=1)).clip(1e-30)
    b = np.where(np.isfinite(prob.sigma[comp]), prob.B[comp], 0.0)
    T = [ops.T[c] for c in comp]

    def A(g):
        G = np.fft.fft2(g)

        return np.stack([crop(np.fft.ifft2(t * G).real, pad) for t in T])

    def At(r):
        acc = np.zeros(ops.shape, complex)
        for t, rc in zip(T, r):
            acc += np.conj(t) * np.fft.fft2(np.pad(rc, pad))

        return np.fft.ifft2(acc).real

    # scale of grad J for eps: typical |J| per pixel from a quick estimate
    g = np.zeros(ops.shape) if g0 is None else g0.copy()
    c = np.zeros(nC)
    rhs_c = (w2 * b).reshape(nC, -1).sum(axis=1) / s
    rhs_g = At(w2 * b)
    x = np.r_[g.ravel(), c * s]
    for it in range(outer):
        Jg = ops.J(g)
        gy0, gx0 = _fd_grad(Jg[0])
        gy1, gx1 = _fd_grad(Jg[1])
        mag = np.sqrt(gy0 ** 2 + gx0 ** 2 + gy1 ** 2 + gx1 ** 2)
        e = eps if eps is not None else max(1e-3 * mag.max(), 1e-12)
        wt = 1.0 / np.sqrt(mag ** 2 + e ** 2)   # lagged diffusivity weights

        def matvec(xv):
            gv = xv[:ops.ng].reshape(ops.shape)
            cv = xv[ops.ng:] / s
            r = w2 * (A(gv) + cv[:, None, None])
            Jv = ops.J(gv)
            reg = []
            for comp_ in Jv:
                gy, gx = _fd_grad(comp_)
                reg.append(_fd_grad_T(wt * gy, wt * gx))

            hg = At(r) + 0.5 * lam * ops.Jtr(np.stack(reg))

            return np.r_[hg.ravel(), r.reshape(nC, -1).sum(axis=1) / s]

        n = ops.ng + nC
        x, _ = cg(LinearOperator((n, n), matvec=matvec), np.r_[rhs_g.ravel(), rhs_c], x0=x, rtol=1e-6, maxiter=inner)
        g = x[:ops.ng].reshape(ops.shape)

    J = crop(ops.J(g), pad)
    c = x[ops.ng:] / s

    return (J, c, g) if return_g else (J, c)


def tv_lcurve(prob: Problem, lams, components=(2,), **kw):
    """L-curve over ``lams``: returns (best_lam, rows) with the corner chosen by
    maximum curvature of (log residual, log TV). Warm-starts along the curve,
    from strong to weak regularisation."""
    ops = _Ops(prob)
    comp = list(components)
    rows = []
    g = None
    for lam in sorted(lams, reverse=True):
        J, c, g = tv(prob, lam, components=components, g0=g, return_g=True, **kw)
        Bfit = np.stack([crop(np.fft.ifft2(ops.T[k] * np.fft.fft2(g)).real, prob.pad) for k in comp])
        r = (ops.w[comp] * (Bfit + c[:, None, None] - np.where(np.isfinite(prob.sigma[comp]), prob.B[comp], 0))) ** 2
        tvv = 0.0
        for comp_ in J:
            gy, gx = _fd_grad(comp_)
            tvv += np.sqrt(gy ** 2 + gx ** 2).sum()

        rows.append(dict(lam=lam, residual=float(r.sum()), tv=float(tvv), J=J))

    rows.sort(key=lambda r: r["lam"])
    x = np.log([r["residual"] for r in rows]); y = np.log([r["tv"] for r in rows])
    t = np.log([r["lam"] for r in rows])
    if len(rows) >= 3:
        dx1, dy1 = np.gradient(x, t), np.gradient(y, t)
        dx2, dy2 = np.gradient(dx1, t), np.gradient(dy1, t)
        kappa = (dx1 * dy2 - dy1 * dx2) / (dx1 ** 2 + dy1 ** 2) ** 1.5
        i = int(np.argmax(kappa[1:-1]) + 1)

    else:
        i = 0

    return rows[i]["lam"], rows
