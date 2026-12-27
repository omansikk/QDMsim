"""The sensor-to-chip standoff.

With no prior on J, d is not identifiable: for any d' < d,
the current J' = J filtered by exp(-k (d - d')) produces exactly the same
field at d'. Something has to fix how sharp the current is. Here that is the
layout prior. Optical blur and a finite NV layer thickness are also
low-pass filters, so they are partly degenerate with d.

Estimators
* ``profile``: solve B -> J at each trial d and keep the weighted chi^2 of
  the fit. The minimum is the estimate. The curvature gives an error bar
  (delta chi^2 = 1).

* ``spectral``: (Spector & Grant 1970). Fit the radially averaged power of Bz
  with A k^-beta exp(-2 k d) + noise by a Whittle likelihood.
  No layout needed, but it assumes a shape for the current's spectrum.

* ``fit_plane``: d(x, y) = d0 + ax x + ay y, by alternating a layout-prior
  solve with a Gauss-Newton update of (d0, ax, ay) at fixed g.

* ``fit_to_design``: fit d (and the drive-current scale) so the design's
  predicted field matches the measurement. Unbiased on a healthy chip and
  near the Cramer-Rao bound, because nothing is reconstructed.
  Needs an accurate circuit model.

* ``crlb``: Cramer-Rao bound on d with the current known exactly.

* ``sample_marginal``: randomise-then-optimise samples with d drawn from its
  estimated distribution, so the J error bars include the standoff error.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from .field import kgrid
from .reconstruct import Problem, _Ops, iterative, layout_constrained, posterior_samples


# ----------------------------------------------------------------- helpers ---

def chi2(prob: Problem, g: np.ndarray, c: np.ndarray) -> float:
    """Weighted chi^2 of a fitted stream function g and offsets c."""
    ops = _Ops(prob)
    b = np.where(np.isfinite(prob.sigma), prob.B, 0.0)
    r = ops.w * (ops.A(g) + c[:, None, None] - b)

    return float((r ** 2).sum())


def _solve(prob, solver, lam, support, state=None, **kw):
    if solver == "layout":
        J, c, g = layout_constrained(prob, lam, support, return_g=True, state=state, **kw)

    elif solver == "free":
        J, c, g = iterative(prob, lam, return_g=True, **kw)

    else:
        raise ValueError(f"unknown solver {solver!r}")

    return J, c, g


def profile(prob: Problem, lam: float, support=None, solver: str = "layout", bounds=(0.5e-6, 30e-6),
            d0=None, n_grid: int = 9, xatol=0.01e-6, maxiter: int = 2000, **kw):
    """Profile chi^2 over the (uniform) standoff.

    Each evaluation is a full B -> J solution at that d. First a log-spaced grid
    of ``n_grid`` points over [d0/2.5, 2.5 d0] (or ``bounds``), followed by a bounded
    Brent search between the neighbours of the best grid point, so a noisy or
    multi-modal curve can't trap it in a far-off local minimum.

    Error bar: a parabola through the points near the minimum,
    chi^2 ~ chi2_min + (d - d_hat)^2 / s^2, i.e. delta chi^2 = 1.
    That is the statistical error only. Model mismatch adds a bias.

    Returns dict(d, std, chi2_min, curve=[(d, chi2), ...], J, c, evaluations).
    """
    lo, hi = bounds
    if d0 is not None:
        lo, hi = max(lo, d0 / 2.5), min(hi, 2.5 * d0)

    cache = {}
    state = {}

    def f(d):
        d = float(d)
        if d not in cache:
            p = replace(prob, standoff=d)
            J, c, g = _solve(p, solver, lam, support, state=state if solver == "layout" else None, maxiter=maxiter, **kw)
            cache[d] = (chi2(p, g, c), J, c)

        return cache[d][0]

    grid = np.geomspace(lo, hi, n_grid)
    vals = [f(d) for d in grid]
    i = int(np.argmin(vals))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    res = minimize_scalar(f, bounds=(a, b), method="bounded", options=dict(xatol=xatol))
    d_hat = float(res.x)
    span = max(0.03 * d_hat, 0.05e-6)
    for dd in (d_hat - span, d_hat + span):
        if lo <= dd <= hi:
            f(dd)

    ds = np.array(sorted(cache))
    xs = np.array([cache[d][0] for d in ds])
    near = np.argsort(np.abs(ds - d_hat))[:5]
    std = np.nan
    if len(near) >= 3:
        a2, b2, _ = np.polyfit((ds[near] - d_hat) * 1e6, xs[near], 2)
        if a2 > 0:
            std = 1e-6 / np.sqrt(a2)

    best = min(cache, key=lambda d: cache[d][0])

    return dict(d=d_hat, std=std, chi2_min=cache[best][0], curve=[(d, cache[d][0]) for d in ds],
                J=cache[best][1], c=cache[best][2], evaluations=len(cache))


def chi2_curve(prob: Problem, lam: float, ds, support=None, solver: str = "layout", **kw):
    """chi^2 at each standoff in ``ds`` (for plots of identifiability)."""
    out = []
    state = {}
    for d in ds:
        p = replace(prob, standoff=float(d))
        _, c, g = _solve(p, solver, lam, support, state=state if solver == "layout" else None, **kw)
        out.append(chi2(p, g, c))

    return np.array(out)


# ---------------------------------------------------------------- spectral ---

def radial_power(img: np.ndarray, dx: float, nbins: int = 120):
    """Hann-tapered, radially averaged power spectrum of ``img``.

    Normalised so that white noise of variance s^2 gives power s^2.
    Returns (k_centres, power, counts).
    """
    ny, nx = img.shape
    w = np.outer(np.hanning(ny), np.hanning(nx))
    F = np.fft.fft2((img - img.mean()) * w)
    P = np.abs(F) ** 2 / (w ** 2).sum()
    _, _, k = kgrid(img.shape, dx)
    edges = np.linspace(0, k.max(), nbins + 1)
    idx = np.clip(np.digitize(k.ravel(), edges) - 1, 0, nbins - 1)
    cnt = np.bincount(idx, minlength=nbins)
    pw = np.bincount(idx, P.ravel(), nbins) / np.maximum(cnt, 1)
    kc = np.bincount(idx, k.ravel(), nbins) / np.maximum(cnt, 1)

    return kc, pw, cnt


def spectral(Bz: np.ndarray, dx: float, sigma: float, betas=(0.0,), d_grid=None,
             kmin_bins: int = 3, fit_noise: bool = False):
    """Standoff from the decay of the Bz power spectrum (Whittle likelihood).

    Model: P(k) = A k^-beta exp(-2 k d) + N. beta = 0 is a white current
    (g ~ 1/k, so Bz ~ exp(-kd) up to a constant).
    ``N`` is sigma^2, or fitted with ``fit_noise``.
    ``Bz`` must be gap-free (inpaint first).

    Returns dict(d, beta, std, nll curve over d for the best beta).
    """
    k, P, n = radial_power(Bz, dx)
    ny, nx = Bz.shape
    k_lo = kmin_bins * 2 * np.pi / (min(ny, nx) * dx)
    sel = (n > 0) & (k > k_lo)
    k, P, n = k[sel], P[sel], n[sel]
    d_grid = np.linspace(0.3e-6, 25e-6, 250) if d_grid is None else np.asarray(d_grid)

    def nll_for(d, beta):
        shape = (k * 1e-6) ** (-beta) * np.exp(-2 * k * d)

        def nll_logA(logA, N):
            S = np.exp(logA) * shape + N

            return float((n * (np.log(S) + P / S)).sum())

        def best_A(N):
            r = minimize_scalar(lambda a: nll_logA(a, N), bounds=(np.log(P.max()) - 40,
                                np.log(P.max()) + 40), method="bounded")

            return r.fun, r.x

        if fit_noise:
            r = minimize_scalar(lambda lN: best_A(np.exp(lN))[0], bounds=(np.log(sigma ** 2) - 3,
                                np.log(sigma ** 2) + 3), method="bounded")

            return r.fun

        return best_A(sigma ** 2)[0]

    best = None
    for beta in betas:
        curve = np.array([nll_for(d, beta) for d in d_grid])
        i = int(np.argmin(curve))
        if best is None or curve[i] < best[0]:
            best = (curve[i], beta, curve, i)

    _, beta, curve, i = best
    std = np.nan
    if 0 < i < len(d_grid) - 1:
        h = d_grid[i + 1] - d_grid[i]
        c2 = (curve[i + 1] - 2 * curve[i] + curve[i - 1]) / h ** 2
        if c2 > 0:
            std = 1.0 / np.sqrt(c2)

    d_hat = float(d_grid[i])
    if 0 < i < len(d_grid) - 1:
        y0, y1, y2 = curve[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if den > 0:
            d_hat += 0.5 * (y0 - y2) / den * (d_grid[1] - d_grid[0])

    return dict(d=d_hat, beta=beta, std=std, d_grid=d_grid, nll=curve)



def fit_to_design(prob: Problem, B_of_d, bounds=(0.5e-6, 30e-6), d0=None, fit_scale: bool = True, xatol=0.002e-6):
    """Standoff from the field the *design* predicts: min over d, a, c of ||W (a B_design(d) + c - b)||^2.

    ``B_of_d(d)`` returns the design's noiseless field (3, ny, nx) at d, e.g. from a circuit simulation of the layout.
    ``a`` absorbs an error in the drive current (off with ``fit_scale=False``).
    ``c`` are the per-component offsets. There is no reconstruction in the loop,
    and thus no representation mismatch, and each evaluation is one FFT forward model.

    Returns dict(d, std, a, c, chi2).
    """
    w = np.where(np.isfinite(prob.sigma), 1.0 / np.where(np.isfinite(prob.sigma), prob.sigma, 1.0), 0.0)
    b = np.where(np.isfinite(prob.sigma), prob.B, 0.0)
    shape = prob.B.shape[1:]

    def solve(d):
        Bd = B_of_d(d)
        cols = [(w * Bd).ravel()] if fit_scale else []
        for j in range(3):
            e = np.zeros((3,) + shape); e[j] = w[j]
            cols.append(e.ravel())

        A = np.stack(cols, axis=1)
        rhs = (w * (b - (0 if fit_scale else Bd))).ravel()
        x, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        r = A @ x - rhs

        return float(r @ r), x

    lo, hi = bounds
    if d0 is not None:
        lo, hi = max(lo, d0 / 2.5), min(hi, 2.5 * d0)

    grid = np.geomspace(lo, hi, 15)
    vals = [solve(d)[0] for d in grid]
    i = int(np.argmin(vals))
    res = minimize_scalar(lambda d: solve(d)[0], bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 14)]),
                          method="bounded", options=dict(xatol=xatol))
    d_hat = float(res.x)
    h = max(0.01 * d_hat, 0.01e-6)
    c0, x = solve(d_hat)
    curv = (solve(d_hat + h)[0] - 2 * c0 + solve(d_hat - h)[0]) / h ** 2
    std = float(np.sqrt(2.0 / curv)) if curv > 0 else np.nan
    a = float(x[0]) if fit_scale else 1.0
    c = x[1:] if fit_scale else x

    return dict(d=d_hat, std=std, a=a, c=c, chi2=c0)


def fit_plane_to_design(prob: Problem, B_of_dmap, p0, fit_scale: bool = True):
    """Tilted-plane version of ``fit_to_design``: (d0, ax, ay) by Powell search,
    with the scale and offsets solved linearly at each step.

    ``B_of_dmap(dmap)`` returns the design's field for a FOV-shaped standoff map.
    Returns dict(params, dmap, a, c, chi2, evaluations).
    """
    from scipy.optimize import minimize

    w = np.where(np.isfinite(prob.sigma), 1.0 / np.where(np.isfinite(prob.sigma), prob.sigma, 1.0), 0.0)
    b = np.where(np.isfinite(prob.sigma), prob.B, 0.0)
    shape = prob.B.shape[1:]
    scale = np.array([1e-6, 1e-3, 1e-3])     # search in um and mrad
    best = {}

    def f(u):
        pp = u * scale
        Bd = B_of_dmap(plane(pp, shape, prob.dx))
        cols = [(w * Bd).ravel()] if fit_scale else []
        for j in range(3):
            e = np.zeros((3,) + shape); e[j] = w[j]
            cols.append(e.ravel())

        A = np.stack(cols, axis=1)
        rhs = (w * (b - (0 if fit_scale else Bd))).ravel()
        x, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        r = A @ x - rhs
        val = float(r @ r)
        if not best or val < best["chi2"]:
            best.update(chi2=val, x=x, params=pp)

        return val

    res = minimize(f, np.asarray(p0) / scale, method="Powell", options=dict(xtol=1e-3, ftol=1e-9))
    x = best["x"]

    return dict(params=best["params"], dmap=plane(best["params"], shape, prob.dx), a=float(x[0]) if fit_scale else 1.0,
                c=x[1:] if fit_scale else x, chi2=best["chi2"], evaluations=res.nfev)


def plane(params, shape, dx):
    """d(x, y) = d0 + ax (x - xc) + ay (y - yc); slopes are dimensionless."""
    d0, ax, ay = params
    ny, nx = shape
    y = (np.arange(ny) - (ny - 1) / 2)[:, None] * dx
    x = (np.arange(nx) - (nx - 1) / 2)[None, :] * dx

    return d0 + ax * x + ay * y


def fit_plane(prob: Problem, lam: float, support, d0: float, n_outer: int = 12,  n_gn: int = 3, verbose: bool = False, **kw):
    """Fit a tilted standoff plane by alternating J and (d0, ax, ay).

    Each outer step solves the layout-prior problem with the current plane,
    then takes Gauss-Newton steps on (d0, ax, ay, offsets) with g held fixed.
    The penalty does not depend on the plane, so this is block-coordinate
    descent on one objective. The returned covariance treats g as known, so it
    is a lower bound on the real uncertainty.

    Returns dict(params, cov, dmap, J, c, history).
    """
    shape = prob.B.shape[1:]
    p = np.array([d0, 0.0, 0.0])
    b = np.where(np.isfinite(prob.sigma), prob.B, 0.0)
    w = _Ops(prob).w
    hist = []
    J = c = None
    state = {}
    for it in range(n_outer):
        pr = replace(prob, standoff=plane(p, shape, prob.dx))
        J, c, g = layout_constrained(pr, lam, support, return_g=True, state=state, **kw)
        for _ in range(n_gn):
            def resid(pp, cc):
                ops = _Ops(replace(prob, standoff=plane(pp, shape, prob.dx)))

                return (w * (ops.A(g) + cc[:, None, None] - b)).ravel()

            r0 = resid(p, c)
            steps = np.array([0.05e-6, 1e-3, 1e-3])
            cols = []
            for j in range(3):
                dp = np.zeros(3); dp[j] = steps[j]
                cols.append((resid(p + dp, c) - resid(p - dp, c)) / (2 * steps[j]))

            for j in range(3):          # offsets enter linearly
                e = np.zeros((3,) + shape); e[j] = w[j]
                cols.append(e.ravel())

            Jm = np.stack(cols, axis=1)
            delta, *_ = np.linalg.lstsq(Jm, -r0, rcond=None)
            p = p + delta[:3]
            c = c + delta[3:]

        cov = np.linalg.inv(Jm.T @ Jm)[:3, :3]
        hist.append(dict(params=p.tolist(), chi2=float((r0 ** 2).sum())))
        if verbose:
            print(f"  plane iter {it}: d0 {p[0] * 1e6:.3f} um, ax {p[1] * 1e3:.2f} mrad, "
                  f"ay {p[2] * 1e3:.2f} mrad, chi2 {hist[-1]['chi2']:.0f}")

    pr = replace(prob, standoff=plane(p, shape, prob.dx))
    J, c = layout_constrained(pr, lam, support, state=state, **kw)

    return dict(params=p, cov=cov, dmap=plane(p, shape, prob.dx), J=J, c=c, history=hist)


def crlb(B_of_d, d: float, sigma: np.ndarray, h: float = 0.02e-6) -> float:
    """Cramer-Rao bound on d when everything else (J, offsets) is known.

    ``B_of_d(d)`` returns the noiseless (3, ny, nx) field; ``sigma`` is the per-pixel noise (inf where masked).
    """
    dB = (B_of_d(d + h) - B_of_d(d - h)) / (2 * h)
    w = np.where(np.isfinite(sigma), 1.0 / np.where(np.isfinite(sigma), sigma, 1.0), 0.0)

    return float(1.0 / np.sqrt(((w * dB) ** 2).sum()))


def sample_marginal(prob: Problem, lam: float, d_hat: float, d_std: float, n: int = 8,
                    seed: int = 0, solver=None, **kw):
    """RTO samples of J with the standoff drawn from N(d_hat, d_std^2).

    Compare with ``posterior_samples`` at d_hat alone to see how much of the
    spread comes from not knowing d. Returns (mean, std, samples, ds).
    """
    rng = np.random.default_rng(seed)
    ds = d_hat + d_std * rng.standard_normal(n)
    S = []
    for i, d in enumerate(ds):
        _, _, s = posterior_samples(replace(prob, standoff=float(max(d, 0.1e-6))), lam, n=1,
                                    seed=seed * 1000 + i, solver=solver, **kw)
        S.append(s[0])

    S = np.stack(S)

    return S.mean(axis=0), S.std(axis=0, ddof=1), S, ds
