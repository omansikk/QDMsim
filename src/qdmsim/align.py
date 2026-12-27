"""Registration of the magnetic map to the chip layout.

Design -predicted field is fitted to the measured one:

    B_measured(u) ~ sum_n a_n R(-theta) B_n(X(u)) + background(u)

* B_n is the field with net n driven alone. Its amplitude a_n is free, so a
  net that is dead (an open) or draws the wrong current does not pull the fit.
* The background is an offset and a gradient per component. It absorbs the
  unknown global offset and the field of currents outside the image.
* The loss is robust (Cauchy), so regions that disagree with the design, such
  as the extra current of a short, lose their weight.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.ndimage as ndi

from .current import solve_current
from .field import divergence_free, forward
from .ir import Similarity
from .layout import Layout

IDENTITY = Similarity(0.0, 1.0, 0.0, 0.0)


def sensor_coords(shape, dx):
    """(u, v) [m] of the sensor pixels, origin at the image centre."""
    ny, nx = shape
    j, i = np.meshgrid(np.arange(nx), np.arange(ny))

    return (j - (nx - 1) / 2) * dx, (i - (ny - 1) / 2) * dx


def _sample(img, dx, T, u, v, order=3, prefilter=True, mode="nearest"):
    """Values of a chip-grid image at the sensor points (u, v)."""
    X, Y = T.apply(u, v)
    rows, cols = Y / dx + (img.shape[0] - 1) / 2, X / dx + (img.shape[1] - 1) / 2

    return ndi.map_coordinates(img, [rows, cols], order=order, prefilter=prefilter, mode=mode)


def _rotate(vec, theta):
    """Chip-frame vector components -> sensor-frame components."""
    c, s = np.cos(theta), np.sin(theta)
    out = np.array(vec, dtype=float)
    out[0], out[1] = c * vec[0] + s * vec[1], -s * vec[0] + c * vec[1]

    return out


def to_sensor(vec, dx, T: Similarity, shape, order=3):
    """A chip-grid vector map (2 or 3, N, N) as the sensor sees it."""
    u, v = sensor_coords(shape, dx)
    return _rotate(np.stack([_sample(c, dx, T, u, v, order) for c in vec]), T.theta)


def design_metal(layout: Layout, T: Similarity, shape=None) -> np.ndarray:
    """The design's metal in the sensor frame (bool), e.g. for the layout prior.

    ``shape`` (default: the field of view) can be larger. For ``layout_constrained``
    it has to hold the whole shifted and rotated layout: if the edge cuts the
    return path, the traces no longer form a loop and can't carry current.
    """
    shape = shape or layout.fov_metal.shape
    u, v = sensor_coords(shape, layout.dx)

    return _sample(layout.metal.astype(float), layout.dx, T, u, v, order=1) > 0.5


def design_field(layout: Layout, current: float, standoff, T: Similarity, shape=None, pad: int = 64):
    """The field [T] the design predicts, in the sensor frame."""
    shape = shape or layout.fov_metal.shape

    return to_sensor(forward(solve_current(layout, current), layout.dx, standoff, pad), layout.dx, T, shape)


def ground_truth(layout: Layout, current: float, standoff, T: Similarity = IDENTITY, pad: int = 64):
    """Like ``simulate.ground_truth``, for a sensor placed at ``T``.

    Returns (J, B) on the sensor's pixels, with components along its axes.
    """
    J = solve_current(layout, current)
    shape = layout.fov_metal.shape
    Jdf = divergence_free(J, layout.dx, pad)
    B = forward(J, layout.dx, standoff, pad)

    return to_sensor(Jdf, layout.dx, T, shape, order=1), to_sensor(B, layout.dx, T, shape)


def misalignment(T_est: Similarity, T_true: Similarity, shape, dx) -> float:
    """RMS distance [m] between two transforms over the image."""
    u, v = sensor_coords(shape, dx)
    X1, Y1 = T_est.apply(u, v)
    X2, Y2 = T_true.apply(u, v)

    return float(np.sqrt(np.mean((X1 - X2) ** 2 + (Y1 - Y2) ** 2)))


def _closes_circuit(layout: Layout) -> bool:
    """True if metal joins the source to the sink (other than at the battery)."""
    lab, _ = ndi.label(layout.metal & ~layout.source & ~layout.sink)
    near = [set(np.unique(lab[ndi.binary_dilation(p)])) - {0} for p in (layout.source, layout.sink)]

    return bool(near[0] & near[1])


def net_fields(layout: Layout, standoff, current: float = 1e-3, pad: int = 64):
    """Fields of the design's nets, each driven alone: (K, 3, N, N) [T].

    A net is a connected piece of metal in the field of view. Nets that carry no current (stubs) are left out.
    """
    if not _closes_circuit(layout):
        raise ValueError("no current flows in this design, so there is no field to align to")
    m = layout.margin
    lab = np.pad(ndi.label(layout.fov_metal)[0], m)
    alone = [layout.with_metal(remove=(lab > 0) & (lab != k)) for k in range(1, lab.max() + 1)]
    Js = [solve_current(L, current) for L in alone if _closes_circuit(L)]
    J = solve_current(layout, current)
    if Js:
        A = np.stack([j.ravel() for j in Js], axis=1)
        a = np.linalg.lstsq(A, J.ravel(), rcond=None)[0]
        rest = np.linalg.norm(A @ a - J.ravel()) / np.linalg.norm(J)

    if not Js or rest > 0.1:
        Js.append(J)

    return np.stack([forward(j, layout.dx, standoff, pad) for j in Js])



@dataclass
class Alignment:
    T: Similarity            # sensor -> chip
    std: Similarity          # standard errors (of theta, scale, tx, ty)
    amplitudes: np.ndarray   # fitted net currents, as fractions of ``current``
    residual: float          # robust rms of the residual / sigma; 1 = noise only
    candidates: list         # (loss, Similarity) of the refined starting points, best first


class _Fit:
    """Robust weighted fit at a fixed set of sensor points."""

    def __init__(self, B, sigma, u, v, coef, dx, fit_scale):
        self.B, self.u, self.v, self.coef, self.dx = B, u, v, coef, dx
        self.w = np.where(np.isfinite(sigma), 1.0 / np.where(np.isfinite(sigma), sigma, 1), 0.0)
        self.ok = self.w.ravel() > 0
        L = max(np.abs(u).max(), np.abs(v).max())
        self.steps = np.array([1e-3, 1e-3, 0.1 * dx, 0.1 * dx])
        self.free = [0, 1, 2, 3] if fit_scale else [0, 2, 3]
        polys = [np.ones_like(u), u / L, v / L]
        self.bg = np.zeros((9, 3) + u.shape)
        for c in range(3):
            for p in range(3):
                self.bg[3 * c + p, c] = polys[p]

        self.y = (self.w * np.where(self.w > 0, B, 0)).ravel()[self.ok]
        self.bgw = (self.w * self.bg).reshape(9, -1)[:, self.ok]

    def nets(self, x):
        T = Similarity(*x)

        return np.stack([_rotate(np.stack([_sample(c, self.dx, T, self.u, self.v, prefilter=False)
                                           for c in net]), T.theta) for net in self.coef])

    def columns(self, x):
        N = (self.w * self.nets(x)).reshape(len(self.coef), -1)[:, self.ok]

        return np.vstack([N, self.bgw]).T

    @staticmethod
    def _solve(A, y, h):
        """Weighted linear least squares by normal equations with column scaling."""
        Ah = A * h[:, None]
        M = Ah.T @ A
        s = 1 / np.sqrt(np.diag(M).clip(1e-300))

        return s * np.linalg.lstsq(M * np.outer(s, s), s * (Ah.T @ y), rcond=1e-12)[0]

    @staticmethod
    def _cauchy(r, scale=None):
        """Weights and scale of the Cauchy loss; a fitted scale is never below the noise."""
        scale = scale or max(1.0, 1.4826 * np.median(np.abs(r)))
        q = (r / (2.385 * scale)) ** 2

        return 1 / (1 + q), scale

    def linear(self, x, iters=10, scale=None, h=None):
        """Best amplitudes and background at fixed geometry."""
        A = self.columns(x)
        h = np.ones(len(self.y)) if h is None else h
        fixed = scale
        for _ in range(iters):
            a = self._solve(A, self.y, h)
            r = self.y - A @ a
            h, scale = self._cauchy(r, fixed)

        return A, a, r, h, scale

    @staticmethod
    def loss(r, scale):
        # negative log-likelihood of a Cauchy distribution with this scale
        return float(np.mean(np.log1p((r / (2.385 * scale)) ** 2)) + np.log(scale))

    def refine(self, x, iters=30, tol=1e-3):
        """Damped Gauss-Newton on (geometry, amplitudes, background) jointly."""
        x = np.array(x, float)
        state = self.linear(x)
        mu, K = 1e-3, len(self.coef)
        for _ in range(iters):
            A, a, r, h, scale = state
            f = self.loss(r, scale)
            G = np.hstack([self.jacobian(x, a[:K]), A])
            Gh = G * h[:, None]
            M, g = Gh.T @ G, Gh.T @ r
            s = 1 / np.sqrt(np.diag(M).clip(1e-300))
            M = M * np.outer(s, s)
            for _ in range(8):
                p = s * np.linalg.lstsq(M + mu * np.eye(len(M)), s * g, rcond=1e-12)[0]
                xn = x.copy()
                xn[self.free] += p[:len(self.free)] * self.steps[self.free]
                # same scale as f, or the two losses would not be comparable
                new = self.linear(xn, iters=4, scale=scale, h=h)
                if self.loss(new[2], scale) <= f:
                    break

                mu = max(mu, 1e-4) * 10
            else:
                break

            moved = np.abs((xn - x) / self.steps).max()
            x, mu = xn, mu / 10
            state = self.linear(x, iters=3, h=new[3])
            if moved < tol:
                break

        return x, self.loss(state[2], state[4]), state

    def jacobian(self, x, amps):
        """d(model)/d(geometry), per unit of ``steps``, by central differences."""
        cols = []
        for i in self.free:
            e = np.zeros(4); e[i] = self.steps[i]
            d = np.tensordot(amps, self.nets(x + e) - self.nets(x - e), 1) / 2
            cols.append((self.w * d).ravel()[self.ok])

        return np.stack(cols, axis=1)

    def errors(self, x, state, block):
        """Standard errors that allow for residuals correlated within blocks.

        Model errors (standoff, drawn against real metal) leave smooth
        residuals, for which the usual white-noise formula is far too small.
        """
        A, a, r, h, _ = state
        G = np.hstack([self.jacobian(x, a[:len(self.coef)]), A])
        Gh = G * h[:, None]
        s = 1 / np.sqrt((Gh * G).sum(axis=0).clip(1e-300))
        bread = np.linalg.pinv((Gh * s).T @ (G * s), rcond=1e-12, hermitian=True)
        ids = (np.floor((self.v - self.v.min()) / block) * 1000 + np.floor((self.u - self.u.min()) / block))
        ids = np.broadcast_to(ids, self.w.shape).ravel()[self.ok]
        _, ids = np.unique(ids, return_inverse=True)
        score = Gh * s * r[:, None]
        S = np.stack([np.bincount(ids, c) for c in score.T], axis=1)
        nb = len(S)
        cov = bread @ (S.T @ S * nb / max(nb - 1, 1)) @ bread
        out = np.zeros(4)
        nf = len(self.free)
        out[self.free] = (np.sqrt(np.diag(cov).clip(0)) * s)[:nf] * self.steps[self.free]

        return out


def _blocks(B, sigma, u, v, f):
    """Inverse-variance averages over f x f pixels."""
    ny, nx = (n // f * f for n in u.shape)

    def add(a):
        a = a[..., :ny, :nx]

        return a.reshape(a.shape[:-2] + (ny // f, f, nx // f, f)).sum(axis=(-3, -1))

    w = np.where(np.isfinite(sigma), 1 / np.where(np.isfinite(sigma), sigma, 1) ** 2, 0.0)
    W = add(w)
    good = W > 0
    b = np.where(good, add(w * np.where(w > 0, B, 0)) / np.where(good, W, 1), 0)

    return b, np.where(good, 1 / np.sqrt(np.where(good, W, 1)), np.inf), add(u) / f ** 2, add(v) / f ** 2


def register(B: np.ndarray, sigma: np.ndarray, layout: Layout, standoff, max_shift: float = 10e-6,
             max_angle: float = np.deg2rad(3), fit_scale: bool = False, current: float = 1e-3,
             block: int = 5, n_starts: int = 4, fields: np.ndarray | None = None) -> Alignment:
    """Place a measured vector field map on the design.

    ``B``, ``sigma``: (3, ny, nx) [T], sigma infinite where a pixel is masked.
    ``max_shift`` [m] and ``max_angle`` [rad] bound the coarse search. The
    layout's margin has to cover them. ``fields``: a stored ``net_fields``
    result, to skip that computation.
    """
    dx = layout.dx
    u, v = sensor_coords(B.shape[1:], dx)
    half = max(u.max(), v.max())
    if max_shift + half * max_angle > layout.margin * dx:
        raise ValueError("the search reaches beyond the layout's margin")

    if fields is None:
        fields = net_fields(layout, standoff, current)

    coef = np.stack([[ndi.spline_filter(c, order=3) for c in net] for net in fields])

    coarse = _Fit(*_blocks(B, sigma, u, v, block), coef, dx, fit_scale)
    # steps well inside the width of a trace's field: about trace width + standoff
    nt = 2 * int(np.ceil(max_shift / 4e-6)) + 1
    na = 2 * int(np.ceil(max_angle * half / 3e-6)) + 1
    grid = []
    for th in np.linspace(-max_angle, max_angle, na):
        for tx in np.linspace(-max_shift, max_shift, nt):
            for ty in np.linspace(-max_shift, max_shift, nt):
                x = np.array([th, 1.0, tx, ty])
                _, _, r, _, scale = coarse.linear(x, iters=2)
                grid.append((coarse.loss(r, scale), x))

    grid.sort(key=lambda g: g[0])
    starts = []
    for f, x in grid:
        if all(np.abs((x - s) / np.array([3e-6 / half, 1, 4e-6, 4e-6])).max() > 1.5 for s in starts):
            starts.append(x)

        if len(starts) == n_starts:
            break

    refined = sorted(((f, x) for x, f, _ in (coarse.refine(s) for s in starts)), key=lambda g: g[0])

    fine = _Fit(B, sigma, u, v, coef, dx, fit_scale)
    x, _, state = fine.refine(refined[0][1])
    std = fine.errors(x, state, block=20 * dx)

    return Alignment(Similarity(*x), Similarity(*std), state[1][:len(coef)], float(state[4]),
                     [(f, Similarity(*c)) for f, c in refined])
