"""Thick NV layer, variable standoff, and standoff estimation."""
import warnings
from dataclasses import replace

import numpy as np

import qdmsim as q
from qdmsim import standoff as so
from qdmsim.field import forward
from qdmsim.reconstruct import _Ops


def _loop(n=48, dx=1e-6):
    g = np.zeros((n, n)); g[14:34, 12:36] = 1e-3
    return np.stack([np.gradient(g, dx, axis=0), -np.gradient(g, dx, axis=1)])


def test_thick_layer_is_the_average_over_depth():
    J, dx, d, t = _loop(), 1e-6, 2e-6, 4e-6
    B = forward(J, dx, d, pad=96, thickness=t)
    zs = d + (np.arange(200) + 0.5) / 200 * t
    ref = np.mean([forward(J, dx, z, pad=96) for z in zs], axis=0)
    np.testing.assert_allclose(B, ref, atol=1e-4 * np.abs(ref).max())


def test_variable_standoff_matches_uniform_where_flat():
    J, dx = _loop(), 1e-6
    dmap = np.full(J.shape[1:], 3e-6)
    dmap[:, 24:] = 5e-6
    B = forward(J, dx, dmap, pad=96)
    np.testing.assert_allclose(B[:, :, :24], forward(J, dx, 3e-6, pad=96)[:, :, :24], atol=1e-12)
    np.testing.assert_allclose(B[:, :, 24:], forward(J, dx, 5e-6, pad=96)[:, :, 24:], atol=1e-12)


def test_variable_standoff_operator_adjoint():
    rng = np.random.default_rng(0)
    n = 32
    dmap = so.plane([4e-6, 0.03, -0.02], (n, n), 1e-6)
    prob = q.Problem(np.zeros((3, n, n)), np.ones((3, n, n)), 1e-6, dmap, pad=16, thickness=1e-6)
    ops = _Ops(prob)
    g = rng.standard_normal(ops.shape)
    r = rng.standard_normal((3, n, n))
    assert np.isclose((ops.A(g) * r).sum(), (g * ops.At(r)).sum(), rtol=1e-9)


def test_layout_profile_recovers_standoff_noiseless():
    warnings.simplefilter("ignore", RuntimeWarning)
    L = q.demo_layout(n=64, margin=24)
    d = 4e-6
    J, B = q.ground_truth(L, 1e-3, d)
    prob = q.Problem(B, np.full_like(B, 0.25e-6), L.dx, d, pad=L.margin + 24)
    r = so.profile(prob, 1e-3, L.metal, d0=3e-6, maxiter=300)
    assert abs(r["d"] - d) < 0.1 * d


def test_spectral_on_white_current():
    """Spectral fit is unbiased when its assumption (white J) holds."""
    rng = np.random.default_rng(1)
    n, dx, d = 192, 1e-6, 4e-6
    J = rng.standard_normal((2, n, n)) * 1.0
    B = forward(J, dx, d, pad=0)
    s = 0.02 * B[2].std()
    Bz = B[2] + s * rng.standard_normal((n, n))
    r = so.spectral(Bz, dx, s)
    assert abs(r["d"] - d) < 0.1 * d


def test_crlb_scales_with_noise():
    L = q.demo_layout(n=48, margin=16)
    full = q.solve_current(L, 1e-3)

    def B_of(dd):
        return forward(full, L.dx, dd)[:, 16:-16, 16:-16]

    s1 = so.crlb(B_of, 3e-6, np.full((3, 48, 48), 1e-7))
    s2 = so.crlb(B_of, 3e-6, np.full((3, 48, 48), 2e-7))
    assert np.isclose(s2 / s1, 2.0, rtol=1e-6)


def test_fit_to_design_recovers_standoff_and_scale():
    rng = np.random.default_rng(3)
    L = q.demo_layout(n=64, margin=24)
    m = L.margin
    full = q.solve_current(L, 1e-3)

    def B_of(dd):
        return forward(full, L.dx, dd)[:, m:-m, m:-m]

    d, s = 4e-6, 0.25e-6
    B = 1.03 * B_of(d) + np.array([1e-6, -2e-6, 0.5e-6])[:, None, None] + s * rng.standard_normal((3, 64, 64))
    prob = q.Problem(B, np.full_like(B, s), L.dx, 5e-6)
    r = so.fit_to_design(prob, B_of, d0=5e-6)
    assert abs(r["d"] - d) < 4 * r["std"] + 1e-9
    assert abs(r["a"] - 1.03) < 0.01
    sd = so.crlb(lambda dd: 1.03 * B_of(dd), d, prob.sigma)
    assert 0.5 < r["std"] / sd < 3      # scale and offsets cost a little information
