"""Physics sanity checks: conservation laws, magnitudes and noise propagation."""
import numpy as np

import qdmsim as q
from qdmsim.field import MU0
from qdmsim.layout import fa_bias
from qdmsim.thermal import joule_power, temperature_rise

D = 5e-6


def test_current_conserved_across_every_column():
    L = q.demo_layout(n=96)
    J = q.solve_current(L, 1e-3)
    m = L.margin
    sums = [J[0, m:-m, m + c].sum() * L.dx for c in (5, 30, 60, 90)]
    np.testing.assert_allclose(sums, 1e-3, rtol=2e-3)


def test_field_is_divergence_and_curl_free_above_the_chip():
    L = q.demo_layout(n=96)
    J = q.solve_current(L, 1e-3)
    m, dz = L.margin, 0.05e-6
    B1 = q.forward(J, L.dx, D)[:, m:-m, m:-m]
    B2 = q.forward(J, L.dx, D + dz)[:, m:-m, m:-m]
    s = (slice(5, -5), slice(5, -5))
    div_xy = np.gradient(B1[0], L.dx, axis=1) + np.gradient(B1[1], L.dx, axis=0)
    dBz_dz = (B2[2] - B1[2]) / dz
    assert np.linalg.norm((div_xy + dBz_dz)[s]) < 0.03 * np.linalg.norm(dBz_dz[s])
    curl_z = np.gradient(B1[1], L.dx, axis=1) - np.gradient(B1[0], L.dx, axis=0)
    assert np.linalg.norm(curl_z[s]) < 0.03 * np.linalg.norm(np.gradient(B1[1], L.dx, axis=1)[s])


def test_strip_field_magnitude_matches_analytic():
    # an isolated strip far from everything. By above its centre
    n, dx, W, I = 256, 0.5e-6, 8e-6, 1e-3
    J = np.zeros((2, n, n))
    w = int(W / dx)
    J[0, n // 2 - w // 2:n // 2 + w // 2, :] = I / W
    By = q.forward(J, dx, D, pad=0)[1]   # periodic along x is an infinite strip
    # periodic images across y shift the field by a constant; compare the dip depth
    analytic = MU0 * I / (np.pi * W) * np.arctan(W / (2 * D))
    num = By[:, n // 2].max() - By[n // 2, n // 2]
    np.testing.assert_allclose(num, analytic, rtol=0.03)


def test_joule_power_scales_as_current_squared():
    L = q.demo_layout(n=96)
    S = fa_bias(q.with_short(L, width=2, resistance=10))
    p1 = joule_power(S, q.solve_current(S, 1e-3)).sum()
    p2 = joule_power(S, q.solve_current(S, 2e-3)).sum()
    np.testing.assert_allclose(p2 / p1, 4.0, rtol=1e-9)


def test_heat_spreading_falls_off_as_one_over_r():
    p = np.zeros((256, 256)); p[128, 128] = 1.0 / 1e-12      # 1 W in one 1 um pixel
    T = temperature_rise(p, 1e-6, kappa=150.0, ell=1e-2, pad=256)
    # the periodic box adds a constant. Differences are exact 1/r physics
    num = T[128, 138] - T[128, 148]
    ana = 1 / (2 * np.pi * 150.0) * (1 / 10e-6 - 1 / 20e-6)
    np.testing.assert_allclose(num, ana, rtol=0.05)


def test_tikhonov_noise_std_matches_monte_carlo():
    s, lam, dx = 0.25e-6, 1e-2, 1e-6
    rng = np.random.default_rng(3)
    draws, est = [], None
    for _ in range(24):
        J, _, est = q.tikhonov(s * rng.standard_normal((96, 96)), dx, D, s, lam=lam)
        draws.append(J[:, 24:72, 24:72])

    mc = np.std(np.stack(draws), axis=0).mean(axis=(1, 2))
    np.testing.assert_allclose(est["noise_std"], mc, rtol=0.25)
    assert np.all(est["posterior_std"] > 3 * est["noise_std"])  # posterior includes unresolvable detail


def test_vector_noise_propagation():
    rng = np.random.default_rng(0)
    nv = rng.standard_normal((4, 200, 200))
    B, sB = q.to_vector(nv, np.ones((200, 200)))
    np.testing.assert_allclose(B.reshape(3, -1).std(axis=1), sB[:, 0, 0], rtol=0.03)
