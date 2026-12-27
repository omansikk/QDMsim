import numpy as np
import pytest

import qdmsim as q
from qdmsim.field import MU0, forward
from qdmsim.instrument import NV_AXES


def biot_savart(J, dx, z, y0, x0):
    ny, nx = J.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx] * dx
    ry, rx, rz = y0 - yy, x0 - xx, z
    r3 = (rx ** 2 + ry ** 2 + rz ** 2) ** 1.5
    Jx, Jy = J
    c = (Jy * rz, -Jx * rz, Jx * ry - Jy * rx)

    return MU0 / (4 * np.pi) * np.array([(ci / r3).sum() * dx * dx for ci in c])


def test_forward_matches_biot_savart():
    n, dx, d = 48, 1e-6, 3e-6
    g = np.zeros((n, n)); g[14:34, 12:36] = 1e-3  # a rectangular current loop
    J = np.stack([np.gradient(g, dx, axis=0), -np.gradient(g, dx, axis=1)])
    B = forward(J, dx, d, pad=128)
    for i, j in [(14, 24), (24, 12), (30, 30)]:
        ref = biot_savart(J, dx, d, i * dx, j * dx)
        np.testing.assert_allclose(B[:, i, j], ref, rtol=0.02, atol=2e-2 * np.abs(ref).max())


def test_current_is_conserved_and_confined():
    L = q.demo_layout(n=96)
    J = q.solve_current(L, 2e-3)
    assert np.all(J[:, ~L.metal] == 0)
    # the stub C carries nothing in the nominal design
    Jt, _ = q.ground_truth(L, 2e-3, 5e-6)
    from qdmsim.diagnose import net_currents
    cur = net_currents(Jt, L)
    assert abs(cur["C"][0]) < 0.005 * 2e-3   # <0.5% of the drive (projection leakage)
    assert cur["A"][0] > 0 and cur["B"][0] > 0
    assert cur["A"][0] + cur["B"][0] == pytest.approx(2e-3, rel=0.02)


def test_defects_change_current():
    L = q.demo_layout(n=96)
    from qdmsim.diagnose import net_currents
    short = net_currents(q.ground_truth(q.with_short(L), 1e-3, 5e-6)[0], L)
    opened = net_currents(q.ground_truth(q.with_open(L), 1e-3, 5e-6)[0], L)
    assert short["C"][0] > 0.05 * 1e-3      # current leaks into the grounded stub
    assert abs(opened["B"][0]) < 0.005 * 1e-3  # nothing flows through the cut meander


def test_nv_projection_inverts():
    rng = np.random.default_rng(0)
    B = rng.normal(size=(3, 5, 5))
    nv = np.einsum("ac,cyx->ayx", NV_AXES, B)
    Bv, _ = q.to_vector(nv, np.ones((5, 5)))
    np.testing.assert_allclose(Bv, B, atol=1e-12)
