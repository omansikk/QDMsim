import numpy as np

import qdmsim as q
from qdmsim import ir
from qdmsim.layout import fa_bias
from qdmsim.thermal import temperature_rise, thermal_truth


def test_resistive_short_reduces_leak():
    from qdmsim.diagnose import net_currents
    L = q.demo_layout(n=96)
    low = net_currents(q.ground_truth(q.with_short(L, resistance=1), 1e-3, 5e-6)[0], L)["C"][0]
    high = net_currents(q.ground_truth(q.with_short(L, resistance=30), 1e-3, 5e-6)[0], L)["C"][0]
    assert 0 < high < 0.5 * low


def test_heat_spreads_and_is_positive():
    p = np.zeros((64, 64)); p[32, 32] = 1e6
    T = temperature_rise(p, 1e-6)
    assert T.min() > -1e-6 * T.max()
    assert np.unravel_index(T.argmax(), T.shape) == (32, 32)
    assert T[32, 42] > 0.05 * T[32, 33]   # ~1/r spreading: far beyond one pixel


def test_fa_bias_hot_spot_is_on_short():
    L = q.demo_layout(n=96)
    S = fa_bias(q.with_short(L, width=2, resistance=10))
    _, dT = thermal_truth(S, 1e-3)
    br = np.argwhere(S.metal & ~fa_bias(L).metal).mean(axis=0)
    pk = np.array(np.unravel_index(dT.argmax(), dT.shape))
    assert np.hypot(*(pk - br)) < 3


def test_registration_recovers_transform():
    L = q.demo_layout()
    S = fa_bias(q.with_short(L, width=2, resistance=10))
    _, dT = thermal_truth(S, 1e-3)
    cam = ir.IRCamera()
    T = ir.Similarity(np.deg2rad(3.0), 1.05, 12e-6, -8e-6)
    st, li = ir.acquire(S, dT, T, cam, seed=1)
    Te, ncc = ir.register(st, fa_bias(L), cam)
    assert ir.registration_error(Te, T, cam) < 1e-6
    (X, Y), _, _ = ir.hot_spot(st, li, Te, cam)
    r, c = ir.chip_to_fov_px(X, Y, L)
    m = L.margin
    br = np.argwhere((S.metal & ~fa_bias(L).metal)[m:-m, m:-m]).mean(axis=0)
    assert np.hypot(r - br[0], c - br[1]) < 2
