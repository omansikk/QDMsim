import numpy as np
import pytest

import qdmsim as q
from qdmsim import align
from qdmsim.ir import Similarity
from qdmsim.layout import fa_bias

D = 5e-6
T = Similarity(np.deg2rad(1.5), 1.0, 4e-6, -3e-6)


def _measure(chip, T, d=D, seed=0):
    _, B = align.ground_truth(chip, 1e-3, d, T)
    tiles, _ = q.measure(B, q.InstrumentConfig(seed=seed))
    nv, sig, ok = q.stitch(tiles, B.shape[1:], gain_error=0.05)
    Bm, sB = q.to_vector(nv, sig)
    return np.where(ok, Bm, 0), np.where(ok, sB, np.inf)


def _err(T_est, T_true):
    return align.misalignment(T_est, T_true, (160, 160), 1e-6)


def test_aligned_sensor_matches_the_default_simulator():
    L = q.demo_layout(n=96)
    J0, B0 = q.ground_truth(L, 1e-3, D)
    J1, B1 = align.ground_truth(L, 1e-3, D)
    assert np.allclose(J0, J1, atol=1e-9 * np.abs(J0).max())
    assert np.allclose(B0, B1, atol=1e-9 * np.abs(B0).max())
    assert (align.design_metal(L, align.IDENTITY) == L.fov_metal).all()


def test_quarter_turn_rotates_image_and_components():
    L = q.demo_layout(n=96)
    _, B0 = q.ground_truth(L, 1e-3, D)
    _, B = align.ground_truth(L, 1e-3, D, Similarity(np.pi / 2, 1.0, 0.0, 0.0))
    turn = lambda a: np.rot90(a, 1)     # sensor x axis along chip y
    a = 1e-6 * np.abs(B0).max()
    assert np.allclose(B[2], turn(B0[2]), atol=a)
    assert np.allclose(B[0], turn(B0[1]), atol=a)
    assert np.allclose(B[1], -turn(B0[0]), atol=a)


def test_registration_recovers_placement_with_wrong_standoff_and_return_path():
    B, s = _measure(q.demo_layout(margin=64), T, d=1.05 * D)
    r = align.register(B, s, q.demo_layout(), D)
    assert _err(r.T, T) < 0.1e-6
    assert r.std.tx < 0.1e-6 and r.std.ty < 0.1e-6


def test_registration_survives_a_short():
    B, s = _measure(q.with_short(q.demo_layout()), T)
    assert _err(align.register(B, s, q.demo_layout(), D).T, T) < 1e-6


def test_open_leaves_shift_along_the_trace_undetermined_and_says_so():
    B, s = _measure(q.with_open(q.demo_layout()), T)
    r = align.register(B, s, q.demo_layout(), D)
    assert abs(r.T.ty - T.ty) < 0.1e-6
    assert r.std.tx > 20 * r.std.ty         # only the straight trace A carries current
    assert abs(r.amplitudes[1]) < 0.02      # net B is dead


def test_design_without_current_is_refused():
    with pytest.raises(ValueError, match="no current"):
        align.net_fields(fa_bias(q.demo_layout()), D)
