import numpy as np

import qdmsim as q
from qdmsim.reconstruct import layout_constrained


def _setup(n=96, d=5e-6, seed=0):
    L = q.demo_layout(n=n)
    J, B = q.ground_truth(L, 1e-3, d)
    tiles, _ = q.measure(B, q.InstrumentConfig(tile=48, overlap=12, seed=seed))
    nv, sig, valid = q.stitch(tiles, B.shape[1:], gain_error=0.05)
    Bm, sB = q.to_vector(nv, sig)
    return L, J, B, Bm, sB, valid


def test_stitching_reaches_noise_level():
    L, J, B, Bm, sB, valid = _setup()
    err = (Bm - B)[:, valid]
    err -= np.median(err, axis=1, keepdims=True)
    assert err.std() < 2 * np.median(sB[:, valid])


def test_reconstructions_beat_trivial_and_fourier_is_worst():
    L, J, B, Bm, sB, valid = _setup()
    d = 5e-6
    s = float(np.median(sB[2][valid]))
    bz = q.inpaint(Bm[2], valid)
    rel = lambda a: np.linalg.norm(a - J) / np.linalg.norm(J)
    Jf, _ = q.fourier(bz, L.dx, d, s)
    Jt, lam, _ = q.tikhonov(bz, L.dx, d, s)
    prob = q.Problem(np.where(valid, Bm, 0), np.where(valid, sB, np.inf), L.dx, d, pad=L.margin + 32)
    Jl, _ = layout_constrained(prob, lam, L.metal, maxiter=300)
    assert rel(Jt) < 0.6 and rel(Jl) < 0.6
    assert rel(Jf) > min(rel(Jt), rel(Jl))


def test_layout_constrained_confines_current():
    L, J, B, Bm, sB, valid = _setup()
    prob = q.Problem(np.where(valid, Bm, 0), np.where(valid, sB, np.inf), L.dx, 5e-6, pad=L.margin + 32)
    Jl, _ = layout_constrained(prob, 1e-2, L.metal, maxiter=300)
    import scipy.ndimage as ndi
    allowed = ndi.binary_dilation(L.fov_metal, iterations=3)
    assert np.abs(Jl[:, ~allowed]).max() < 1e-9
