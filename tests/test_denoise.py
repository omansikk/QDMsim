"""Stand-alone denoisers and the Noise2Noise plumbing."""
import numpy as np
import pytest

import qdmsim as q
from qdmsim import denoise as dn
from qdmsim.field import forward


def _field(n=64, d=3e-6, seed=0):
    rng = np.random.default_rng(seed)
    g = np.zeros((n, n)); g[16:48, 20:44] = 1e-3
    J = np.stack([np.gradient(g, 1e-6, axis=0), -np.gradient(g, 1e-6, axis=1)])

    return forward(J, 1e-6, d, pad=64), rng


def test_harmonic_keeps_a_harmonic_field():
    B, _ = _field()
    s = np.full_like(B, 1e-7)
    Bh, _ = dn.harmonic(B, s, 1e-6, pad=96)
    v = np.ones(B.shape[1:], bool)
    err = dn.remove_offsets(Bh, B, v) - B
    assert np.abs(err).max() < 0.02 * np.abs(B).max()


def test_harmonic_removes_two_thirds_of_white_noise():
    B, rng = _field()
    s = 1e-7
    n = s * rng.standard_normal(B.shape)
    Bh, _ = dn.harmonic(n, np.full_like(B, s), 1e-6, pad=64)
    frac = (Bh ** 2).mean() / s ** 2
    assert 0.25 < frac < 0.5   # theory 1/3 for an infinite field; edges of a 64 px map keep a bit more


def test_harmonic_fills_masked_pixels_from_other_components():
    B, rng = _field()
    s = np.full_like(B, 1e-8)
    s[:, 30:34, :] = np.inf # a scratch across all components
    Bh, _ = dn.harmonic(np.where(np.isfinite(s), B, 0), s, 1e-6, pad=96)
    v = np.isfinite(s[0])
    err = dn.remove_offsets(Bh, B, v) - B
    assert np.abs(err[:, ~v]).max() < 0.1 * np.abs(B).max()


def test_tv_meets_discrepancy():
    B, rng = _field()
    s = 0.05 * np.abs(B).max()
    noisy = B + s * rng.standard_normal(B.shape)
    X, info = dn.tv(noisy, np.full_like(B, s), iters=200)
    chi = (((X - noisy) / s) ** 2).mean()
    assert 0.7 < chi < 1.3


def test_correlation_length_of_white_noise_is_small():
    rng = np.random.default_rng(0)
    assert dn.correlation_length(rng.standard_normal((64, 64)), np.ones((64, 64), bool)) <= 1


def test_dihedral_B_matches_reconstruction_augmentation():
    from qdmsim.learn.data import dihedral
    from qdmsim.learn.n2n import dihedral_B
    rng = np.random.default_rng(2)
    x = rng.standard_normal((1, 6, 16, 16)); y = rng.standard_normal((1, 2, 16, 16))
    for flags in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]:
        x2, _ = dihedral(x, y, *map(bool, flags))
        (b2,) = dihedral_B([x[:, :3]], [], *map(bool, flags))
        np.testing.assert_allclose(b2, x2[:, :3])


def test_n2n_model_starts_as_identity_and_trains_a_step():
    torch = pytest.importorskip("torch")
    from qdmsim.learn.n2n import build_model, predict_n, wmse
    m = build_model(base=8, depth=2)
    x = torch.randn(2, 5, 32, 32)
    p = predict_n(m, x)
    assert torch.allclose(p, x[:, :3])
    loss = wmse(p, x[:, :3] + 0.1, torch.ones(2, 32, 32)).mean()
    loss.backward()
    assert m.head.weight.grad is not None
