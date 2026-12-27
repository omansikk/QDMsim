"""Learned-reconstruction plumbing: normalisation, augmentation physics, torch forward model."""
import numpy as np
import pytest

import qdmsim as q
from qdmsim.learn.data import dihedral, from_normalised_J, normalise, robust_noise, to_normalised_J


def _pair(seed=0, d=3e-6):
    from qdmsim.generate import random_chip
    chip = random_chip(np.random.default_rng(seed))
    m = chip.design.margin
    J = q.solve_current(chip.actual, 1e-3)[:, m:-m, m:-m]
    B = q.forward(J, chip.design.dx, d)

    return J, B, chip.design.dx, d


def test_normalisation_roundtrip_and_units():
    J, B, dx, d = _pair()
    x, s = normalise(B, 1e-7, np.ones(B.shape[1:], bool), dx, d)
    assert x.shape == (6, *B.shape[1:])
    assert np.isclose(np.sqrt(np.mean(x[:3] ** 2)), 1, rtol=1e-4)
    assert np.isclose(x[5, 0, 0] * 10, d / dx)
    assert np.allclose(from_normalised_J(to_normalised_J(J, s), s), J, rtol=1e-5, atol=1e-6 * abs(J).max())


def test_robust_noise():
    rng = np.random.default_rng(1)
    _, B, _, _ = _pair()
    noisy = B[2] + 2e-7 * rng.standard_normal(B[2].shape)
    assert abs(robust_noise(noisy) / 2e-7 - 1) < 0.1


@pytest.mark.parametrize("fx,fy,tr", [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
def test_dihedral_is_a_symmetry_of_the_physics(fx, fy, tr):
    """Transformed J must produce the transformed B."""
    J, B, dx, d = _pair(2)
    x = np.concatenate([B, np.zeros((3, *B.shape[1:]))])[None]
    x2, J2 = dihedral(x, J[None], bool(fx), bool(fy), bool(tr))
    B2 = q.forward(np.ascontiguousarray(J2[0]), dx, d)
    assert np.allclose(B2, x2[0, :3], atol=1e-3 * abs(B).max())


def test_torch_forward_matches_numpy():
    torch = pytest.importorskip("torch")
    from qdmsim.learn.model import forward_field
    J, B, dx, d = _pair(3)
    s = 1e-5
    Jn = torch.tensor(to_normalised_J(J, s))[None]
    Bt = forward_field(Jn, torch.tensor([d / dx]), pad=64)[0].numpy()
    Bnp = q.forward(J, dx, d, pad=64) / s
    assert np.allclose(Bt, Bnp, atol=1e-4 * abs(Bnp).max())


def test_unet_shapes_and_divfree_head():
    torch = pytest.importorskip("torch")
    from qdmsim.learn.model import UNet
    for H in (64, 160):
        for out in ("J", "g"):
            m = UNet(in_ch=7, base=8, depth=4, out=out)
            y = m(torch.randn(2, 7, H, H))
            assert y.shape == (2, 2, H, H)

    m = UNet(in_ch=6, base=8, out="g")
    J = m(torch.randn(1, 6, 64, 64))[0].detach().numpy()
    div = (J[0, 1:-1, 2:] - J[0, 1:-1, :-2]) / 2 + (J[1, 2:, 1:-1] - J[1, :-2, 1:-1]) / 2
    assert abs(div[2:-2, 2:-2]).max() < 1e-5 * abs(J).max()


def test_training_resumes(tmp_path):
    pytest.importorskip("torch")
    from qdmsim.learn.data import GenConfig, make_dataset
    from qdmsim.learn.train import main
    gc = GenConfig(n_per_shard=4)
    make_dataset(tmp_path / "d", n_train=8, n_val=4, gc=gc, workers=2, log=lambda *a: None)
    args = ["--data", str(tmp_path / "d"), "--run", str(tmp_path / "r"), "--device", "cpu", "--base", "4",
            "--batch", "2", "--duty", "1", "--phys", "0.01"]
    s1 = main(args + ["--epochs", "1"])
    assert s1["epoch"] == 1 and (tmp_path / "r" / "best.pt").exists()
    s2 = main(args + ["--epochs", "2"])
    assert s2["epoch"] == 2 and s2["step"] == 8


def test_unrolled_operator_matches_forward_model_and_its_adjoint():
    torch = pytest.importorskip("torch")
    from qdmsim.learn.model import forward_field
    from qdmsim.learn.unrolled import SheetField
    torch.manual_seed(0)
    d = torch.tensor([1.0, 4.0])
    J = torch.randn(2, 2, 32, 32)
    A = SheetField(64, 64, d, 16)
    B = A.field(A.split(torch.nn.functional.pad(J, (16,) * 4)))
    assert torch.allclose(B, forward_field(J, d, pad=16), atol=1e-5)
    J, r = torch.randn(2, 2, 64, 64), torch.randn(2, 3, 32, 32)
    s = A.split(J)
    assert torch.allclose((A.field(s) * r).sum((1, 2, 3)), A.dot(s, A.adjoint(r)).flatten(), rtol=1e-3, atol=1e-2)
    s[:, 32] = 0; s[:, :, -1] = 0         # at Nyquist a direction has no sign, so J -> s -> J is not exact there
    assert torch.allclose(A.field(A.split(A.current(s))), A.field(s), atol=1e-5)


def test_unrolled_margin_absorbs_field_of_outside_current():
    """The leads run on past the image, so the true cropped J alone misses the field.
    With a perfect clean-up (true J put back in the image after each data step) the
    margin must learn to explain the rest, so that the data steps leave the truth alone."""
    torch = pytest.importorskip("torch")
    from qdmsim.generate import random_chip
    from qdmsim.learn.unrolled import SheetField, UnrolledNet
    chip, d = random_chip(np.random.default_rng(4)), 5e-6
    m, dx = chip.design.margin, chip.design.dx
    Jall = q.solve_current(chip.actual, 1e-3)               # leads included
    J, B = Jall[:, m:-m, m:-m], q.forward(Jall, dx, d)[:, m:-m, m:-m]
    x, s = normalise(B, 1e-7, np.ones(B.shape[1:], bool), dx, d)
    Jt, Bt = torch.tensor(to_normalised_J(J, s))[None], torch.tensor(x[None, :3])
    P = 32
    net = UnrolledNet(base=4, stages=1, pad=P)
    A = SheetField(J.shape[1] + 2 * P, J.shape[2] + 2 * P, torch.tensor([d / dx]), P)
    Jw, misfit, change = torch.nn.functional.pad(Jt, (P,) * 4), [], []
    for _ in range(5):
        r = Bt - A.field(A.split(Jw))
        misfit.append(float((r - r.mean((-1, -2), keepdim=True)).pow(2).mean().sqrt()))
        with torch.no_grad():
            Jw = net.data_step(Jw, Bt, torch.ones_like(Bt[:, :1]), A, torch.tensor([1e-2]))

        change.append(float((Jw[..., P:-P, P:-P] - Jt).norm() / Jt.norm()))
        Jw[..., P:-P, P:-P] = Jt

    assert misfit[0] > 0.2 and misfit[-1] < 0.35 * misfit[0], misfit
    assert change[-1] < 0.35 * change[0], change


def test_unrolled_untrained_is_physics_only_and_ignores_offset_and_bad_pixels():
    torch = pytest.importorskip("torch")
    from qdmsim.learn.unrolled import UnrolledNet
    J, B, dx, d = _pair(5)
    valid = np.ones(B.shape[1:], bool)
    valid[60:64, 20:120] = False
    x, s = normalise(B, 1e-7, valid, dx, d)
    net = UnrolledNet(base=4, stages=2).eval()
    x2 = x.copy()
    x2[:3] += 0.3                       # unknown offset
    x2[:3, ~valid] = 50.0               # junk under the scratch
    with torch.no_grad():
        p, p2 = (net(torch.tensor(v)[None])[0].numpy() for v in (x, x2))

    Jn = to_normalised_J(J, s)
    assert np.linalg.norm(p - Jn) < 0.5 * np.linalg.norm(Jn)
    assert np.allclose(p, p2, atol=1e-2 * abs(p).max())


def test_unrolled_trains_resumes_and_loads(tmp_path):
    torch = pytest.importorskip("torch")
    from qdmsim.learn.data import GenConfig, make_dataset
    from qdmsim.learn.evaluate import predict
    from qdmsim.learn.train import load_model, main
    make_dataset(tmp_path / "d", n_train=4, n_val=2, gc=GenConfig(n_per_shard=2), workers=2, log=lambda *a: None)
    args = ["--data", str(tmp_path / "d"), "--run", str(tmp_path / "r"), "--device", "cpu", "--arch", "unrolled",
            "--stages", "2", "--base", "4", "--batch", "2", "--duty", "1", "--design"]
    main(args + ["--epochs", "1"])
    assert main(args + ["--epochs", "2"])["step"] == 4
    m, ck = load_model(tmp_path / "r" / "best.pt")
    assert ck["model_cfg"]["arch"] == "unrolled" and m.cfg == ck["model_cfg"]
    J, B, dx, d = _pair(1)
    assert np.isfinite(predict(m, B[:, :64, :64], None, None, dx, d)).all()  # UMD image size
    with pytest.raises(SystemExit):     # a U-Net must not resume an unrolled run
        main(["--data", str(tmp_path / "d"), "--run", str(tmp_path / "r"), "--device", "cpu", "--base", "4"])


def test_checkpoints_without_arch_are_unets():
    pytest.importorskip("torch")
    from qdmsim.learn.model import UNet
    from qdmsim.learn.unrolled import build_model
    cfg = dict(in_ch=6, base=8, depth=4, out="g")
    assert type(build_model(cfg)) is UNet and build_model(cfg).cfg == cfg


def test_field_loss_ignores_outside_current_and_counts_field_errors_in_sigma():
    torch = pytest.importorskip("torch")
    from qdmsim.learn.model import field_loss, forward_field
    J, B, dx, d = _pair(6)
    x, s = normalise(B, 0.05 * np.sqrt((B ** 2).mean()), np.ones(B.shape[1:], bool), dx, d)
    x, Jt = torch.tensor(x)[None], torch.tensor(to_normalised_J(J, s))[None]
    x_out = x.clone(); x_out[:, :3] += 0.5  # any field that J does not explain
    assert float(field_loss(Jt, Jt, x_out)) == 0
    err = 0.1 * torch.randn_like(Jt)
    want = (forward_field(err, torch.tensor([d / dx])) ** 2).mean() / (0.05 ** 2 + 0.02 ** 2)
    assert np.isclose(float(field_loss(Jt + err, Jt, x)), float(want), rtol=1e-3)
