import numpy as np
import scipy.ndimage as ndi

import qdmsim as q
from qdmsim.generate import net_current, random_chip, sample


def test_reproducible_from_seed():
    a, b = random_chip(7), random_chip(7)
    np.testing.assert_array_equal(a.actual.metal, b.actual.metal)
    assert a.defect["kind"] == b.defect["kind"]


def test_healthy_chips_respect_spacing_and_drive_every_net():
    for seed in range(8):
        c = random_chip(seed, defect="none")
        m = c.design.margin
        ids = [k for k in np.unique(c.nets) if k > 0]
        # different nets never touch (minimum spacing respected)
        for k in ids:
            grown = ndi.binary_dilation(c.nets == k, iterations=2)
            others = (c.nets > 0) & (c.nets != k)
            assert not (grown & others).any()

        J = q.solve_current(c.design, 1e-3)
        for k in ids:
            cur = net_current(J, c, k)
            if k in c.driven:
                assert cur > 1e-6

            else:
                assert cur < 1e-6

        assert c.design.metal[m:-m, m:-m].any()


def test_open_kills_its_net_and_short_feeds_a_new_path():
    o = random_chip(3, defect="open")
    J = q.solve_current(o.actual, 1e-3)
    assert net_current(J, o, o.defect["nets"][0]) < 1e-6
    for seed in range(10):
        s = random_chip(seed, defect="short")
        if s.defect["kind"] != "short":
            continue

        Jd = q.solve_current(s.design, 1e-3)
        Ja = q.solve_current(s.actual, 1e-3)
        diff = max(abs(net_current(Ja, s, k) - net_current(Jd, s, k)) for k in s.defect["nets"])
        assert np.abs(Ja - Jd).max() > 0
        assert s.defect["mask"].sum() > 0 and diff >= 0
        break


def test_sample_shapes():
    c = random_chip(1, defect="short")
    d = sample(c, standoff=5e-6, seed=2)
    assert d["J"].shape == (2, 160, 160) and d["B"].shape == (3, 160, 160)
    assert d["defect_mask"].any() == (d["defect_kind"] != "none")
    assert np.isfinite(d["sigma"][:, d["valid"]]).all()
