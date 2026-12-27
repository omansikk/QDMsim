import numpy as np
import pytest

import qdmsim as q
from qdmsim.provenance import DerivedMap, replay, run
from qdmsim.reconstruct import fourier_xy


def _bz():
    L = q.demo_layout(n=96)
    J, B = q.ground_truth(L, 1e-3, 5e-6)
    rng = np.random.default_rng(0)
    return L, J, B + 0.25e-6 * rng.standard_normal(B.shape)


def test_record_contents_and_roundtrip(tmp_path):
    L, J, B = _bz()
    (Jr, kc), rec = run(q.fourier, B[2], L.dx, 5e-6, 0.25e-6)
    assert rec["method"] == "qdmsim.reconstruct.fourier"
    assert rec["params"]["standoff"] == 5e-6
    assert rec["params"]["pad"] == 64                       # defaults are recorded too
    assert rec["params"]["Bz"]["array"]["shape"] == [96, 96]
    assert rec["chosen"]["return[1]"] == pytest.approx(kc)  # the cutoff the method picked
    assert rec["env"]["qdmsim"] == q.__version__
    assert "commit" in rec["env"]
    p = DerivedMap(Jr, rec).save(tmp_path / "j.npz")
    back = DerivedMap.load(p)
    np.testing.assert_array_equal(back.data, Jr)
    assert back.record == rec


def test_replay_reproduces_and_detects_wrong_input():
    L, J, B = _bz()
    (Jr, _), rec = run(fourier_xy, B[0], B[1], L.dx, 5e-6, 0.25e-6)
    _, ok = replay(rec, B[0], B[1])
    assert ok
    with pytest.raises(ValueError):
        replay(rec, B[0] + 1e-9, B[1])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # 20 CG iterations on purpose
def test_dataclass_inputs_are_hashed():
    L, J, B = _bz()
    P = q.Problem(B, np.full(B.shape, 0.25e-6), L.dx, 5e-6, pad=32)
    (Ji, c), rec = run(q.iterative, P, 1e-2, maxiter=20)
    assert rec["params"]["prob"]["type"] == "Problem"
    assert rec["params"]["prob"]["B"]["array"]["sha256"]
    assert rec["params"]["lam"] == 1e-2
    assert rec["chosen"]["return[1]"] and len(rec["chosen"]["return[1]"]) == 3   # fitted offsets
