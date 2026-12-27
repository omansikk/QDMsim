"""Training data: normalisation, sharded/resumable/parallel generation, augmentation.

numpy only. One shard = ``shard_XXXX.npz`` with ``n`` samples:
    x      (n, 6, H, W) float16   Bx_n, By_n, Bz_n, valid, noise_n, d_px/10
    y      (n, 2, H, W) float16   Jx_n, Jy_n
    design (n, H, W)    uint8     drawn metal (optional 7th input channel)
    defect (n, H, W)    uint8     defect mask
    scale, standoff, dx, current, sigma0 (n,) float64 ; kind (n,) int8 (0 none, 1 short, 2 open)
Shards are written atomically (tmp + rename) and skipped if present, so an
interrupted run resumes where it stopped.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..field import MU0

KINDS = {"none": 0, "short": 1, "open": 2}
N_BASE_CH = 6
D_SCALE = 10.0          # standoff channel = d_px / D_SCALE


def robust_noise(B: np.ndarray, valid: np.ndarray | None = None) -> float:
    """White-noise level of a map from the MAD of its 5-point Laplacian
    (var(lap) = 20 sigma^2 for white noise). Used when sigma is unknown (real data)."""
    lap = (-4 * B[..., 1:-1, 1:-1] + B[..., :-2, 1:-1] + B[..., 2:, 1:-1]
           + B[..., 1:-1, :-2] + B[..., 1:-1, 2:])
    if valid is not None:
        v = valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
        lap = lap[..., v]

    med = np.median(lap)

    return float(1.4826 * np.median(np.abs(lap - med)) / np.sqrt(20))


def normalise(B, sigma, valid, dx, standoff):
    """Network input (6, H, W) float32 and the scale s [T]. ``sigma`` may be a
    (3, H, W) map, a scalar, or None (estimated from the data)."""
    valid = np.asarray(valid, bool)
    Bv = np.where(valid, B, 0.0)
    s = float(np.sqrt(np.mean(Bv[:, valid] ** 2))) + 1e-30
    if sigma is None:
        sigma = robust_noise(B[2], valid)

    sz = np.broadcast_to(np.asarray(sigma, float), B.shape)[2] if np.ndim(sigma) else np.full(valid.shape, sigma)
    noise = np.where(valid & np.isfinite(sz), np.clip(sz / s, 0, 10), 0.0)
    d = np.full(valid.shape, standoff / dx / D_SCALE)
    x = np.concatenate([Bv / s, valid[None].astype(float), noise[None], d[None]]).astype(np.float32)

    return x, s


def to_normalised_J(J, s):
    return (MU0 * J / (2 * s)).astype(np.float32)


def from_normalised_J(Jn, s):
    return np.asarray(Jn, float) * 2 * s / MU0


@dataclass
class GenConfig:
    n_per_shard: int = 100
    standoff_um: tuple = (1.0, 20.0)       # log-uniform, dx = 1 um -> d_px in [1, 20]
    current_mA: tuple = (0.2, 5.0)         # log-uniform (sets SNR)
    sigma0_uT: tuple = (0.1, 1.0)          # log-uniform per-pixel noise
    offset_rms_uT: tuple = (0.0, 2.0)      # uniform
    n_scratches: tuple = (0, 2)
    width: tuple = (3, 9)                  # random_chip trace widths [px]
    n_driven: tuple = (2, 4)
    defect: str | None = None              # None = random none/short/open


def _loguni(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def draw_sample(rng, gc: GenConfig):
    from ..generate import random_chip, sample
    from ..instrument import InstrumentConfig

    chip = random_chip(rng, width=tuple(gc.width), n_driven=tuple(gc.n_driven), defect=gc.defect)
    cfg = InstrumentConfig(sigma0=_loguni(rng, *gc.sigma0_uT) * 1e-6,
                           offset_rms=float(rng.uniform(*gc.offset_rms_uT)) * 1e-6,
                           n_scratches=int(rng.integers(gc.n_scratches[0], gc.n_scratches[1] + 1)),
                           seed=int(rng.integers(1 << 30)))
    s = sample(chip, current=_loguni(rng, *gc.current_mA) * 1e-3,
               standoff=_loguni(rng, *gc.standoff_um) * 1e-6, cfg=cfg)
    s["sigma0"] = cfg.sigma0

    return s, chip


def _make_shard(args):
    path, seed, gc = args
    path = Path(path)
    if path.exists():
        return str(path), 0.0
    t0 = time.time()
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("x", "y", "design", "defect", "scale", "standoff", "dx", "current", "sigma0", "kind")}
    for _ in range(gc.n_per_shard):
        s, _ = draw_sample(rng, gc)
        x, sc = normalise(s["B"], s["sigma"], s["valid"], s["dx"], s["standoff"])
        cols["x"].append(x.astype(np.float16))
        cols["y"].append(to_normalised_J(s["J"], sc).astype(np.float16))
        cols["design"].append(s["design_metal"].astype(np.uint8))
        cols["defect"].append(s["defect_mask"].astype(np.uint8))
        for k in ("standoff", "dx", "current", "sigma0"):
            cols[k].append(s[k])

        cols["scale"].append(sc)
        cols["kind"].append(KINDS[s["defect_kind"]])

    arrs = {k: np.stack(v) if k in ("x", "y", "design", "defect") else np.asarray(v) for k, v in cols.items()}
    arrs["kind"] = arrs["kind"].astype(np.int8)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)

    return str(path), time.time() - t0


def make_dataset(out, n_train=4000, n_val=400, gc: GenConfig | None = None, seed=12345,
                 workers=None, log=print):
    """Generate (or finish generating) train/ and val/ shards under ``out``.
    Seeds are a pure function of (seed, split, shard index). Reruns are reproducible and resumable.
    Validation uses a disjoint seed stream."""
    from concurrent.futures import ProcessPoolExecutor

    from ..provenance import environment, git_state

    gc = gc or GenConfig()
    out = Path(out)
    jobs = []
    for split, n, tag in (("train", n_train, 1), ("val", n_val, 2)):
        (out / split).mkdir(parents=True, exist_ok=True)
        for i in range(-(-n // gc.n_per_shard)):
            ss = np.random.SeedSequence([seed, tag, i])
            jobs.append((out / split / f"shard_{i:04d}.npz", int(ss.generate_state(1)[0]), gc))

    manifest = dict(gen_config=asdict(gc), n_train=n_train, n_val=n_val, seed=seed,
                    git=git_state(), env=environment(), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    mf = out / "manifest.json"
    if mf.exists():
        old = json.loads(mf.read_text())
        if old["gen_config"] != json.loads(json.dumps(asdict(gc))) or old["seed"] != seed:
            raise ValueError(f"{mf} was made with different settings; use a new folder")

    else:
        mf.write_text(json.dumps(manifest, indent=2))

    todo = [j for j in jobs if not Path(j[0]).exists()]
    log(f"{len(jobs) - len(todo)}/{len(jobs)} shards already present, generating {len(todo)}")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    import multiprocessing as mp
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for k, (p, dt) in enumerate(ex.map(_make_shard, todo), 1):
            el = time.time() - t0
            log(f"[{k}/{len(todo)}] {Path(p).parent.name}/{Path(p).name} {dt:.0f} s; eta {el / k * (len(todo) - k) / 60:.1f} min")

    return out


def load_split(folder, max_samples=None):
    """Concatenate the shards of one split (kept in float16 / uint8)."""
    files = sorted(Path(folder).glob("shard_*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    if not files:
        raise FileNotFoundError(f"no shards in {folder}")

    parts = {}
    n = 0
    for f in files:
        with np.load(f) as z:
            for k in z.files:
                parts.setdefault(k, []).append(z[k])

            n += len(z["scale"])

        if max_samples and n >= max_samples:
            break

    d = {k: np.concatenate(v) for k, v in parts.items()}
    if max_samples:
        d = {k: v[:max_samples] for k, v in d.items()}

    return d


#  dihedral augmentation
# Images are (..., rows=y, cols=x). Mirror transforms flip the sign of the
# pseudovector B relative to the polar vector J (B' = det(R) R B), checked
# against the forward model in tests/test_learn.py.
def dihedral(x, y, flip_x: bool, flip_y: bool, transpose: bool, xp=np):
    """Apply one of the 8 symmetries to a batch (N, C, H, W): x = 6/7-channel
    input (B first), y = (Jx, Jy). Works with numpy or torch (xp=torch)."""
    def fl(a, axis):
        return xp.flip(a, axis) if xp is np else xp.flip(a, dims=(axis,))

    Bx, By, Bz, rest = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:]
    Jx, Jy = y[:, 0:1], y[:, 1:2]
    if flip_x:   # x -> -x
        Jx, By, Bz = -Jx, -By, -Bz

    if flip_y:   # y -> -y
        Jy, Bx, Bz = -Jy, -Bx, -Bz

    if transpose:  # x <-> y (mirror in the diagonal)
        Jx, Jy = Jy, Jx
        Bx, By, Bz = -By, -Bx, -Bz

    cat = np.concatenate if xp is np else xp.cat
    x2 = cat([Bx, By, Bz, rest], 1)
    y2 = cat([Jx, Jy], 1)
    for flag, ax in ((flip_x, -1), (flip_y, -2)):
        if flag:
            x2, y2 = fl(x2, ax), fl(y2, ax)

    if transpose:
        x2, y2 = (x2.swapaxes(-1, -2), y2.swapaxes(-1, -2)) if xp is np else (x2.transpose(-1, -2), y2.transpose(-1, -2))

    return x2, y2
