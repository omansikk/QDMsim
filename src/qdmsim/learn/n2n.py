"""Noise2Noise denoiser for stitched vector field maps.

Real QDM data come with no clean targets. Noise2Noise (Lehtinen et al. 2018) does not need any.
Train a network to map one noisy measurement to a second, independent noisy measurement of the same field.
With zero-mean noise, the minimiser of the expected squared error is the clean field.
A QDM can take repeated acquisitions of the same chip, so pairs are cheap.

Here pairs are two acquisitions of the same simulated chip in the same
instrument state (tiles, scratches, offsets), with independent shot noise.
Network input (5, H, W): B / s (3), valid mask, sigma / s; target B2 / s.
Loss: inverse-variance weighted MSE over pixels valid in both. The network
predicts a correction to the noisy input (residual learning).

    python scripts/make_n2n_dataset.py --out data/n2n --n-train 3000 --n-val 300
    python scripts/train_n2n.py --data data/n2n --run runs/n2n
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

IN_CH = 5


@dataclass
class PairConfig:
    n_per_shard: int = 100
    standoff_um: tuple = (1.0, 20.0)
    current_mA: tuple = (0.2, 5.0)
    sigma0_uT: tuple = (0.1, 1.0)
    offset_rms_uT: tuple = (0.0, 2.0)
    n_scratches: tuple = (0, 2)
    width: tuple = (3, 9)
    n_driven: tuple = (2, 4)


def _loguni(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def normalise_pair(B, sigma, valid):
    """Input (5, H, W) and scale s for one measurement. ``sigma``: (3, H, W)."""
    valid = np.asarray(valid, bool)
    Bv = np.where(valid, B, 0.0)
    s = float(np.sqrt(np.mean(Bv[:, valid] ** 2))) + 1e-30
    sz = np.where(valid & np.isfinite(sigma[2]), np.clip(sigma[2] / s, 0, 10), 0.0)
    x = np.concatenate([Bv / s, valid[None].astype(float), sz[None]]).astype(np.float32)

    return x, s


def draw_pair(rng, pc: PairConfig):
    from ..generate import random_chip
    from ..instrument import InstrumentConfig, measure
    from ..processing import stitch, to_vector
    from ..simulate import ground_truth

    chip = random_chip(rng, width=tuple(pc.width), n_driven=tuple(pc.n_driven))
    d = _loguni(rng, *pc.standoff_um) * 1e-6
    _, B = ground_truth(chip.actual, _loguni(rng, *pc.current_mA) * 1e-3, d)
    seed = int(rng.integers(1 << 30))
    base = dict(sigma0=_loguni(rng, *pc.sigma0_uT) * 1e-6, offset_rms=float(rng.uniform(*pc.offset_rms_uT)) * 1e-6,
                n_scratches=int(rng.integers(pc.n_scratches[0], pc.n_scratches[1] + 1)), seed=seed)
    out = []
    for k in range(2):
        cfg = InstrumentConfig(noise_seed=seed + 1 + k, **base)
        tiles, _ = measure(B, cfg)
        nv, sig, valid = stitch(tiles, B.shape[1:], gain_error=cfg.gain_error)
        Bm, sB = to_vector(nv, sig)
        out.append((np.where(valid, Bm, 0.0), np.where(valid, sB, np.inf), valid))

    return out, B, dict(standoff=d, sigma0=base["sigma0"])


def _make_shard(args):
    path, seed, pc = args
    path = Path(path)
    if path.exists():
        return str(path), 0.0
    t0 = time.time()
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("x", "t", "w", "clean", "scale", "standoff", "sigma0")}
    for _ in range(pc.n_per_shard):
        (m1, m2), B, meta = draw_pair(rng, pc)
        x, s = normalise_pair(*m1)
        B2, s2, v2 = m2
        both = m1[2] & v2
        # inverse-variance weight relative to the input's median noise
        sref = np.median(m1[1][2][m1[2]])
        w = np.where(both, (sref / np.where(both, s2[2], 1.0)) ** 2, 0.0)
        cols["x"].append(x.astype(np.float16))
        cols["t"].append((B2 / s).astype(np.float16))
        cols["w"].append(w.astype(np.float16))
        cols["clean"].append((B / s).astype(np.float16))
        cols["scale"].append(s)
        cols["standoff"].append(meta["standoff"])
        cols["sigma0"].append(meta["sigma0"])

    arrs = {k: np.stack(v) if k in ("x", "t", "w", "clean") else np.asarray(v) for k, v in cols.items()}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)

    return str(path), time.time() - t0


def make_dataset(out, n_train, n_val, pc: PairConfig = PairConfig(), seed=777, workers=None):
    """Sharded, resumable pair dataset under out/train and out/val."""
    out = Path(out)
    jobs = []
    for split, n, off in (("train", n_train, 0), ("val", n_val, 10_000)):
        (out / split).mkdir(parents=True, exist_ok=True)
        for i in range(math.ceil(n / pc.n_per_shard)):
            jobs.append((out / split / f"shard_{i:04d}.npz", seed + off + i, pc))

    from ..provenance import environment, git_state
    (out / "manifest.json").write_text(json.dumps(dict(kind="n2n_pairs", n_train=n_train, n_val=n_val,
                                                       config=asdict(pc), seed=seed, git=git_state(),
                                                       env=environment()), indent=2, default=str))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, (p, dt) in enumerate(ex.map(_make_shard, jobs)):
            print(f"[{i + 1}/{len(jobs)}] {p} ({dt:.0f} s)" if dt else f"[{i + 1}/{len(jobs)}] {p} exists", flush=True)

    print(f"done in {time.time() - t0:.0f} s")


def load_split(folder, max_n=None):
    files = sorted(Path(folder).glob("shard_*.npz"))
    parts = [dict(np.load(f)) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if max_n:
        d = {k: v[:max_n] for k, v in d.items()}

    return d


def dihedral_B(arrs_B, arrs_scalar, flip_x, flip_y, transpose, xp=np):
    """Apply one of the 8 symmetries.
    ``arrs_B``: tensors whose first 3 channels are (Bx, By, Bz) of a pseudovector field
    (other channels are  scalars)
    ``arrs_scalar``: purely scalar tensors. Shapes (N, C, H, W)."""
    def fl(a, ax):
        return xp.flip(a, ax) if xp is np else xp.flip(a, dims=(ax,))
    cat = np.concatenate if xp is np else xp.cat
    outB = []
    for a in arrs_B:
        Bx, By, Bz, rest = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:]
        if flip_x:
            By, Bz = -By, -Bz

        if flip_y:
            Bx, Bz = -Bx, -Bz

        if transpose:
            Bx, By, Bz = -By, -Bx, -Bz

        outB.append(cat([Bx, By, Bz, rest], 1))
    out = outB + list(arrs_scalar)
    res = []
    for a in out:
        if flip_x:
            a = fl(a, -1)

        if flip_y:
            a = fl(a, -2)

        if transpose:
            a = a.swapaxes(-1, -2) if xp is np else a.transpose(-1, -2)

        res.append(a)

    return res




def build_model(base=32, depth=4):
    import torch.nn as nn

    from .model import UNet

    m = UNet(in_ch=IN_CH, base=base, depth=depth, out="J")
    m.head = nn.Conv2d(m.head.in_channels, 3, 1)
    nn.init.zeros_(m.head.weight); nn.init.zeros_(m.head.bias)   # start as the identity
    m.cfg = dict(base=base, depth=depth, kind="n2n")

    return m


def predict_n(model, x):
    """Residual prediction: denoised B / s = input B / s + network output."""
    return x[:, :3] + model(x)


def wmse(pred, target, w):
    return ((pred.float() - target.float()) ** 2 * w.float()[:, None]).sum((1, 2, 3)) / (3 * w.float().sum((1, 2)).clamp_min(1))


def load_model(path, map_location="cpu"):
    import torch
    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = {k: v for k, v in ck["model_cfg"].items() if k != "kind"}
    m = build_model(**cfg)
    m.load_state_dict(ck["model"])
    m.eval()

    return m, ck


def denoise(model, B, sigma, valid, device="cpu"):
    """Denoise one stitched map (3, H, W) [T]. Returns B_hat [T].
    H, W must be divisible by 2**depth (160 works)."""
    import torch
    x, s = normalise_pair(B, sigma, valid)
    with torch.no_grad():
        p = predict_n(model, torch.from_numpy(x)[None].to(device)).cpu().numpy()[0]

    return p * s



def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--workers-threads", type=int, default=None)
    ap.add_argument("--duty", type=float, default=0.6, help="fraction of wall time spent computing")
    ap.add_argument("--max-temp", type=float, default=75)
    ap.add_argument("--resume-temp", type=float, default=65)
    ap.add_argument("--max-power-frac", type=float, default=None)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--check-every", type=int, default=20)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--ckpt-minutes", type=float, default=5)
    ap.add_argument("--seed", type=int, default=0)

    return ap.parse_args(argv)


def validate(model, val, args, device, amp_dtype):
    """The N2N loss against the second noisy map and the error
    against the clean field relative to the input's error (< 1 means it denoises)."""
    import torch
    model.eval()
    l_n2n, gain = [], []
    with torch.no_grad():
        for i in range(0, len(val["scale"]), args.batch):
            sl = slice(i, i + args.batch)
            x = torch.from_numpy(val["x"][sl]).to(device).float()
            t = torch.from_numpy(val["t"][sl]).to(device).float()
            w = torch.from_numpy(val["w"][sl]).to(device).float()
            c = torch.from_numpy(val["clean"][sl]).to(device).float()
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                p = predict_n(model, x)

            m = x[:, 3]
            l_n2n.append(wmse(p, t, w).cpu())
            # offsets are not identifiable: compare after removing per-component means
            def demean(a):
                return a - (a * m[:, None]).sum((2, 3), keepdim=True) / m.sum((1, 2))[:, None, None, None]

            e_out = ((demean(p.float() - c) ** 2) * m[:, None]).sum((1, 2, 3))
            e_in = ((demean(x[:, :3] - c) ** 2) * m[:, None]).sum((1, 2, 3))
            gain.append((e_out / e_in).sqrt().cpu())

    model.train()

    return float(torch.cat(l_n2n).mean()), float(torch.cat(gain).median())


def main(argv=None):
    import csv

    import torch

    from .train import GpuGuard, pick_device, save_atomic
    from .model import n_params

    args = parse_args(argv)
    run = Path(args.run); run.mkdir(parents=True, exist_ok=True)
    logf = open(run / "train.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    device = pick_device(args.device)
    if args.workers_threads:
        torch.set_num_threads(args.workers_threads)
    try:
        os.nice(5)

    except (AttributeError, OSError):
        pass

    amp_dtype = None
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if args.amp in ("bf16", "auto") and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16

        elif args.amp == "fp16":
            amp_dtype = torch.float16

    log(f"device={device} amp={amp_dtype}")
    train = load_split(Path(args.data) / "train", args.max_train)
    val = load_split(Path(args.data) / "val")
    n = len(train["scale"])
    log(f"train {n} pairs, val {len(val['scale'])}")

    torch.manual_seed(args.seed)
    model = build_model(args.base, args.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    spe = max(1, n // args.batch)
    total = spe * args.epochs
    warm = min(500, total // 20 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
    state = dict(epoch=0, step=0, best=float("inf"), wall=0.0, cooling=0.0)
    last = run / "last.pt"
    if last.exists() and not args.fresh:
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck["model_cfg"] != model.cfg:
            raise SystemExit(f"{last} has model {ck['model_cfg']}; use --fresh or a new --run")

        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); state.update(ck["state"]); np.random.set_state(ck["np_rng"])
        log(f"resumed: epoch {state['epoch']} step {state['step']}")

    else:
        np.random.seed(args.seed)
        from ..provenance import environment, git_state
        mf = Path(args.data) / "manifest.json"
        (run / "run.json").write_text(json.dumps(dict(args=vars(args), model_cfg=model.cfg, n_params=n_params(model),
                                                      dataset=json.loads(mf.read_text()) if mf.exists() else None,
                                                      git=git_state(), env=environment(), torch=torch.__version__),
                                                      indent=2, default=str))

    log(f"model {n_params(model) / 1e6:.2f} M params, {spe} steps/epoch, {args.epochs} epochs")

    def checkpoint(path=last):
        save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         scaler=scaler.state_dict(), state=state, model_cfg=model.cfg, args=vars(args),
                         np_rng=np.random.get_state()), path)

    stop = {"flag": False}

    def on_signal(sig, frame):
        log(f"signal {sig}: saving and stopping"); stop["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    try:
        signal.signal(signal.SIGTERM, on_signal)

    except (AttributeError, ValueError):
        pass

    guard = GpuGuard(args.gpu_index, args.max_temp, args.resume_temp, args.max_power_frac, log) if device.type == "cuda" else None
    csvf = open(run / "log.csv", "a", newline="")
    wr = csv.writer(csvf)
    if csvf.tell() == 0:
        wr.writerow(["epoch", "step", "train_loss", "val_n2n_loss", "val_gain_vs_input", "lr", "gpu_temp", "wall_min", "cooling_min"])

    t_start = time.time() - state["wall"]; t_ck = time.time(); temp = None
    model.train()
    while state["epoch"] < args.epochs and not stop["flag"]:
        perm = np.random.permutation(n)
        start = (state["step"] - state["epoch"] * spe) * args.batch
        rl, rn = 0.0, 0
        for b in range(start, spe * args.batch, args.batch):
            t0 = time.time()
            idx = np.sort(perm[b:b + args.batch])
            x = torch.from_numpy(train["x"][idx]).to(device).float()
            t = torch.from_numpy(train["t"][idx]).to(device).float()
            w = torch.from_numpy(train["w"][idx]).to(device).float()[:, None]
            fx, fy, tr = (bool(v) for v in np.random.randint(0, 2, 3))
            x, t, w = dihedral_B([x, t], [w], fx, fy, tr, xp=torch)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                p = predict_n(model, x)

            loss = wmse(p, t, w[:, 0]).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            state["step"] += 1; rl += float(loss.detach()); rn += 1
            if device.type == "cuda":
                torch.cuda.synchronize()

            dt = time.time() - t0
            if args.duty < 1:
                time.sleep(dt * (1 - args.duty) / args.duty)

            if guard and state["step"] % args.check_every == 0:
                temp, power, plim = guard.read()
                why = guard.too_hot(temp, power, plim)
                if why:
                    log(f"too hot ({why}): checkpoint and cool down"); checkpoint()
                    state["cooling"] += guard.cool_down(lambda: stop["flag"])

            state["wall"] = time.time() - t_start
            if state["step"] % 50 == 0:
                log(f"ep {state['epoch']} step {state['step']}/{total} loss {rl / rn:.4f} {dt * 1e3:.0f} ms/step"
                    + (f" {temp:.0f} C" if temp is not None else ""))

            if time.time() - t_ck > args.ckpt_minutes * 60:
                checkpoint(); t_ck = time.time()

            if args.max_minutes and state["wall"] > args.max_minutes * 60:
                log("time budget reached"); stop["flag"] = True

            if stop["flag"]:
                break

        if stop["flag"] and state["step"] % spe != 0:
            break

        vl, vg = validate(model, val, args, device, amp_dtype)
        state["epoch"] += 1
        wr.writerow([state["epoch"], state["step"], rl / max(rn, 1), vl, vg, sched.get_last_lr()[0], temp,
                     state["wall"] / 60, state["cooling"] / 60]); csvf.flush()
        log(f"epoch {state['epoch']}: val N2N loss {vl:.4f}, error vs clean / input error {vg:.3f}")
        if vl < state["best"]:      # select on the N2N loss: no clean data on a real instrument
            state["best"] = vl
            checkpoint(run / "best.pt")

        checkpoint(); t_ck = time.time()

    checkpoint()
    log(f"stopped at epoch {state['epoch']}; best val N2N loss {state['best']:.4f}")
    csvf.close(); logf.close()

    return state
