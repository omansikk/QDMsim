"""Training loop with non-GPU-burning defaults.

    python scripts/train_learned.py --data data/learn --run runs/unet_base

Heat control (all on by default, see RUN_GPU.md):
  * duty cycle: after each step, sleep so that compute is ``--duty`` of wall time
  * temperature guard: polls nvidia-smi; above ``--max-temp`` C it checkpoints
    and pauses until the GPU is below ``--resume-temp`` C
  * optional ``--max-power-frac``: pause while power draw > frac * power limit
  * small batch (8), bf16 autocast when supported, ``--max-minutes`` budget
Robustness: atomic checkpoints every ``--ckpt-minutes`` and at each epoch;
rerunning the same command resumes; Ctrl-C / SIGTERM saves and exits.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .data import N_BASE_CH, dihedral, load_split
from .model import field_loss, n_params
from .unrolled import build_model



class GpuGuard:
    def __init__(self, index=0, max_temp=75, resume_temp=65, max_power_frac=None, log=print):
        self.index, self.max_temp, self.resume_temp = index, max_temp, resume_temp
        self.max_power_frac = max_power_frac
        self.log = log
        self.ok = shutil.which("nvidia-smi") is not None
        if not self.ok:
            log("nvidia-smi not found: temperature guard off (duty cycle still applies)")

    def read(self):
        """(temperature C, power W, power limit W) or Nones."""
        if not self.ok:
            return None, None, None

        try:
            out = subprocess.run(
                ["nvidia-smi", f"--id={self.index}", "--query-gpu=temperature.gpu,power.draw,power.limit",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
            vals = [float(v) if v.strip() not in ("[N/A]", "N/A", "") else None for v in out.strip().split(",")]

            return tuple(vals + [None] * (3 - len(vals)))[:3]

        except Exception as e:  # noqa: BLE001 - never crash training over telemetry
            self.log(f"nvidia-smi failed ({e}); temperature guard off")
            self.ok = False

            return None, None, None

    def too_hot(self, t, p, plim):
        if t is not None and t >= self.max_temp:
            return f"{t:.0f} C >= {self.max_temp} C"

        if self.max_power_frac and p and plim and p > self.max_power_frac * plim:
            return f"{p:.0f} W > {self.max_power_frac:.2f} x {plim:.0f} W"

        return None

    def cool_down(self, stop_flag):
        t0 = time.time()
        while not stop_flag():
            time.sleep(10)
            t, _, _ = self.read()
            if t is None or t <= self.resume_temp:
                break

        return time.time() - t0


def save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_model(path, map_location="cpu"):
    """Model from best.pt / last.pt (eval mode) and its checkpoint dict."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = build_model(ck["model_cfg"])
    m.load_state_dict(ck["model"])
    m.eval()

    return m, ck


def rel_mse(pred, y):
    """Per-sample relative squared error ||pred - y||^2 / ||y||^2 (the eval metric, squared)."""
    num = ((pred.float() - y.float()) ** 2).sum((1, 2, 3))
    den = (y.float() ** 2).sum((1, 2, 3)).clamp_min(1e-12)

    return num / den


def make_inputs(d, idx, design):
    x = torch.from_numpy(d["x"][idx])
    if design:
        x = torch.cat([x, torch.from_numpy(d["design"][idx])[:, None].to(x.dtype)], 1)

    return x, torch.from_numpy(d["y"][idx])


@torch.no_grad()
def validate(model, val, args, device, amp_dtype):
    model.eval()
    errs = []
    for i in range(0, len(val["scale"]), args.batch):
        idx = np.arange(i, min(i + args.batch, len(val["scale"])))
        x, y = make_inputs(val, idx, args.design)
        x, y = x.to(device).float(), y.to(device).float()
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            p = model(x)

        errs.append(rel_mse(p, y).sqrt().cpu())

    model.train()
    e = torch.cat(errs).numpy()

    return float(np.mean(e)), float(np.median(e))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder (train/, val/) from make_dataset.py")
    ap.add_argument("--run", required=True, help="run folder: checkpoints, log.csv, run.json")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint in --run")
    ap.add_argument("--device", default="auto", help="auto | cuda | cuda:1 | cpu | mps")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--arch", choices=["unet", "unrolled"], default="unet",
                    help="plain U-Net, or physics data steps alternating with small U-Nets (unrolled.py)")
    ap.add_argument("--stages", type=int, default=4, help="unrolled only: number of data step + clean-up stages")
    ap.add_argument("--base", type=int, default=None,
                    help="U-Net width; default 32 for unet, 16 per stage for unrolled (both ~6.9M params)")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--out", choices=["J", "g"], default="J", help="predict J, or a stream function g (div-free J)")
    ap.add_argument("--design", action="store_true", help="add the drawn layout as a 7th input channel")
    ap.add_argument("--phys", type=float, default=0.0, help="weight of the field loss: field of J_pred - J_true, in units of the noise (try 0.01)")
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    ap.add_argument("--max-train", type=int, default=None, help="use only the first N training samples")
    ap.add_argument("--workers-threads", type=int, default=None, help="torch CPU threads")
    # heat / time controls
    ap.add_argument("--duty", type=float, default=0.6, help="fraction of wall time spent computing (1 = no throttle)")
    ap.add_argument("--max-temp", type=float, default=75, help="pause above this GPU temperature [C]")
    ap.add_argument("--resume-temp", type=float, default=65, help="resume below this temperature [C]")
    ap.add_argument("--max-power-frac", type=float, default=None, help="pause while power > frac x limit")
    ap.add_argument("--gpu-index", type=int, default=0, help="nvidia-smi index of the GPU in use")
    ap.add_argument("--check-every", type=int, default=20, help="steps between temperature reads")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop (resumable) after this much wall time")
    ap.add_argument("--ckpt-minutes", type=float, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.base is None:
        args.base = 16 if args.arch == "unrolled" else 32

    if args.arch == "unrolled" and args.out != "J":
        ap.error("--out g is only for --arch unet")

    return args


def model_config(args):
    cfg = dict(in_ch=N_BASE_CH + int(args.design), base=args.base, depth=args.depth)
    if args.arch == "unrolled":
        return dict(cfg, arch="unrolled", stages=args.stages)

    return dict(cfg, out=args.out)


def pick_device(name):
    if name != "auto":
        return torch.device(name)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def main(argv=None):
    args = parse_args(argv)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    logf = open(run / "train.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    device = pick_device(args.device)
    if args.workers_threads:
        torch.set_num_threads(args.workers_threads)

    try:
        os.nice(5)

    except (AttributeError, OSError):
        pass

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        idx = device.index or 0
        log(f"device {torch.cuda.get_device_name(idx)}")

    amp_dtype = None
    if args.amp in ("bf16", "auto") and device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16

    elif args.amp == "fp16" and device.type == "cuda":
        amp_dtype = torch.float16

    log(f"device={device} amp={amp_dtype}")

    train = load_split(Path(args.data) / "train", args.max_train)
    val = load_split(Path(args.data) / "val")
    n = len(train["scale"])
    H, W = train["x"].shape[-2:]
    log(f"train {n} samples, val {len(val['scale'])}, image {H}x{W}")

    torch.manual_seed(args.seed)
    model = build_model(model_config(args)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = n // args.batch
    total = steps_per_epoch * args.epochs
    warm = min(500, total // 20 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
    state = dict(epoch=0, step=0, best=float("inf"), wall=0.0, cooling=0.0)
    model_cfg = model.cfg

    last = run / "last.pt"
    if last.exists() and not args.fresh:
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck["model_cfg"] != model_cfg:
            raise SystemExit(f"{last} has model {ck['model_cfg']}, args give {model_cfg}; use --fresh or a new --run")

        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); state.update(ck["state"])
        np.random.set_state(ck["np_rng"])
        log(f"resumed from {last}: epoch {state['epoch']}, step {state['step']}, best val {state['best']:.4f}")

    else:
        np.random.seed(args.seed)
        from ..provenance import environment, git_state
        manifest = json.loads((Path(args.data) / "manifest.json").read_text()) if (Path(args.data) / "manifest.json").exists() else None
        (run / "run.json").write_text(json.dumps(dict(args=vars(args), model_cfg=model_cfg, n_params=n_params(model),
                                                      dataset=manifest, git=git_state(), env=environment(),
                                                      torch=torch.__version__), indent=2, default=str))

    log(f"model {n_params(model) / 1e6:.2f} M params, {steps_per_epoch} steps/epoch, {args.epochs} epochs")

    def checkpoint(path=last):
        save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         scaler=scaler.state_dict(), state=state, model_cfg=model_cfg, args=vars(args),
                         np_rng=np.random.get_state()), path)

    stop = {"flag": False}

    def on_signal(sig, frame):
        log(f"signal {sig}: saving and stopping after this step")
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    try:
        signal.signal(signal.SIGTERM, on_signal)

    except (AttributeError, ValueError):
        pass

    guard = GpuGuard(args.gpu_index, args.max_temp, args.resume_temp, args.max_power_frac, log) if device.type == "cuda" else None
    csvf = open(run / "log.csv", "a", newline="")
    writer = csv.writer(csvf)
    if csvf.tell() == 0:
        writer.writerow(["epoch", "step", "train_rel_err", "val_mean", "val_median", "lr", "gpu_temp", "gpu_power", "wall_min", "cooling_min"])
    t_start = time.time() - state["wall"]
    t_ck = time.time()
    temp = power = None
    model.train()
    while state["epoch"] < args.epochs and not stop["flag"]:
        perm = np.random.permutation(n)
        start = (state["step"] - state["epoch"] * steps_per_epoch) * args.batch   # resume mid-epoch
        run_loss, run_n = 0.0, 0
        for b in range(start, steps_per_epoch * args.batch, args.batch):
            t0 = time.time()
            idx = np.sort(perm[b:b + args.batch])
            x, y = make_inputs(train, idx, args.design)
            x, y = x.to(device, non_blocking=True).float(), y.to(device, non_blocking=True).float()
            fx, fy, tr = (bool(v) for v in np.random.randint(0, 2, 3))
            x, y = dihedral(x, y, fx, fy, tr, xp=torch)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                p = model(x)

            loss = rel_mse(p, y).mean()
            if args.phys > 0:
                loss = loss + args.phys * field_loss(p, y, x).mean()

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            state["step"] += 1
            run_loss += float(loss.detach()); run_n += 1
            if device.type == "cuda":
                torch.cuda.synchronize()

            dt = time.time() - t0
            if args.duty < 1:
                time.sleep(dt * (1 - args.duty) / args.duty)

            if guard and state["step"] % args.check_every == 0:
                temp, power, plim = guard.read()
                why = guard.too_hot(temp, power, plim)
                if why:
                    log(f"too hot ({why}): checkpoint and cool down to {args.resume_temp} C")
                    checkpoint()
                    state["cooling"] += guard.cool_down(lambda: stop["flag"])
                    log(f"resuming after {state['cooling'] / 60:.1f} min total cooling")

            state["wall"] = time.time() - t_start
            if state["step"] % 50 == 0:
                log(f"ep {state['epoch']} step {state['step']}/{total} loss {run_loss / run_n:.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {dt * 1e3:.0f} ms/step"
                    + (f" {temp:.0f} C" if temp is not None else "") + (f" {power:.0f} W" if power else ""))

            if time.time() - t_ck > args.ckpt_minutes * 60:
                checkpoint(); t_ck = time.time()

            if args.max_minutes and state["wall"] > args.max_minutes * 60:
                log("time budget reached")
                stop["flag"] = True

            if stop["flag"]:
                break

        if stop["flag"] and state["step"] % steps_per_epoch != 0:
            break

        vm, vmed = validate(model, val, args, device, amp_dtype)
        state["epoch"] += 1
        writer.writerow([state["epoch"], state["step"], (run_loss / max(run_n, 1)) ** 0.5, vm, vmed,
                         sched.get_last_lr()[0], temp, power, state["wall"] / 60, state["cooling"] / 60]); csvf.flush()
        log(f"epoch {state['epoch']}: val rel err mean {vm:.4f} median {vmed:.4f}"
            + (f"; data-step tau {[round(t, 3) for t in model.log_tau.exp().tolist()]}" if args.arch == "unrolled" else ""))
        if vm < state["best"]:
            state["best"] = vm
            checkpoint(run / "best.pt")

        checkpoint(); t_ck = time.time()

    checkpoint()
    log(f"stopped at epoch {state['epoch']} step {state['step']}; best val {state['best']:.4f}; "
        f"wall {state['wall'] / 60:.1f} min (cooling {state['cooling'] / 60:.1f} min)")
    csvf.close(); logf.close()

    return state


if __name__ == "__main__":
    main()
