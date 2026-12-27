"""Calibrate the anomaly-map threshold: false-alarm rate vs detection power.

    python scripts/calibrate.py [--out results] [--n-null 40] [--n-short 10]

The instrument state (tiles, offsets, scratch) is held fixed and only the
noise changes between trials. The posterior std of the difference
reconstruction's noise then does not depend on the data, so it is computed once
(``--n-std`` RTO samples) and each trial costs one solve.

* Null trials: a healthy chip. Record the largest smoothed |z| in the image.
  Its distribution sets the threshold for a given per-image false-alarm rate.
  Smoothing correlates neighbouring pixels, so  5-sigma is not necessarily right.

* Short trials: the chip with an A-to-C short, at several drive currents.
  Signal scales with drive while noise does not, so this sweeps the leak
  current through the short. A detection counts only if the peak |z| inside
  the defect region (the bridge plus net C, dilated by the standoff) exceeds
  the threshold.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi

import qdmsim as q
from qdmsim.diagnose import anomaly_map, net_currents, net_cuts
from qdmsim.reconstruct import posterior_samples

D = 5e-6
EXTRA_PAD = 48
BASE_SEED = 3


def stitched(B, noise_seed):
    cfg = q.InstrumentConfig(seed=BASE_SEED, noise_seed=noise_seed)
    tiles, _ = q.measure(B, cfg)
    nv, sig, valid = q.stitch(tiles, B.shape[1:], gain_error=cfg.gain_error)
    Bm, sB = q.to_vector(nv, sig)

    return Bm, sB, valid


def problem(dB, sB, valid, L):
    return q.Problem(np.where(valid, dB, 0), np.where(valid, sB, np.inf), L.dx, D, pad=L.margin + EXTRA_PAD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-null", type=int, default=40)
    ap.add_argument("--n-short", type=int, default=10)
    ap.add_argument("--n-std", type=int, default=16)
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--currents", default="1,0.3,0.1,0.05,0.03,0.02,0.01",
                    help="drive currents in mA for the short trials")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    L = q.demo_layout()
    S = q.with_short(L)
    unit = 1e-3
    _, B_nom1 = q.ground_truth(L, unit, D)   # field per 1 mA
    J_s1, B_s1 = q.ground_truth(S, unit, D)
    leak_per_mA = net_currents(J_s1, L)["C"][0] / unit   # A in net C per A of drive

    # defect region: bridge pixels + net C, dilated by ~standoff
    m = L.margin
    region = (S.metal & ~L.metal)[m:-m, m:-m]
    labC, _ = ndi.label(L.fov_metal)
    rows, col = net_cuts(L)["C"]
    c_label = np.bincount(labC[rows, col][labC[rows, col] > 0]).argmax()
    region |= labC == c_label
    region = ndi.binary_dilation(region, iterations=int(round(D / L.dx)))

    # estimator noise std, once (depends only on noise map, mask and regulariser)
    t0 = time.time()
    Bm, sB, valid = stitched(B_nom1, noise_seed=10_000)
    s = float(np.median(sB[2][valid]))
    _, lam, _ = q.tikhonov(q.inpaint(Bm[2], valid), L.dx, D, s)
    p0 = problem(Bm - B_nom1, sB, valid, L)
    _, dJ_std, _ = posterior_samples(p0, lam, n=args.n_std, seed=1, include_prior=False,
                                     maxiter=args.maxiter)
    print(f"std map from {args.n_std} samples: {time.time() - t0:.0f} s, lambda={lam:.3g}")

    def zmax(B_true, B_design, seed):
        Bm, sB, valid = stitched(B_true, seed)
        dJ, _ = q.iterative(problem(Bm - B_design, sB, valid, L), lam, maxiter=args.maxiter)
        z = anomaly_map(dJ, dJ_std)

        return float(z.max()), float(z[region].max()), float(z[~region].max())

    # null trials (healthy chip at 1 mA)
    null = []
    for i in range(args.n_null):
        null.append(zmax(B_nom1, B_nom1, seed=i)[0])
        if (i + 1) % 10 == 0:
            print(f"null {i + 1}/{args.n_null}  ({time.time() - t0:.0f} s)")

    null = np.array(null)

    # short trials across drive current
    currents = [float(c) * 1e-3 for c in args.currents.split(",")]
    short = {}
    for I in currents:
        rows_ = [zmax(B_s1 * I / unit, B_nom1 * I / unit, seed=1000 + j) for j in range(args.n_short)]
        short[I] = np.array(rows_)  # (n, 3): image max, in-region max, outside max
        print(f"short @ {I * 1e3:.3g} mA: median in-region z {np.median(short[I][:, 1]):.1f}  ({time.time() - t0:.0f} s)")

    # thresholds for target per-image false-alarm rates
    thr = {far: float(np.quantile(null, 1 - far)) for far in (0.1, 0.05, 0.025)}
    thr_max = float(null.max())
    summary = dict(
        n_null=len(null), null_max_z=dict(mean=float(null.mean()), std=float(null.std()), max=thr_max),
        thresholds_per_image_far={str(k): v for k, v in thr.items()},
        false_alarms_at_z5=int((null > 5).sum()),
        leak_uA_per_mA_drive=1e3 * leak_per_mA,
        detection=[], lam=lam,
    )

    use = thr[0.05]
    for I, r in short.items():
        summary["detection"].append(dict(
            drive_mA=I * 1e3, leak_uA=1e6 * leak_per_mA * I,
            detect_rate_at_far5=float((r[:, 1] > use).mean()),
            detect_rate_at_z5=float((r[:, 1] > 5).mean()),
            false_flag_outside_rate=float((r[:, 2] > use).mean()),
            median_z_in_region=float(np.median(r[:, 1]))))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].hist(null, bins=15, color="C0", alpha=0.8)
    for far, t in thr.items():
        axs[0].axvline(t, color="k", ls="--", lw=0.8)
        axs[0].text(t, axs[0].get_ylim()[1] * 0.9, f" {int(far * 100)}%", fontsize=8)

    axs[0].axvline(5, color="r", lw=1)
    axs[0].set(xlabel="max smoothed |z| on a healthy chip", ylabel="trials",
               title=f"null distribution ({len(null)} noise draws)")
    leak = [d["leak_uA"] for d in summary["detection"]]
    axs[1].plot(leak, [d["detect_rate_at_far5"] for d in summary["detection"]], "o-",
                label=f"threshold for 5% false alarms (|z|>{use:.1f})")
    axs[1].plot(leak, [d["detect_rate_at_z5"] for d in summary["detection"]], "s--", label="|z| > 5")
    axs[1].set(xscale="log", xlabel="leak current through the short [uA]", ylabel="detection rate",
               title=f"short detection, d = {D * 1e6:.0f} um, sigma ~ {s * 1e6:.2f} uT/px", ylim=(-0.05, 1.05))
    axs[1].legend(fontsize=8); axs[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "6_calibration.png", dpi=130); plt.close(fig)
    (out / "calibration.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
