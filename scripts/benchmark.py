"""Run the full benchmark and write figures + a results table.

    python scripts/benchmark.py [--out results] [--quick]

Takes a few minutes on a laptop (the iterative solvers dominate).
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

import qdmsim as q
from qdmsim.diagnose import anomaly_map, flag_regions, net_currents
from qdmsim.provenance import DerivedMap, run
from qdmsim.reconstruct import layout_constrained, posterior_samples

CURRENT = 1e-3          # drive current [A]
CFG = q.InstrumentConfig()
EXTRA_PAD = 48          # solver padding beyond the layout margin [px]


def measure_and_stitch(B, cfg=CFG, correct=True):
    tiles, scratch = q.measure(B, cfg)
    nv, sig, valid = q.stitch(tiles, B.shape[1:], gain_error=cfg.gain_error if correct else 0.0,
                              fit_offsets=correct, light_threshold=0.25 if correct else 0.0)
    Bm, sB = q.to_vector(nv, sig)
    return Bm, sB, valid, scratch


def reconstruct_all(Bm, sB, valid, layout, d, maxiter, save_dir=None):
    """Run the four methods. Each result is saved with its provenance record."""
    s = float(np.median(sB[2][valid]))
    bz = q.inpaint(Bm[2], valid)
    out, t, recs = {}, {}, {}
    t0 = time.time(); (out["Fourier"], kc), recs["Fourier"] = run(q.fourier, bz, layout.dx, d, s); t["Fourier"] = time.time() - t0
    t0 = time.time(); (out["Tikhonov"], lam, _), recs["Tikhonov"] = run(q.tikhonov, bz, layout.dx, d, s); t["Tikhonov"] = time.time() - t0
    prob = q.Problem(np.where(valid, Bm, 0), np.where(valid, sB, np.inf), layout.dx, d,
                     pad=layout.margin + EXTRA_PAD)
    t0 = time.time(); (out["Least squares"], _), recs["Least squares"] = run(q.iterative, prob, lam, maxiter=maxiter); t["Least squares"] = time.time() - t0
    t0 = time.time(); (out["Layout prior"], _), recs["Layout prior"] = run(layout_constrained, prob, lam, layout.metal, maxiter=maxiter); t["Layout prior"] = time.time() - t0
    if save_dir is not None:
        for name, J in out.items():
            slug = name.lower().replace(" ", "_")
            DerivedMap(J, recs[name]).save(Path(save_dir) / f"J_{slug}_d{d * 1e6:g}um.npz")

    return out, dict(kc_d=kc * d, lam=lam, sigma=s, times=t), prob


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def imshow(ax, img, title, cmap="magma", vmax=None, sym=False):
    if sym:
        v = vmax or np.abs(img).max()
        im = ax.imshow(img, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")

    else:
        im = ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax, origin="lower")

    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="fewer standoffs and samples")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    maxiter = 300 if args.quick else 600
    nsamp = 4 if args.quick else 8
    standoffs = [2e-6, 5e-6, 10e-6] if args.quick else [2e-6, 5e-6, 10e-6, 20e-6]
    d0 = 5e-6
    report = {}

    nominal = q.demo_layout()
    layouts = {"nominal": nominal, "short": q.with_short(nominal), "open": q.with_open(nominal)}
    truth = {k: q.ground_truth(L, CURRENT, d0) for k, L in layouts.items()}

    # 1. scenarios
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    vmax = max(np.hypot(*J).max() for J, _ in truth.values())
    for ax, (k, (J, _)) in zip(axs, truth.items()):
        imshow(ax, np.hypot(*J), f"{k}: |J| [A/m]", vmax=vmax)
        ax.contour(layouts[k].fov_metal, [0.5], colors="w", linewidths=0.4)
    fig.tight_layout(); fig.savefig(out / "1_scenarios.png", dpi=130); plt.close(fig)

    # 2. instrument artefacts and their correction
    J, B = truth["nominal"]
    raw, _, _, scratch = measure_and_stitch(B, correct=False)
    Bm, sB, valid, _ = measure_and_stitch(B)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    v = np.abs(B[2]).max()
    imshow(axs[0], B[2] * 1e6, "true Bz [uT]", sym=True, vmax=v * 1e6)
    imshow(axs[1], raw[2] * 1e6, "naive stitch (no flat-field/offsets/mask)", sym=True, vmax=v * 1e6)
    imshow(axs[2], np.where(valid, Bm[2], np.nan) * 1e6, "corrected", sym=True, vmax=v * 1e6)
    err = np.where(valid, Bm[2] - B[2], np.nan)
    err -= np.nanmedian(err)
    imshow(axs[3], err * 1e6, "corrected - true [uT]", sym=True, vmax=4 * CFG.sigma0 * 1e6)
    fig.tight_layout(); fig.savefig(out / "2_instrument.png", dpi=130); plt.close(fig)
    raw_err = raw[2] - B[2]; raw_err -= np.median(raw_err)
    report["stitching"] = dict(raw_rms_uT=float(raw_err.std() * 1e6),
                               corrected_rms_uT=float(np.nanstd(err) * 1e6),
                               sigma0_uT=CFG.sigma0 * 1e6, masked_frac=float(1 - valid.mean()))

    # 3. reconstructions at d0
    recs, info, prob = reconstruct_all(Bm, sB, valid, nominal, d0, maxiter, save_dir=out / "maps")
    fig, axs = plt.subplots(1, 5, figsize=(19, 3.6))
    vmax = np.hypot(*J).max()
    imshow(axs[0], np.hypot(*J), "truth |J|", vmax=vmax)
    rows = []
    cur_true = net_currents(J, nominal)
    for ax, (name, Jr) in zip(axs[1:], recs.items()):
        e = rel(Jr, J)
        cur = net_currents(Jr, nominal)
        cerr = abs(cur["A"][0] - cur_true["A"][0]) / abs(cur_true["A"][0])
        imshow(ax, np.hypot(*Jr), f"{name}\nmap err {e:.2f}, trace-A current err {100 * cerr:.1f}%", vmax=vmax)
        rows.append(dict(method=name, map_rel_err=e, traceA_current_rel_err=cerr, seconds=info["times"][name]))

    fig.tight_layout(); fig.savefig(out / "3_reconstructions.png", dpi=130); plt.close(fig)
    report["reconstruction_d5um"] = rows
    report["parameters_d5um"] = {k: v for k, v in info.items() if k != "times"}

    # 4. standoff sweep
    sweep = {m: {"map": [], "cur": []} for m in recs}
    for d in standoffs:
        Jd, Bd = q.ground_truth(nominal, CURRENT, d)
        Bm_d, sB_d, valid_d, _ = measure_and_stitch(Bd)
        rd, _, _ = reconstruct_all(Bm_d, sB_d, valid_d, nominal, d, maxiter)
        ct = net_currents(Jd, nominal)["A"][0]
        for m, Jr in rd.items():
            sweep[m]["map"].append(rel(Jr, Jd))
            sweep[m]["cur"].append(abs(net_currents(Jr, nominal)["A"][0] - ct) / abs(ct))

        print(f"standoff {d * 1e6:.0f} um done")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.array(standoffs) * 1e6
    for m, r in sweep.items():
        axs[0].plot(x, r["map"], "o-", label=m)
        axs[1].plot(x, 100 * np.array(r["cur"]), "o-", label=m)

    axs[0].set(xlabel="standoff [um]", ylabel="relative L2 error of J map", xscale="log")
    axs[1].set(xlabel="standoff [um]", ylabel="trace-A current error [%]", xscale="log", yscale="log")
    axs[0].legend(fontsize=8)
    for a in axs:
        a.grid(alpha=0.3)

    fig.tight_layout(); fig.savefig(out / "4_standoff.png", dpi=130); plt.close(fig)
    report["standoff_sweep"] = dict(standoff_um=x.tolist(), **{m: r for m, r in sweep.items()})

    # 5. diagnosis
    _, B_nom = q.ground_truth(nominal, CURRENT, d0)
    lam = info["lam"]
    diag = {}
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    for col, k in enumerate(["nominal", "short", "open"]):
        Jt, Bt = truth[k]
        Bm_k, sB_k, valid_k, _ = measure_and_stitch(Bt, q.InstrumentConfig(seed=10 + col))
        dB = np.where(valid_k, Bm_k - B_nom, 0)
        p = q.Problem(dB, np.where(valid_k, sB_k, np.inf), nominal.dx, d0, pad=nominal.margin + EXTRA_PAD)
        dJ, _ = q.iterative(p, lam, maxiter=maxiter)
        _, dJ_std, _ = posterior_samples(p, lam, n=nsamp, seed=col, include_prior=False, maxiter=maxiter)
        z = anomaly_map(dJ, dJ_std)
        flags = flag_regions(z)
        # per-net currents from the full measurement, with error bars
        pf = q.Problem(np.where(valid_k, Bm_k, 0), np.where(valid_k, sB_k, np.inf), nominal.dx, d0,
                       pad=nominal.margin + EXTRA_PAD)
        Jf, _ = q.iterative(pf, lam, maxiter=maxiter)
        _, _, S = posterior_samples(pf, lam, n=nsamp, seed=100 + col, maxiter=maxiter)
        cur = net_currents(Jf, nominal, samples=S)
        expected = net_currents(truth["nominal"][0], nominal)
        diag[k] = dict(flags=[dict(center_px=[round(c, 1) for c in f[0]], peak_z=round(f[1], 1), size_px=f[2]) for f in flags],
                       net_current_mA={n: dict(measured=1e3 * v, std=1e3 * (s or 0), design=1e3 * expected[n][0])
                                       for n, (v, s) in cur.items()})

        imshow(axs[0, col], np.hypot(*Jt), f"{k}: true |J|")
        axs[0, col].contour(nominal.fov_metal, [0.5], colors="w", linewidths=0.4)
        imshow(axs[1, col], z, f"{k}: anomaly |z| vs design", cmap="viridis", vmax=max(10, np.percentile(z, 99.9)))
        axs[1, col].contour(nominal.fov_metal, [0.5], colors="w", linewidths=0.4)
        axs[1, col].contour(z > 5, [0.5], colors="r", linewidths=0.8)
        print(f"diagnosis {k} done: {len(flags)} flagged regions")

    fig.tight_layout(); fig.savefig(out / "5_diagnosis.png", dpi=130); plt.close(fig)
    report["diagnosis"] = diag

    (out / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
