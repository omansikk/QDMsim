"""IR lock-in thermography: register to the layout, find the hot spot, and compare it with the QDM current map.

    python scripts/ir_demo.py [--out results] [--trials 20]

Takes a few minutes. Writes 7_ir.png and ir.json.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import qdmsim as q
from qdmsim import ir
from qdmsim.layout import fa_bias
from qdmsim.thermal import thermal_truth

D = 5e-6
CURRENT = 1e-3


def random_T(rng):
    return ir.Similarity(np.deg2rad(rng.uniform(-6, 6)), rng.uniform(0.9, 1.1),
                         rng.uniform(-25, 25) * 1e-6, rng.uniform(-25, 25) * 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    t0 = time.time()

    L = q.demo_layout()
    design = fa_bias(L)
    m = L.margin

    def chip(res):
        S = fa_bias(q.with_short(L, width=2, resistance=res))
        _, dT = thermal_truth(S, CURRENT)
        bridge = np.argwhere((S.metal & ~design.metal)[m:-m, m:-m]).mean(axis=0)

        return S, dT, bridge

    S, dT, bridge = chip(10.0)
    cam = ir.IRCamera()
    report = {}

    # 1. accuracy at default settings
    reg_err, hs_err = [], []
    for k in range(args.trials):
        Tt = random_T(rng)
        st, li = ir.acquire(S, dT, Tt, cam, seed=k)
        Te, _ = ir.register(st, design, cam)
        reg_err.append(ir.registration_error(Te, Tt, cam))
        (X, Y), _, _ = ir.hot_spot(st, li, Te, cam)
        r, c = ir.chip_to_fov_px(X, Y, L)
        hs_err.append(np.hypot(r - bridge[0], c - bridge[1]) * L.dx)

    reg_err, hs_err = np.array(reg_err), np.array(hs_err)
    report["default"] = dict(trials=args.trials,
                             registration_rms_um=dict(median=1e6 * np.median(reg_err), max=1e6 * reg_err.max()),
                             hotspot_error_um=dict(median=1e6 * np.median(hs_err), max=1e6 * hs_err.max()))
    print(f"default: {time.time() - t0:.0f}s", report["default"])

    # 2. registration vs static-image noise
    noises = [0.01, 0.1, 0.4, 1.0, 2.0, 4.0]
    noise_rows = []
    for nz in noises:
        c2 = replace(cam, static_noise=nz)
        errs = []
        for k in range(5):
            Tt = random_T(rng)
            st, _ = ir.acquire(S, dT, Tt, c2, seed=100 + k)
            Te, _ = ir.register(st, design, c2)
            errs.append(ir.registration_error(Te, Tt, c2))

        errs = np.array(errs)
        noise_rows.append(dict(static_noise=nz, median_err_um=1e6 * np.median(errs),
                               success_rate_lt_1um=float((errs < 1e-6).mean())))
    report["noise_sweep"] = noise_rows
    print(f"noise sweep: {time.time() - t0:.0f}s")

    # 3. hot spot vs short resistance
    res_rows = []
    for res in [1.0, 3.0, 10.0, 30.0]:
        Sr, dTr, br = chip(res)
        errs = []
        for k in range(5):
            Tt = random_T(rng)
            st, li = ir.acquire(Sr, dTr, Tt, cam, seed=200 + k)
            Te, _ = ir.register(st, design, cam)
            (X, Y), _, _ = ir.hot_spot(st, li, Te, cam)
            r, c = ir.chip_to_fov_px(X, Y, L)
            errs.append(np.hypot(r - br[0], c - br[1]) * L.dx)

        p, _ = thermal_truth(Sr, CURRENT)
        frac = float(p[Sr.metal & ~design.metal].sum() / p.sum())
        res_rows.append(dict(short_resistance=res, bridge_power_fraction=frac,
                             median_hotspot_err_um=1e6 * float(np.median(errs)),
                             max_hotspot_err_um=1e6 * float(np.max(errs))))

    report["resistance_sweep"] = res_rows
    print(f"resistance sweep: {time.time() - t0:.0f}s")

    # 3b. hot spot vs lock-in noise (relative to the hot-spot peak)
    li_rows = []
    for nz in [0.02, 0.1, 0.3, 0.6, 1.0, 2.0]:
        c2 = replace(cam, lockin_noise=nz)
        errs = []
        for k in range(8):
            Tt = random_T(rng)
            st, li = ir.acquire(S, dT, Tt, c2, seed=300 + k)
            Te, _ = ir.register(st, design, c2)
            (X, Y), _, _ = ir.hot_spot(st, li, Te, c2)
            r, c = ir.chip_to_fov_px(X, Y, L)
            errs.append(np.hypot(r - bridge[0], c - bridge[1]) * L.dx)

        errs = np.array(errs)
        li_rows.append(dict(lockin_noise=nz, median_hotspot_err_um=1e6 * float(np.median(errs)),
                            within_5um=float((errs < 5e-6).mean())))

    report["lockin_noise_sweep"] = li_rows
    print(f"lock-in sweep: {time.time() - t0:.0f}s")

    # 4. QDM in the same bias, hot spot overlaid
    J, B = q.ground_truth(S, CURRENT, D)
    tiles, _ = q.measure(B, q.InstrumentConfig(seed=7))
    nv, sig, valid = q.stitch(tiles, B.shape[1:], gain_error=0.05)
    Bm, sB = q.to_vector(nv, sig)
    s = float(np.median(sB[2][valid]))
    _, lam, _ = q.tikhonov(q.inpaint(Bm[2], valid), L.dx, D, s)
    prob = q.Problem(np.where(valid, Bm, 0), np.where(valid, sB, np.inf), L.dx, D, pad=L.margin + 48)
    Jr, _ = q.iterative(prob, lam, maxiter=600)
    mag = np.hypot(*Jr)
    Tt = random_T(rng)
    st, li = ir.acquire(S, dT, Tt, cam, seed=999)
    Te, ncc = ir.register(st, design, cam)
    (X, Y), _, ratio = ir.hot_spot(st, li, Te, cam)
    hr, hc = ir.chip_to_fov_px(X, Y, L)
    on_path = mag[int(round(hr)), int(round(hc))] / mag.max()
    report["qdm_overlay"] = dict(hotspot_px=[hr, hc], bridge_px=bridge.tolist(),
                                 qdm_current_at_hotspot_rel=float(on_path),
                                 registration_err_um=1e6 * ir.registration_error(Te, Tt, cam), ncc=ncc)

    # figure
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.5))
    axs[0, 0].imshow(st, cmap="gray", origin="lower"); axs[0, 0].set_title("IR static (metal is dark)", fontsize=9)
    axs[0, 1].imshow(li, cmap="inferno", origin="lower"); axs[0, 1].set_title("IR lock-in amplitude", fontsize=9)
    model = ir.render(ir.emissivity(design), L.dx, Te, cam, cval=ir.EPS_DIELECTRIC)
    axs[0, 2].imshow(st, cmap="gray", origin="lower")
    axs[0, 2].contour(model, [0.5 * (ir.EPS_METAL + ir.EPS_DIELECTRIC)], colors="c", linewidths=0.7)
    axs[0, 2].set_title(f"registered design outline (NCC {ncc:.3f}, err {report['qdm_overlay']['registration_err_um']:.2f} um)", fontsize=9)
    im = axs[1, 0].imshow(mag, cmap="magma", origin="lower")
    axs[1, 0].contour(design.metal[m:-m, m:-m], [0.5], colors="w", linewidths=0.4)
    axs[1, 0].plot(hc, hr, "c+", ms=14, mew=2, label="IR hot spot")
    axs[1, 0].plot(bridge[1], bridge[0], "o", mfc="none", mec="lime", ms=12, label="true short")
    axs[1, 0].legend(fontsize=8, loc="lower right"); axs[1, 0].set_title("QDM |J| (FA bias A to C) + IR hot spot", fontsize=9)
    plt.colorbar(im, ax=axs[1, 0], fraction=0.046)
    for a in axs[0].tolist() + [axs[1, 0]]:
        a.set_xticks([]); a.set_yticks([])

    axs[1, 1].semilogx([r["static_noise"] for r in noise_rows], [r["median_err_um"] for r in noise_rows], "o-")
    axs[1, 1].set(xlabel="static IR noise (emissivity contrast = 0.5)", ylabel="median registration error [um]",
                  yscale="log", title="registration vs noise")
    axs[1, 1].grid(alpha=0.3)
    ax2 = axs[1, 2]
    xs = [r["lockin_noise"] for r in li_rows]
    ax2.semilogx(xs, [r["median_hotspot_err_um"] for r in li_rows], "o-", color="C0")
    ax2.set(xlabel="lock-in noise / hot-spot peak", ylabel="median hot spot to short distance [um]",
            yscale="log", title="hot-spot localisation vs lock-in SNR")
    ax2.grid(alpha=0.3)
    ax3 = ax2.twinx()
    ax3.semilogx(xs, [r["within_5um"] for r in li_rows], "s--", color="C1")
    ax3.set_ylabel("fraction within 5 um", color="C1"); ax3.set_ylim(-0.05, 1.05)
    fig.tight_layout(); fig.savefig(out / "7_ir.png", dpi=130); plt.close(fig)
    (out / "ir.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
