"""Fourier vs TV (and the other methods) across standoff, after arXiv:2402.17781.

    python scripts/tv_compare.py [--out results] [--standoffs 1,2,5,10,20]

The paper found Fourier inversion from Bx, By (F_XY) best at small standoff,
and a Bayesian Bz-only TV method better beyond a critical standoff.
This reruns that comparison on the QDMsim chip, with the TV strength chosen by an
L-curve as in the paper. Every reconstructed map is saved under
``<out>/maps/`` with its provenance record.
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
from qdmsim.diagnose import net_currents
from qdmsim.provenance import DerivedMap, run
from qdmsim.reconstruct import fourier_xy, layout_constrained, tv_lcurve

CURRENT = 1e-3
LAMS = [3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def plot(rows, lcurves, out):
    # figure
    methods = [m for m in dict.fromkeys(r["method"] for r in rows)]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    for mth in methods:
        rr = [r for r in rows if r["method"] == mth]
        style = ":" if "oracle" in mth else "-"
        axs[0].plot([r["standoff_um"] for r in rr], [r["map_rel_err"] for r in rr], "o" + style, label=mth)
        if "oracle" not in mth:
            axs[1].plot([r["standoff_um"] for r in rr], [100 * r["traceA_current_rel_err"] for r in rr], "o-", label=mth)

    axs[0].set(xscale="log", yscale="log", xlabel="standoff [um]", ylabel="relative L2 error of J map", title="map error vs standoff")
    axs[1].set(xscale="log", yscale="log", xlabel="standoff [um]", ylabel="trace-A current error [%]",
               title="conserved-current error vs standoff")
    axs[0].legend(fontsize=7)
    d_show = 5.0 if 5.0 in lcurves else list(lcurves)[len(lcurves) // 2]
    lcv = lcurves[d_show]
    axs[2].loglog(lcv["residual"], lcv["tv"], "o-")
    for lam, x, y in zip(lcv["lam"], lcv["residual"], lcv["tv"]):
        mark = " <- L-curve" if lam == lcv["picked"] else ""
        mark += " (oracle)" if lam == lcv["oracle"] else ""
        axs[2].annotate(f"{lam:g}{mark}", (x, y), fontsize=7)

    axs[2].set(xlabel="weighted residual", ylabel="TV of J", title=f"TV L-curve at d = {d_show:g} um")
    for a in axs:
        a.grid(alpha=0.3)

    fig.tight_layout(); fig.savefig(out / "8_tv_vs_fourier.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--standoffs", default="1,2,5,10,20", help="in um")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from tv_compare.json")
    ap.add_argument("--lams", default=",".join(f"{x:g}" for x in LAMS), help="TV L-curve grid")
    args = ap.parse_args()
    out = Path(args.out); (out / "maps").mkdir(parents=True, exist_ok=True)
    if args.replot:
        data = json.loads((out / "tv_compare.json").read_text())
        plot(data["rows"], {float(k): v for k, v in data["lcurves"].items()}, out)

        return

    L = q.demo_layout()
    t0 = time.time()
    rows = []
    lcurves = {}
    for d_um in [float(x) for x in args.standoffs.split(",")]:
        d = d_um * 1e-6
        J, B = q.ground_truth(L, CURRENT, d)
        (tiles, _), _ = run(q.measure, B, q.InstrumentConfig(seed=int(d_um * 10)))
        (nv, sig, valid), rec_st = run(q.stitch, tiles, B.shape[1:], gain_error=0.05)
        Bm, sB = q.to_vector(nv, sig)
        s = float(np.median(sB[2][valid]))
        DerivedMap(Bm, rec_st).save(out / "maps" / f"B_d{d_um:g}um.npz")
        bz = q.inpaint(Bm[2], valid)
        bx, by = q.inpaint(Bm[0], valid), q.inpaint(Bm[1], valid)
        prob = q.Problem(np.where(valid, Bm, 0), np.where(valid, sB, np.inf), L.dx, d, pad=L.margin + 48)

        results = {}
        results["Fourier Z"] = run(q.fourier, bz, L.dx, d, s)
        results["Fourier XY"] = run(fourier_xy, bx, by, L.dx, d, s)
        results["Tikhonov (GCV)"] = run(q.tikhonov, bz, L.dx, d, s)
        lam_t = results["Tikhonov (GCV)"][0][1]
        results["Least squares"] = run(q.iterative, prob, lam_t, maxiter=600)
        results["Layout prior"] = run(layout_constrained, prob, lam_t, L.metal, maxiter=600)
        # TV: L-curve choice, plus the best lambda in hindsight (oracle, for reference only)
        (lam_tv, lc), rec_lc = run(tv_lcurve, prob, [float(x) for x in args.lams.split(",")])
        errs = [float(np.linalg.norm(r["J"] - J) / np.linalg.norm(J)) for r in lc]
        best = int(np.argmin(errs))
        pick = [r["lam"] for r in lc].index(lam_tv)
        tv_rec = dict(rec_lc, chosen={"lam": lam_tv})
        tv_rec["output"] = q.provenance.array_digest(lc[pick]["J"])
        results["TV Bz (L-curve)"] = ((lc[pick]["J"], lam_tv), tv_rec)
        lcurves[d_um] = dict(lam=[r["lam"] for r in lc], residual=[r["residual"] for r in lc],
                             tv=[r["tv"] for r in lc], err=errs, picked=lam_tv, oracle=lc[best]["lam"])

        ct = net_currents(J, L)["A"][0]
        for name, (res, rec) in results.items():
            Jr = res[0] if isinstance(res, tuple) else res
            e = float(np.linalg.norm(Jr - J) / np.linalg.norm(J))
            ce = float(abs(net_currents(Jr, L)["A"][0] - ct) / abs(ct))
            slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "")
            DerivedMap(Jr, rec).save(out / "maps" / f"J_{slug}_d{d_um:g}um.npz")
            rows.append(dict(standoff_um=d_um, method=name, map_rel_err=e, traceA_current_rel_err=ce))

        rows.append(dict(standoff_um=d_um, method="TV Bz (oracle lambda)", map_rel_err=errs[best],
                         traceA_current_rel_err=None))
        print(f"d={d_um:g} um done ({time.time() - t0:.0f} s): " +
              ", ".join(f"{r['method']} {r['map_rel_err']:.3f}" for r in rows if r["standoff_um"] == d_um))

    plot(rows, lcurves, out)
    (out / "tv_compare.json").write_text(json.dumps(dict(rows=rows, lcurves=lcurves), indent=2))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
