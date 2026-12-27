"""Gallery of random chips, and reconstruction methods evaluated across many of them.

    python scripts/random_eval.py [--out results] [--n 30]

Writes 9_random_gallery.png, 10_random_eval.png and random_eval.json.
Checks how the ranking holds up across random layouts, standoffs and defects.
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
from qdmsim.generate import random_chip, sample
from qdmsim.reconstruct import layout_constrained


def gallery(out, seed=1):
    rng = np.random.default_rng(seed)
    fig, axs = plt.subplots(3, 4, figsize=(13, 10))
    for i, ax in enumerate(axs.ravel()):
        c = random_chip(rng, defect=["none", "short", "open"][i % 3])
        m = c.design.margin
        J = q.solve_current(c.actual, 1e-3)[:, m:-m, m:-m]
        mag = np.hypot(*J)
        ax.imshow(np.sqrt(mag), cmap="magma", origin="lower")   # sqrt: weak flows stay visible
        ax.contour(c.design.metal[m:-m, m:-m], [0.5], colors="w", linewidths=0.4)
        if c.defect["kind"] != "none":
            r0, r1, c0, c1 = c.defect["bbox_fov"]
            ax.add_patch(plt.Rectangle((c0 - 4, r0 - 4), c1 - c0 + 8, r1 - r0 + 8, fill=False, ec="lime", lw=1.2))

        title = c.defect["kind"]
        if c.defect["kind"] == "short":
            title += f" (R = {c.defect['resistance']:.1f}x)"

        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("random chips. sqrt|J| of the fabricated chip, design outline in white, defect in green", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "9_random_gallery.png", dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    gallery(out)
    rng = np.random.default_rng(42)
    rows = []
    t0 = time.time()
    for i in range(args.n):
        chip = random_chip(rng)
        d_um = float(rng.choice([2.0, 5.0, 10.0]))
        s = sample(chip, standoff=d_um * 1e-6, seed=int(rng.integers(1 << 30)))
        J, valid = s["J"], s["valid"]
        sig = float(np.median(s["sigma"][2][valid]))
        bz = q.inpaint(s["B"][2], valid)
        res = {}
        res["Fourier"], _ = q.fourier(bz, s["dx"], s["standoff"], sig)
        res["Tikhonov"], lam, _ = q.tikhonov(bz, s["dx"], s["standoff"], sig)
        prob = q.Problem(s["B"], s["sigma"], s["dx"], s["standoff"], pad=chip.design.margin + 48)
        res["Layout prior"], _ = layout_constrained(prob, lam, chip.design.metal, maxiter=600)
        nrm = np.linalg.norm(J)
        for k, Jr in res.items():
            rows.append(dict(i=i, standoff_um=d_um, defect=s["defect_kind"], method=k,
                             map_rel_err=float(np.linalg.norm(Jr - J) / nrm)))

        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{args.n} chips ({time.time() - t0:.0f} s)")

    methods = ["Fourier", "Tikhonov", "Layout prior"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    data = [[r["map_rel_err"] for r in rows if r["method"] == m] for m in methods]
    axs[0].boxplot(data, tick_labels=methods)
    axs[0].set(ylabel="relative L2 error of J map", title=f"{args.n} random chips, standoff 2/5/10 um")
    for j, d in enumerate([2.0, 5.0, 10.0]):
        med = [np.median([r["map_rel_err"] for r in rows if r["method"] == m and r["standoff_um"] == d]) for m in methods]
        axs[1].plot(methods, med, "o-", label=f"{d:g} um")

    axs[1].set(ylabel="median error", title="by standoff"); axs[1].legend()
    for a in axs:
        a.grid(alpha=0.3)

    fig.tight_layout(); fig.savefig(out / "10_random_eval.png", dpi=130); plt.close(fig)

    # how often each method wins, and the layout prior's worst cases by defect kind
    wins = {m: 0 for m in methods}
    for i in range(args.n):
        rr = [r for r in rows if r["i"] == i]
        wins[min(rr, key=lambda r: r["map_rel_err"])["method"]] += 1

    summary = dict(
        n=args.n, wins=wins,
        median={m: float(np.median([r["map_rel_err"] for r in rows if r["method"] == m])) for m in methods},
        by_defect={k: {m: float(np.median([r["map_rel_err"] for r in rows if r["method"] == m and r["defect"] == k]))
                       for m in methods} for k in ("none", "short", "open") if any(r["defect"] == k for r in rows)},
        rows=rows,
    )

    (out / "random_eval.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
