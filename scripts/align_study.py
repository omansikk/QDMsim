"""Registration of the magnetic map to the layout.

    python scripts/align_study.py --part all --out results [--trials 20]

Parts (independent, each writes results/align/<part>.json; ``figure`` reads them):
  demo     the demo chip, healthy, shorted and cut, at random placements
  random   random chips with random defects
  impact   layout prior and z-map with the misalignment ignored, corrected, and
           as a function of the remaining misalignment

In ``demo`` and ``random`` the simulated chip differs from the design that the
registration uses: the standoff is 5 % off, the gain correction is 20 % off,
and the current outside the image is different (demo: return path 16 um further
away; random: every net's resistance off by up to 10 %).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import qdmsim as q
from qdmsim import align, generate, ir
from qdmsim.diagnose import anomaly_map, flag_regions
from qdmsim.reconstruct import layout_constrained, posterior_samples

CURRENT, D, DX, SHAPE = 1e-3, 5e-6, 1e-6, (160, 160)
CAM = ir.IRCamera(shape=SHAPE, pitch=DX, psf_sigma=D)     # the magnetic image as a "camera"


def random_T(rng, max_shift=10e-6, max_deg=3.0):
    return ir.Similarity(np.deg2rad(rng.uniform(-max_deg, max_deg)), 1.0, *rng.uniform(-max_shift, max_shift, 2))


def measure(B, seed, gain_error=0.05):
    tiles, _ = q.measure(B, q.InstrumentConfig(seed=seed))
    nv, sig, ok = q.stitch(tiles, B.shape[1:], gain_error=gain_error)
    Bm, sB = q.to_vector(nv, sig)

    return np.where(ok, Bm, 0), np.where(ok, sB, np.inf), ok


def as_infrared(Bm, sB, ok, design):
    """The infrared method unchanged, with the current map in place of the picture."""
    J, _ = q.fourier(q.inpaint(Bm[2], ok), DX, D, float(np.median(sB[2][ok])))
    T, _ = ir.register(-np.hypot(*J), design, CAM, thetas=np.deg2rad(np.arange(-3, 3.1, 1)), scales=[1.0])

    return T


def score(Bm, sB, ok, design, Tt, fields=None):
    um = 1e6
    r = align.register(Bm, sB, design, D, fields=fields)
    e = r.T.as_array() - Tt.as_array()

    return dict(true=Tt.as_array().tolist(), est=r.T.as_array().tolist(), std=r.std.as_array().tolist(),
                err_um=um * align.misalignment(r.T, Tt, SHAPE, DX), dtheta_deg=float(np.rad2deg(e[0])),
                dx_um=um * e[2], dy_um=um * e[3], amplitudes=r.amplitudes.tolist(), residual=r.residual,
                infrared_err_um=um * align.misalignment(as_infrared(Bm, sB, ok, design), Tt, SHAPE, DX))


def part_demo(trials):
    design, real = q.demo_layout(), q.demo_layout(margin=64)
    fields = align.net_fields(design, D)
    out = []
    for i, kind in enumerate(["healthy", "short", "open"]):
        rng = np.random.default_rng(100 + i)
        for k in range(trials):
            col, res = rng.uniform(0.3, 0.75), float(np.exp(rng.uniform(0, np.log(30))))
            chip = dict(healthy=lambda: real, short=lambda: q.with_short(real, col_frac=col, resistance=res),
                        open=lambda: q.with_open(real, col_frac=min(col, 0.55)))[kind]()
            Tt = random_T(rng)
            _, B = align.ground_truth(chip, CURRENT, 1.05 * D, Tt)
            out.append(dict(kind=kind, trial=k, **score(*measure(B, k, 0.04), design, Tt, fields)))

    return out


def part_random(trials):
    out = []
    for i, kind in enumerate(["none", "short", "open"]):
        for k in range(trials):
            seed = 1000 * (i + 1) + k
            rng = np.random.default_rng(seed)
            chip = generate.random_chip(rng, defect=kind)
            off = np.r_[rng.uniform(0.9, 1.1, chip.nets.max() + 1), 1.0]     # last: the buses (id -1)
            real = replace(chip.actual, resistance=chip.actual.resistance * off[chip.nets])
            Tt = random_T(rng)
            _, B = align.ground_truth(real, CURRENT, 1.05 * D, Tt)
            out.append(dict(kind={"none": "healthy"}.get(chip.defect["kind"], chip.defect["kind"]), seed=seed,
                            driven=len(chip.driven), **score(*measure(B, seed, 0.04), chip.design, Tt)))

    return out


class Impact:
    """Compares one measurement with the design placed at a given T."""

    def __init__(self, chip, Tt, seed):
        self.design, self.Tt = q.demo_layout(), Tt
        self.J, B = align.ground_truth(chip, CURRENT, D, Tt)
        self.B, self.sB, self.ok = measure(B, seed)
        s = float(np.median(self.sB[2][self.ok]))
        _, self.lam, _ = q.tikhonov(q.inpaint(self.B[2], self.ok), DX, D, s)
        self.pad = self.design.margin + 48

    def problem(self, B):
        return q.Problem(np.where(self.ok, B, 0), self.sB, DX, D, pad=self.pad)

    def noise_std(self):
        return posterior_samples(self.problem(self.B), self.lam, n=6, include_prior=False, maxiter=300)[1]

    def zmap(self, T, std):
        dB = self.B - align.design_field(self.design, CURRENT, D, T)

        return anomaly_map(q.iterative(self.problem(dB), self.lam, maxiter=300)[0], std)

    def prior_error(self, T):
        """Map error of the layout prior with the design's metal placed at T."""
        n = SHAPE[0] + 2 * (self.design.margin + 40)
        support = align.design_metal(self.design, T, (n, n))
        J, _ = layout_constrained(self.problem(self.B), self.lam, support, maxiter=300)

        return float(np.linalg.norm(J - self.J) / np.linalg.norm(self.J))


def part_impact(_):
    Tt = ir.Similarity(np.deg2rad(1.5), 1.0, 4e-6, -3e-6)
    design = q.demo_layout()
    healthy = Impact(design, Tt, seed=3)
    std = healthy.noise_std()
    found = align.register(healthy.B, healthy.sB, design, D).T
    out = dict(true=Tt.as_array().tolist(), ignored_rms_um=1e6 * align.misalignment(align.IDENTITY, Tt, SHAPE, DX))
    maps = {}

    def report(case, name, T, prior=True):
        z = case.zmap(T, std)
        maps[name] = z
        out[name] = dict(misalignment_um=1e6 * align.misalignment(T, Tt, SHAPE, DX), max_z=float(z.max()),
                         regions=len(flag_regions(z)), flagged_px=int((z > 5).sum()),
                         prior_err=case.prior_error(T) if prior else None)
        print(name, out[name], flush=True)

    report(healthy, "healthy_ignored", align.IDENTITY)
    report(healthy, "healthy_true", Tt)
    report(healthy, "healthy_registered", found)
    out["sweep"] = []
    for e in [0.03, 0.1, 0.3, 1.0, 3.0]:
        T = replace(Tt, tx=Tt.tx + e * 1e-6 / np.sqrt(2), ty=Tt.ty + e * 1e-6 / np.sqrt(2))
        report(healthy, "tmp", T)
        out["sweep"].append(out.pop("tmp"))

    maps.pop("tmp")
    short = Impact(q.with_short(design), Tt, seed=4)
    found_s = align.register(short.B, short.sB, design, D).T
    report(short, "short_ignored", align.IDENTITY, prior=False)
    report(short, "short_true", Tt, prior=False)
    report(short, "short_registered", found_s, prior=False)
    np.savez_compressed(OUT / "impact_maps.npz", metal=align.design_metal(design, Tt),
                        Bz=healthy.B[2], valid=healthy.ok, **maps)

    return out


def figure(out):
    demo, rnd, imp = (json.loads((OUT / f"{p}.json").read_text()) for p in ("demo", "random", "impact"))
    M = np.load(OUT / "impact_maps.npz")
    um = 1e6
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.2), constrained_layout=True)
    ax = axs[0, 0]
    lim = np.abs(M["Bz"]).max() * um
    im = ax.imshow(np.where(M["valid"], M["Bz"], np.nan) * um, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
    ax.contour(q.demo_layout().fov_metal, [0.5], colors="0.45", linewidths=0.8, linestyles="--")
    ax.contour(M["metal"], [0.5], colors="k", linewidths=0.8)
    ax.set_title("Measured Bz [µT]\ndashed: design as drawn, solid: true position", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    names = [("healthy_ignored", "healthy chip, misalignment ignored"),
             ("healthy_registered", "healthy chip, after registration"),
             ("short_registered", "shorted chip, after registration")]
    for ax, (k, title) in zip(axs[0, 1:], names):
        im = ax.imshow(M[k], cmap="viridis", vmin=0, vmax=10, origin="lower")
        ax.contour(M["metal"], [0.5], colors="w", linewidths=0.4)
        if (M[k] > 5).any():
            ax.contour(M[k] > 5, [0.5], colors="r", linewidths=0.8)

        ax.set_title(f"|z| against design: {title}\n{imp[k]['regions']} regions with |z| > 5, largest {imp[k]['max_z']:.0f}", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)

    for a in axs[0]:
        a.set_xticks([]); a.set_yticks([])

    colors = dict(healthy="C0", short="C1", open="C2")
    for ax, data, title in ((axs[1, 0], demo, "Demo chip"), (axs[1, 1], rnd, "Random chips")):
        for i, (kind, c) in enumerate(colors.items()):
            for j, (key, mk) in enumerate((("err_um", "o"), ("infrared_err_um", "x"))):
                y = np.array([r[key] for r in data if r["kind"] == kind])
                ax.plot(i + 0.3 * j - 0.15 + np.linspace(-0.09, 0.09, len(y)), y, mk, color=c, ms=4,
                        label=("field fit" if j == 0 else "infrared method unchanged") if i == 0 else None)

        ax.set(yscale="log", ylabel="registration error, rms [µm]", title=title)
        ax.set_xticks(range(3), list(colors)); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right", framealpha=1)
        ax.set_ylim(3e-4, 300)

    ax = axs[1, 2]
    for kind, c in colors.items():
        rows = [r for r in demo if r["kind"] == kind]
        ax.plot([r["dx_um"] for r in rows], [r["dy_um"] for r in rows], "o", color=c, ms=4, label=kind)

    ax.set(xlabel="error along x [µm]", ylabel="error along y [µm]",
           title="Demo chip: a cut net B leaves only a\nstraight trace, so x is poorly fixed")

    ax.title.set_fontsize(9); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax = axs[1, 3]
    x = [r["misalignment_um"] for r in imp["sweep"]]
    ax.loglog(x, [r["max_z"] for r in imp["sweep"]], "o-", color="C3", label="largest |z|, healthy chip")
    ax.axhline(imp["healthy_true"]["max_z"], color="C3", ls=":", label="largest |z|, perfectly aligned")
    ax.axhline(5, color="0.5", lw=0.8)
    ax.set(xlabel="remaining misalignment [µm]", ylabel="largest |z|", title="How well must it be aligned?")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.savefig(out / "17_align.png", dpi=130)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--part", default="all", choices=["demo", "random", "impact", "figure", "all"])
    ap.add_argument("--trials", type=int, default=20, help="placements per kind of chip")
    args = ap.parse_args()
    out = Path(args.out)
    OUT = out / "align"
    OUT.mkdir(parents=True, exist_ok=True)
    parts = dict(demo=part_demo, random=part_random, impact=part_impact)
    for name, fn in parts.items():
        if args.part in (name, "all"):
            (OUT / f"{name}.json").write_text(json.dumps(fn(args.trials), indent=1))
            print(name, "done", flush=True)

    if args.part in ("figure", "all"):
        figure(out)


if __name__ == "__main__":
    main()
