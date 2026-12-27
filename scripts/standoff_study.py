"""Lifting the known-standoff assumption: sensitivity, estimation, layer, tilt, UQ.

    python scripts/standoff_study.py --part all [--out results]       # ~4 h on 1 core
    python scripts/standoff_study.py --part sens                      # one part (see PARTS)
    python scripts/standoff_study.py --plot                           # figures from the JSONs

Parts write ``<out>/standoff/<part>.json`` so they can run in parallel.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi

import qdmsim as q
from qdmsim import standoff as so
from qdmsim.diagnose import anomaly_map, net_currents
from qdmsim.generate import random_chip
from qdmsim.reconstruct import layout_constrained, posterior_samples

warnings.filterwarnings("ignore", category=RuntimeWarning)

CURRENT = 1e-3
EXTRA_PAD = 48
MAXITER = 400       # reconstructions (benchmark uses 300-600)
PROFILE_ITER = 2000  # chi^2 profiles need converged solves
CAL_Z = 2.58          # calibrated 5 % false-alarm threshold (calibrate.py)
PARTS = ["sens", "ident", "accuracy", "chips", "layer", "tilt", "uq", "design", "design_acc"]


def measure(L, d, seed=0, noise_seed=None, thickness=0.0):
    J, B = q.ground_truth(L, CURRENT, d, thickness=thickness)
    cfg = q.InstrumentConfig(seed=seed, noise_seed=noise_seed)
    tiles, _ = q.measure(B, cfg)
    nv, sig, valid = q.stitch(tiles, B.shape[1:], gain_error=cfg.gain_error)
    Bm, sB = q.to_vector(nv, sig)
    prob = q.Problem(np.where(valid, Bm, 0), np.where(valid, sB, np.inf), L.dx, d,
                     pad=L.margin + EXTRA_PAD, thickness=thickness)
    s = float(np.median(sB[2][valid]))

    return J, B, prob, valid, s


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def estimate(L, prob, valid, s, thickness=0.0):
    """The full estimation chain used everywhere: spectral start, GCV lambda at
    that start (/10: the d fit wants a weak prior), and the layout profile."""
    bz = q.inpaint(prob.B[2], valid)
    sp = so.spectral(bz, L.dx, s)
    _, lam, _ = q.tikhonov(bz, L.dx, sp["d"], s)
    pr = so.profile(replace(prob, thickness=thickness), lam / 10, L.metal, d0=sp["d"], maxiter=PROFILE_ITER)

    return sp, pr, lam



def part_sens(out):
    """Reconstruct with a wrong standoff (truth 5 um)."""
    L = q.demo_layout()
    d_true = 5e-6
    J, B, prob, valid, s = measure(L, d_true)
    bz = q.inpaint(prob.B[2], valid)
    cur_true = net_currents(J, L)
    # nominal chip measured on its own instrument state, design field computed at the assumed d
    Jn, Bn, pn, valid_n, _ = measure(L, d_true, seed=10)
    rows = []
    for da in [3.0, 4.0, 4.5, 4.75, 5.0, 5.25, 5.5, 6.0, 7.0]:
        d = da * 1e-6
        p = replace(prob, standoff=d)
        res = {}
        res["Fourier"], _ = q.fourier(bz, L.dx, d, s)
        res["Tikhonov"], lam, _ = q.tikhonov(bz, L.dx, d, s)
        res["Least squares"], _ = q.iterative(p, lam, maxiter=MAXITER)
        res["Layout prior"], _ = layout_constrained(p, lam, L.metal, maxiter=MAXITER)
        for m, Jr in res.items():
            cur = net_currents(Jr, L)
            rows.append(dict(method=m, d_assumed_um=da, map_err=rel(Jr, J),
                             **{f"I{n}_err_pct": 100 * (cur[n][0] - cur_true[n][0]) / cur_true["A"][0] for n in "ABC"}))

        # false alarms on a healthy chip: z-map of (measured - design field at assumed d)
        _, B_design = q.ground_truth(L, CURRENT, d)
        dp = replace(pn, B=np.where(valid_n, pn.B - B_design, 0), standoff=d)
        dJ, _ = q.iterative(dp, lam, maxiter=MAXITER)
        _, dJ_std, _ = posterior_samples(dp, lam, n=4, seed=1, include_prior=False, maxiter=MAXITER)
        z = anomaly_map(dJ, dJ_std)
        rows.append(dict(method="z-map (healthy chip)", d_assumed_um=da, max_z=float(z.max()),
                         frac_flagged=float((z > CAL_Z).mean())))
        print(f"sens d={da} done", flush=True)

    return dict(d_true_um=5.0, rows=rows)


def part_ident(out):
    """chi^2 vs trial d for a free solver and the layout prior, plus spectra."""
    L = q.demo_layout()
    J, B, prob, valid, s = measure(L, 5e-6)
    bz = q.inpaint(prob.B[2], valid)
    _, lam, _ = q.tikhonov(bz, L.dx, 5e-6, s)
    ds = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]) * 1e-6
    free = so.chi2_curve(prob, lam / 10, ds, solver="free", maxiter=PROFILE_ITER)
    lay = so.chi2_curve(prob, lam / 10, ds, support=L.metal, solver="layout", maxiter=PROFILE_ITER)
    k, P, n = so.radial_power(bz, L.dx)
    sp = so.spectral(bz, L.dx, s)
    spb = so.spectral(bz, L.dx, s, betas=tuple(np.arange(-1, 3.01, 0.25)))
    return dict(d_um=(ds * 1e6).tolist(), chi2_free=free.tolist(), chi2_layout=lay.tolist(),
                n_data=int(3 * valid.sum()), spectrum=dict(k=k.tolist(), P=P.tolist(), sigma2=s ** 2),
                spectral_white=dict(d_um=sp["d"] * 1e6, std_um=sp["std"] * 1e6),
                spectral_free_beta=dict(d_um=spb["d"] * 1e6, beta=spb["beta"]))


def part_accuracy(out, draws=2):
    """Bias and spread over noise and instrument draws vs the Cramer-Rao bound."""
    L = q.demo_layout()
    rows = []
    for d_um in [2.0, 5.0, 10.0]:
        d = d_um * 1e-6
        J, B, prob, valid, s = measure(L, d)
        full = q.solve_current(L, CURRENT)

        def B_of(dd):
            return q.forward(full, L.dx, dd)[:, L.margin:-L.margin, L.margin:-L.margin]
        bound = so.crlb(B_of, d, prob.sigma)
        for i in range(draws):
            _, _, prob, valid, s = measure(L, d, seed=20 + i, noise_seed=100 + i)
            t0 = time.time()
            sp, pr, lam = estimate(L, prob, valid, s)
            rows.append(dict(d_true_um=d_um, draw=i, spectral_um=sp["d"] * 1e6, profile_um=pr["d"] * 1e6,
                             profile_std_um=pr["std"] * 1e6, crlb_um=bound * 1e6, evals=pr["evaluations"],
                             seconds=time.time() - t0))
            print(f"accuracy d={d_um} draw {i}: spectral {sp['d'] * 1e6:.2f}, profile {pr['d'] * 1e6:.3f} "
                  f"+- {pr['std'] * 1e6:.3f}, crlb {bound * 1e6:.4f}", flush=True)

    return dict(rows=rows)


def _width_px(metal):
    """Typical trace width: 2 x area / perimeter (px)."""
    per = (metal & ~ndi.binary_erosion(metal)).sum()

    return float(2 * metal.sum() / max(per, 1))


def part_chips(out, n=8):
    """Random layouts at 5 um, including two with a short (not in the design)."""
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        chip = random_chip(rng, defect="short" if i >= n - 2 else "none")
        L = chip.actual
        J, B, prob, valid, s = measure(L, 5e-6, seed=30 + i)
        # the estimator gets the design, not the fabricated chip
        bz = q.inpaint(prob.B[2], valid)
        sp = so.spectral(bz, L.dx, s)
        _, lam, _ = q.tikhonov(bz, L.dx, sp["d"], s)
        pr = so.profile(prob, lam / 10, chip.design.metal, d0=sp["d"], maxiter=PROFILE_ITER)
        m = L.margin
        rows.append(dict(chip=i, defect=chip.defect["kind"], width_px=_width_px(chip.design.metal[m:-m, m:-m]),
                         spectral_um=sp["d"] * 1e6, profile_um=pr["d"] * 1e6, profile_std_um=pr["std"] * 1e6))
        print(f"chip {i} ({chip.defect['kind']}): width {rows[-1]['width_px']:.1f} px, spectral "
              f"{sp['d'] * 1e6:.2f}, profile {pr['d'] * 1e6:.3f}", flush=True)

    return dict(d_true_um=5.0, rows=rows)


def part_layer(out):
    """A thick NV layer from 3 um down. A thin-sheet fit reads the layer centre."""
    L = q.demo_layout()
    rows = []
    for t_um in [0.0, 2.0, 5.0, 10.0]:
        J, B, prob, valid, s = measure(L, 3e-6, thickness=t_um * 1e-6)
        sp, thin, lam = estimate(L, prob, valid, s, thickness=0.0)
        aware = so.profile(replace(prob, thickness=t_um * 1e-6), lam / 10, L.metal, d0=3e-6, maxiter=PROFILE_ITER)
        # J error when the thin sheet is placed at the fitted depth vs the right model
        J_thin = thin["J"]
        J_aware = aware["J"]
        rows.append(dict(thickness_um=t_um, top_um=3.0, centre_um=3.0 + t_um / 2,
                         thin_fit_um=thin["d"] * 1e6, aware_fit_um=aware["d"] * 1e6,
                         map_err_thin=rel(J_thin, J), map_err_aware=rel(J_aware, J)))
        print(f"layer t={t_um}: thin-sheet fit {thin['d'] * 1e6:.2f} (centre {3 + t_um / 2}), "
              f"layer-aware {aware['d'] * 1e6:.2f}", flush=True)

    return dict(rows=rows)


def part_tilt(out):
    """Standoff varying from ~2.4 to ~7.6 um across the field (a tilted diamond)."""
    L = q.demo_layout()
    m = L.margin
    shape = (L.shape[0] - 2 * m, L.shape[1] - 2 * m)
    true = np.array([5e-6, 25e-3, -8e-3])            # d0, ax, ay (dimensionless slopes)
    dmap = so.plane(true, shape, L.dx)
    J, B, prob, valid, s = measure(L, dmap)
    prob = replace(prob, standoff=5e-6)
    full = q.solve_current(L, CURRENT)

    def B_design(d):
        dd = np.pad(np.asarray(d, float), m, mode="edge") if np.ndim(d) else d

        return q.forward(full, L.dx, dd, z_step=0.25e-6)[:, m:-m, m:-m]

    uni = so.fit_to_design(prob, B_design, d0=5e-6)
    pl = so.fit_plane_to_design(prob, B_design, [uni["d"], 0.0, 0.0])
    print(f"tilt: uniform design fit {uni['d'] * 1e6:.3f} um; plane {pl['params'] * [1e6, 1e3, 1e3]}", flush=True)
    bz = q.inpaint(prob.B[2], valid)
    _, lam, _ = q.tikhonov(bz, L.dx, uni["d"], s)
    lay = so.fit_plane(prob, lam / 10, L.metal, d0=uni["d"], maxiter=PROFILE_ITER, verbose=True)
    cur_true = net_currents(J, L)
    res = {}
    for name, dm in [("uniform (design fit)", uni["d"]), ("plane, design fit", pl["dmap"]),
                     ("plane, layout-prior fit", lay["dmap"]), ("true plane", dmap)]:
        Jr, _ = layout_constrained(replace(prob, standoff=dm), lam, L.metal, maxiter=MAXITER)
        cur = net_currents(Jr, L)
        res[name] = dict(map_err=rel(Jr, J), IA_err_pct=100 * (cur["A"][0] - cur_true["A"][0]) / cur_true["A"][0],
                         IB_err_pct=100 * (cur["B"][0] - cur_true["B"][0]) / cur_true["A"][0],
                         dmap_rms_err_um=float(np.sqrt(np.mean((dm - dmap) ** 2)) * 1e6))
        print("tilt recon", name, res[name], flush=True)

    def pr(p_):
        return dict(d0_um=p_[0] * 1e6, ax_mrad=p_[1] * 1e3, ay_mrad=p_[2] * 1e3)

    return dict(true=dict(**pr(true), range_um=[float(dmap.min() * 1e6), float(dmap.max() * 1e6)]),
                uniform_um=uni["d"] * 1e6, design_plane=pr(pl["params"]), layout_plane=pr(lay["params"]),
                layout_plane_sd=pr(np.sqrt(np.diag(lay["cov"]))), history=lay["history"], recon=res)


def part_uq(out, n=12):
    """How much of the net-current error bar comes from not knowing d."""
    L = q.demo_layout()
    J, B, prob, valid, s = measure(L, 5e-6)
    sp, pr, lam = estimate(L, prob, valid, s)
    acc = out / "standoff" / "accuracy.json"
    d_sys = None
    if acc.exists():
        rr = [r for r in json.loads(acc.read_text())["rows"] if r["d_true_um"] == 5.0]
        err = np.array([r["profile_um"] - 5.0 for r in rr])
        d_sys = float(np.sqrt((err ** 2).mean())) * 1e-6  # RMS error over draws incl. bias

    d_std = max(d_sys or 0.0, pr["std"])
    p = replace(prob, standoff=pr["d"])
    cur_true = net_currents(J, L)
    res = {}
    for name, d_sd in [("noise only (d fixed at estimate)", 0.0), ("d marginalised", d_std),
                       ("d marginalised, 0.5 um", 0.5e-6)]:
        if d_sd == 0.0:
            _, _, S = posterior_samples(p, lam, n=n, seed=3, solver=layout_constrained, support=L.metal, maxiter=MAXITER)

        else:
            _, _, S, _ = so.sample_marginal(p, lam, pr["d"], d_sd, n=n, seed=3, solver=layout_constrained,
                                            support=L.metal, maxiter=MAXITER)

        cur = {k: [net_currents(Si, L)[k][0] for Si in S] for k in "ABC"}
        res[name] = dict(d_sd_um=d_sd * 1e6,
                         **{f"I{k}_mean_mA": float(np.mean(v) * 1e3) for k, v in cur.items()},
                         **{f"I{k}_sd_mA": float(np.std(v, ddof=1) * 1e3) for k, v in cur.items()},
                         map_err_of_mean=rel(S.mean(axis=0), J))
        print(f"uq {name}: IA {np.mean(cur['A']) * 1e3:.4f} +- {np.std(cur['A'], ddof=1) * 1e3:.4f} mA", flush=True)

    return dict(d_hat_um=pr["d"] * 1e6, d_std_profile_um=pr["std"] * 1e6, d_std_used_um=d_std * 1e6,
                I_true_mA={k: float(v[0] * 1e3) for k, v in cur_true.items()}, rows=res)


def _zmap(prob, valid, B_null, d, lam):
    dp = replace(prob, B=np.where(valid, prob.B - B_null, 0), standoff=d)
    dJ, _ = q.iterative(dp, lam, maxiter=MAXITER)
    _, dJ_std, _ = posterior_samples(dp, lam, n=4, seed=1, include_prior=False, maxiter=MAXITER)

    return anomaly_map(dJ, dJ_std)


def part_design(out):
    """Fit d against the design's predicted field and run the anomaly map with it."""
    nom = q.demo_layout()
    m = nom.margin
    full = q.solve_current(nom, CURRENT)

    def B_design(dd):
        return q.forward(full, nom.dx, dd)[:, m:-m, m:-m]

    J_nom, _ = q.ground_truth(nom, CURRENT, 5e-6)
    rows = []
    cases = [("nominal", nom, 10), ("nominal", nom, 11), ("nominal", nom, 12),
             ("short", q.with_short(nom), 13), ("open", q.with_open(nom), 14)]
    for kind, L, seed in cases:
        J, B, prob, valid, s = measure(L, 5e-6, seed=seed)
        fit = so.fit_to_design(prob, B_design, d0=5e-6)
        bz = q.inpaint(prob.B[2], valid)
        _, lam, _ = q.tikhonov(bz, L.dx, fit["d"], s)
        z = _zmap(prob, valid, fit["a"] * B_design(fit["d"]), fit["d"], lam)
        z_true_d = _zmap(prob, valid, B_design(5e-6), 5e-6, lam)
        defect = np.hypot(*(J - J_nom)) > 0.1 * np.hypot(*J_nom).max()
        row = dict(kind=kind, seed=seed, d_fit_um=fit["d"] * 1e6, d_std_um=fit["std"] * 1e6, scale=fit["a"],
                   max_z_fitted_d=float(z.max()), frac_flagged=float((z > CAL_Z).mean()),
                   max_z_true_d=float(z_true_d.max()))
        if defect.any():
            row["z_at_defect"] = float(z[ndi.binary_dilation(defect, iterations=3)].max())
            row["max_z_away_from_defect"] = float(z[~ndi.binary_dilation(defect, iterations=8)].max())

        rows.append(row)
        print("design", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    # random chips (same draws as part_chips) and design fit only
    rng = np.random.default_rng(7)
    chips = []
    for i in range(8):
        chip = random_chip(rng, defect="short" if i >= 6 else "none")
        J, B, prob, valid, s = measure(chip.actual, 5e-6, seed=30 + i)
        fd = q.solve_current(chip.design, CURRENT)
        mm = chip.design.margin
        fit = so.fit_to_design(prob, lambda dd: q.forward(fd, chip.design.dx, dd)[:, mm:-mm, mm:-mm], d0=5e-6)
        chips.append(dict(chip=i, defect=chip.defect["kind"], d_fit_um=fit["d"] * 1e6, d_std_um=fit["std"] * 1e6,
                          scale=fit["a"]))
        print("design chip", chips[-1], flush=True)

    return dict(d_true_um=5.0, rows=rows, chips=chips)


def part_design_acc(out, draws=2):
    """Design-fit accuracy at the same standoffs and draws as part_accuracy."""
    L = q.demo_layout()
    m = L.margin
    full = q.solve_current(L, CURRENT)

    def B_design(dd):
        return q.forward(full, L.dx, dd)[:, m:-m, m:-m]

    rows = []
    for d_um in [2.0, 5.0, 10.0]:
        for i in range(draws):
            _, _, prob, valid, s = measure(L, d_um * 1e-6, seed=20 + i, noise_seed=100 + i)
            r = so.fit_to_design(prob, B_design, d0=d_um * 1e-6 * 1.3)   # start off-truth on purpose
            rows.append(dict(d_true_um=d_um, draw=i, design_fit_um=r["d"] * 1e6, std_um=r["std"] * 1e6,
                             crlb_um=so.crlb(B_design, d_um * 1e-6, prob.sigma) * 1e6))
            print("design_acc", rows[-1], flush=True)

    return dict(rows=rows)



def plot(out):
    D = {p: json.loads((out / "standoff" / f"{p}.json").read_text())
         for p in PARTS if (out / "standoff" / f"{p}.json").exists()}
    fig, axs = plt.subplots(2, 4, figsize=(22, 9.5))
    axs = axs.ravel()
    if "sens" in D:
        rows = D["sens"]["rows"]
        ax = axs[0]
        for mth in ["Fourier", "Tikhonov", "Least squares", "Layout prior"]:
            rr = [r for r in rows if r["method"] == mth]
            ax.plot([r["d_assumed_um"] for r in rr], [r["map_err"] for r in rr], "o-", label=mth)

        ax.axvline(5, color="k", lw=0.6, ls=":")
        ax.set(xlabel="assumed standoff [um] (true 5)", ylabel="relative L2 error of J map",
               title="A. Reconstructing with the wrong standoff")
        ax.legend(fontsize=8)
        ax = axs[1]
        for mth in ["Tikhonov", "Least squares", "Layout prior"]:
            rr = [r for r in rows if r["method"] == mth]
            ax.plot([r["d_assumed_um"] for r in rr], [r["IA_err_pct"] for r in rr], "o-", label=f"{mth}")

        ax.axvline(5, color="k", lw=0.6, ls=":"); ax.axhline(0, color="k", lw=0.6)
        ax.set(xlabel="assumed standoff [um] (true 5)", ylabel="net-A current error [%]",
               title="B. Net current with the wrong standoff")
        ax.legend(fontsize=8)
        ax = axs[2]
        zz = [r for r in rows if r["method"].startswith("z-map")]
        ax.plot([r["d_assumed_um"] for r in zz], [r["max_z"] for r in zz], "k^-", label="max |z|")
        ax.plot([r["d_assumed_um"] for r in zz], [100 * r["frac_flagged"] for r in zz], "rs--", label="% pixels flagged")
        ax.axhline(CAL_Z, color="r", lw=0.8, ls=":")
        ax.axvline(5, color="k", lw=0.6, ls=":")
        ax.set(yscale="log", xlabel="assumed standoff [um] (true 5)",
               title="C. Healthy chip: false alarms (red dotted: |z| = 2.58)")
        ax.legend(fontsize=8)

    if "ident" in D:
        r = D["ident"]
        ax = axs[3]
        for key, lab in [("chi2_free", "free current (least squares)"), ("chi2_layout", "layout prior")]:
            y = np.array(r[key]); ax.plot(r["d_um"], (y - y.min()) / r["n_data"], "o-", label=lab)
        ax.axvline(5, color="k", lw=0.6, ls=":")
        ax.set(yscale="symlog", xlabel="trial standoff [um] (true 5)", ylabel="(chi2 - min) / N",
               title="D. Is d identifiable? chi2 profile")
        ax.legend(fontsize=8)

    ax = axs[4]
    if "accuracy" in D:
        rows = D["accuracy"]["rows"]
        ax.plot([r["d_true_um"] for r in rows], [100 * (r["spectral_um"] / r["d_true_um"] - 1) for r in rows], "s",
                label="spectral fit (white J)")
        ax.plot([r["d_true_um"] for r in rows], [100 * (r["profile_um"] / r["d_true_um"] - 1) for r in rows], "o",
                label="layout-prior profile")

    if "design_acc" in D:
        rows = D["design_acc"]["rows"]
        ax.plot([r["d_true_um"] * 1.04 for r in rows], [100 * (r["design_fit_um"] / r["d_true_um"] - 1) for r in rows],
                "D", label="fit to design field")
        ax.plot([r["d_true_um"] for r in rows], [100 * r["crlb_um"] / r["d_true_um"] for r in rows], "k_", ms=14,
                label="Cramer-Rao bound (1 sd)")

    ax.axhline(0, color="k", lw=0.6)
    ax.set(xscale="log", yscale="symlog", xlabel="true standoff [um]", ylabel="estimate error [%]",
           title="E. Estimator error, demo chip (2 draws each)")
    ax.legend(fontsize=8)
    if "chips" in D:
        cr = D["chips"]["rows"]
        ax = axs[5]
        for dfk, mk in [("none", "o"), ("short", "x")]:
            rr = [r for r in cr if r["defect"] == dfk]
            ax.plot([r["width_px"] for r in rr], [r["spectral_um"] for r in rr], mk, color="C0", label=f"spectral ({dfk})")
            ax.plot([r["width_px"] for r in rr], [r["profile_um"] for r in rr], mk, color="C1", label=f"layout profile ({dfk})")

        if "design" in D:
            dc = {r["chip"]: r for r in D["design"]["chips"]}
            ax.plot([r["width_px"] for r in cr if r["chip"] in dc], [dc[r["chip"]]["d_fit_um"] for r in cr if r["chip"] in dc],
                    "D", color="C2", label="design fit")

        ax.axhline(5, color="k", lw=0.6, ls=":")
        ax.set(xlabel="typical trace width [um]", ylabel="estimated standoff [um] (true 5)",
               title="F. Random chips")
        ax.legend(fontsize=7)

    if "layer" in D:
        rr = D["layer"]["rows"]
        ax = axs[6]
        t = [r["thickness_um"] for r in rr]
        ax.plot(t, [r["thin_fit_um"] for r in rr], "o-", label="thin-sheet fit")
        ax.plot(t, [r["centre_um"] for r in rr], "k:", label="layer centre (d + t/2)")
        ax.plot(t, [r["aware_fit_um"] for r in rr], "s-", label="layer-aware fit (t known)")
        ax.plot(t, [r["top_um"] for r in rr], "k--", lw=0.6, label="layer top (true d)")
        ax.set(xlabel="NV layer thickness [um]", ylabel="fitted standoff [um]", title="G. Thick NV layer")
        ax.legend(fontsize=8)

    if "tilt" in D:
        rc = D["tilt"]["recon"]
        ax = axs[7]
        names = list(rc)
        x = np.arange(len(names))
        ax.bar(x - 0.2, [rc[n]["map_err"] for n in names], 0.4, label="map error")
        ax.bar(x + 0.2, [abs(rc[n]["IA_err_pct"]) / 10 for n in names], 0.4, label="|net-A error| / 10 [%]")
        ax.set_xticks(x); ax.set_xticklabels([n.replace(", ", "\n").replace(" (", "\n(") for n in names], fontsize=7)
        tr = D["tilt"]["true"]
        ax.set(title=f"H. Tilted sensor ({tr['range_um'][0]:.1f}-{tr['range_um'][1]:.1f} um across the field)")
        ax.legend(fontsize=8)

    for a in axs:
        a.grid(alpha=0.3)

    fig.tight_layout(); fig.savefig(out / "15_standoff.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--part", default=None, help="one of " + ", ".join(PARTS) + ", or all")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "standoff").mkdir(parents=True, exist_ok=True)
    parts = PARTS if args.part == "all" else ([args.part] if args.part else [])
    for p in parts:
        t0 = time.time()
        res = globals()[f"part_{p}"](out)
        res["seconds"] = time.time() - t0
        res["version"] = q.__version__
        (out / "standoff" / f"{p}.json").write_text(json.dumps(res, indent=2))
        print(f"== {p} done in {res['seconds']:.0f} s", flush=True)

    if args.plot or args.part == "all":
        plot(out)


if __name__ == "__main__":
    main()
