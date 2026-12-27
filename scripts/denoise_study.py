"""Stand-alone denoisers: how much noise they remove, and whether they invent structure.

    python scripts/denoise_study.py [--out results] [--draws 6] [--n2n runs/n2n/best.pt]

Demo chip at d = 5 um, one instrument state (tiles, offsets, scratch), and
``--draws`` independent noise draws. Writes 16_denoise.png and denoise.json.
About 15 minutes on one core (the harmonic projection dominates).

What is measured, per method
* error: rms of (denoised - truth) / sigma on valid pixels and on masked ones
  (the scratch), after removing the per-component offset.

* bias: the mean over noise draws of (denoised - truth). Noise averages out.
  What is left is structure the method adds or removes systematically.
  Corrected for the leftover noise of a finite number of draws.

* residual: (measured - denoised) / sigma. Its low-k / high-k power ratio is
  ~1 if only white noise was removed and > 1 if signal was removed too.

* null: a chip with no current (pure noise, offsets, scratch). Anything left
  after denoising is structure made from noise. Reported as rms and peak in
  units of sigma and as correlation length (white noise: < 1 px).

* weak short: a resistive short whose field is about 3 sigma at its peak.
  Fraction of its field kept (1 = all, 0 = erased) and whether a denoised
  healthy chip shows a short-like pattern (should be 0).

* B -> J: Tikhonov and layout-prior reconstructions from the denoised map.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import qdmsim as q
from qdmsim import denoise as dn
from qdmsim.diagnose import net_currents
from qdmsim.reconstruct import layout_constrained

warnings.filterwarnings("ignore", category=RuntimeWarning)
CURRENT, D = 1e-3, 5e-6


def measure(L, noise_seed, current=CURRENT, seed=0):
    J, B = q.ground_truth(L, current, D)
    cfg = q.InstrumentConfig(seed=seed, noise_seed=noise_seed)
    tiles, _ = q.measure(B, cfg)
    nv, sig, valid = q.stitch(tiles, B.shape[1:], gain_error=cfg.gain_error)
    Bm, sB = q.to_vector(nv, sig)
    return J, B, np.where(valid, Bm, 0.0), np.where(valid, sB, np.inf), valid


def methods(n2n_path=None):
    def raw(Bm, sg, valid, dx):
        return Bm

    cache = {}

    def harm(Bm, sg, valid, dx):
        key = hashlib.sha1(Bm.tobytes()).hexdigest()
        if key not in cache:
            cache.clear()
            cache[key] = dn.harmonic(Bm, sg, dx)[0]

        return cache[key]

    def wien(Bm, sg, valid, dx):
        return dn.wiener(Bm, sg, dx, Bh=harm(Bm, sg, valid, dx))[0]

    out = {"raw": raw, "harmonic": harm, "harmonic + Wiener": wien,
           "TV": lambda Bm, sg, valid, dx: dn.tv(Bm, sg)[0],
           "BM3D": lambda Bm, sg, valid, dx: dn.bm3d_denoise(Bm, sg, valid)[0]}
    if n2n_path:
        from qdmsim.learn.n2n import denoise as n2n_denoise, load_model
        model, _ = load_model(n2n_path)
        out["Noise2Noise"] = lambda Bm, sg, valid, dx: n2n_denoise(model, Bm, sg, valid)

    return out


def demean(X, valid):
    return X - np.array([X[c][valid].mean() for c in range(3)])[:, None, None]


def weak_short(L, sigma0, target=3.0):
    """Resistance for which the short's peak |dBz| is ~ target x sigma0."""
    _, B0 = q.ground_truth(L, CURRENT, D)
    best = None
    for R in np.geomspace(1, 3000, 25):
        _, Bs = q.ground_truth(q.with_short(L, resistance=R), CURRENT, D)
        peak = np.abs(Bs[2] - B0[2]).max() / sigma0
        if best is None or abs(np.log(peak / target)) < abs(np.log(best[1] / target)):
            best = (R, peak)

    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument("--n2n", default=None, help="Noise2Noise checkpoint (best.pt) to include")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    L = q.demo_layout()
    M = methods(args.n2n)
    names = list(M)
    rep = {n: {} for n in names}

    # 1-3. error, bias, residual on the healthy chip
    errs = {n: [] for n in names}
    for i in range(args.draws):
        J, B, Bm, sg, valid = measure(L, 100 + i)
        s0 = float(np.median(sg[2][valid]))
        for n in names:
            X = demean(M[n](Bm, sg, valid, L.dx), valid) + np.array([B[c][valid].mean() for c in range(3)])[:, None, None]
            errs[n].append(X - B)
            if i == 0:
                rep[n]["example"] = X
                r = np.where(valid, (Bm - X) / np.where(valid, sg, 1), 0.0)
                rep[n]["residual_lowk_highk"] = [dn.whiteness(r[c], valid, L.dx)[1] for c in range(3)] if n != "raw" else None
                rep[n]["residual_corr_with_truth"] = [float(np.corrcoef(r[c][valid], B[c][valid])[0, 1]) for c in range(3)] if n != "raw" else None

        print(f"draw {i} done ({time.time() - t0:.0f} s)", flush=True)

    nd = args.draws
    for n in names:
        E = np.stack(errs[n])                      # (draws, 3, ny, nx)
        rep[n]["rms_valid"] = [float(np.sqrt((E[:, c][:, valid] ** 2).mean()) / s0) for c in range(3)]
        rep[n]["rms_masked"] = [float(np.sqrt((E[:, c][:, ~valid] ** 2).mean()) / s0) for c in range(3)] if (~valid).any() else None
        bias = E.mean(0)
        var = E.var(0, ddof=1).mean() if nd > 1 else 0.0
        b2 = (bias[:, valid] ** 2).mean() - var / nd
        rep[n]["bias_rms"] = float(np.sqrt(max(b2, 0.0)) / s0)
        rep[n]["noise_rms"] = float(np.sqrt(var) / s0)
        rep[n]["bias_map_Bz"] = bias[2]

    # 4. null: no current
    for n in names:
        _, B0, Bm, sg, valid = measure(L, 500, current=0.0)
        X = demean(M[n](Bm, sg, valid, L.dx), valid)
        z = X[2] / s0
        rep[n]["null_rms"] = float(z[valid].std())
        rep[n]["null_peak"] = float(np.abs(z[valid]).max())
        rep[n]["null_corr_len_px"] = dn.correlation_length(X[2], valid)
        rep[n]["null_map_Bz"] = z

    print(f"null done ({time.time() - t0:.0f} s)", flush=True)

    # 5. weak short
    R, peak = weak_short(L, s0)
    Ls = q.with_short(L, resistance=R)
    _, Bn_true = q.ground_truth(L, CURRENT, D)
    _, Bs_true = q.ground_truth(Ls, CURRENT, D)
    dtrue = Bs_true - Bn_true
    keep = {n: [] for n in names}
    invent = {n: [] for n in names}
    for i in range(min(nd, 4)):
        _, _, Bm_n, sg_n, valid = measure(L, 200 + i)
        _, _, Bm_s, sg_s, _ = measure(Ls, 300 + i)
        for n in names:
            Xn = demean(M[n](Bm_n, sg_n, valid, L.dx), valid)
            Xs = demean(M[n](Bm_s, sg_s, valid, L.dx), valid)
            dt = demean(dtrue, valid)
            # projections on the true short pattern, all three components
            keep[n].append(float(((Xs - Xn) * dt)[:, valid].sum() / (dt[:, valid] ** 2).sum()))
            invent[n].append(float(((Xn - demean(Bn_true, valid)) * dt)[:, valid].sum() / (dt[:, valid] ** 2).sum()))

    for n in names:
        rep[n]["short_kept"] = float(np.mean(keep[n])); rep[n]["short_kept_sd"] = float(np.std(keep[n], ddof=1))
        rep[n]["short_invented"] = float(np.mean(invent[n])); rep[n]["short_invented_sd"] = float(np.std(invent[n], ddof=1))

    print(f"weak short (R = {R:.0f}x, peak {peak:.1f} sigma) done ({time.time() - t0:.0f} s)", flush=True)

    # 6. B -> J
    J, B, Bm, sg, valid = measure(L, 100)
    cur_true = net_currents(J, L)["A"][0]
    for n in names:
        X = rep[n]["example"]
        bz = X[2] if n != "raw" else q.inpaint(Bm[2], valid)
        Jt, lam, _ = q.tikhonov(bz, L.dx, D, s0)
        # a method that fills the scratch well (rms error there < 3 sigma) gets
        # pixels back at the median sigma. Others keep the mask
        fills = n != "raw" and max(rep[n]["rms_masked"] or [0]) < 3
        rep[n]["fills_mask"] = bool(fills)
        sig_in = np.where(np.isfinite(sg), sg, s0) if fills else sg
        if not fills and n != "raw":
            bz = q.inpaint(X[2], valid)
            Jt, lam, _ = q.tikhonov(bz, L.dx, D, s0)

        prob = q.Problem(X if n != "raw" else Bm, sig_in, L.dx, D, pad=L.margin + 48)
        Jl, _ = layout_constrained(prob, lam, L.metal, maxiter=600)
        rep[n]["tikhonov_map_err"] = float(np.linalg.norm(Jt - J) / np.linalg.norm(J))
        rep[n]["tikhonov_lambda"] = float(lam)
        rep[n]["layout_map_err"] = float(np.linalg.norm(Jl - J) / np.linalg.norm(J))
        rep[n]["layout_IA_err_pct"] = float(100 * (net_currents(Jl, L)["A"][0] - cur_true) / cur_true)

    print(f"B->J done ({time.time() - t0:.0f} s)", flush=True)

    # figure
    nm = len(names)
    fig, axs = plt.subplots(4, nm + 1, figsize=(3.1 * (nm + 1), 12.5))
    v = np.abs(B[2]).max() * 1e6
    axs[0, 0].imshow(B[2] * 1e6, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower"); axs[0, 0].set_title("true Bz [uT]", fontsize=9)
    axs[1, 0].axis("off"); axs[2, 0].axis("off"); axs[3, 0].axis("off")
    axs[1, 0].text(0.0, 0.5, "bias: mean error over\nnoise draws, Bz / sigma\n(structure the method\nadds or removes)", fontsize=9)
    axs[2, 0].text(0.0, 0.5, "null test: no current,\ndenoised Bz / sigma\n(raw: white noise)", fontsize=9)
    axs[3, 0].text(0.0, 0.5, "error vs truth, one draw,\nBz / sigma", fontsize=9)
    for j, n in enumerate(names, start=1):
        r = rep[n]
        axs[0, j].imshow(r["example"][2] * 1e6, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")
        axs[0, j].set_title(f"{n}\nrms err {r['rms_valid'][2]:.2f} sigma (Bz)", fontsize=9)
        axs[1, j].imshow(r["bias_map_Bz"] / s0, cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
        axs[1, j].set_title(f"bias rms {r['bias_rms']:.2f} sigma", fontsize=9)
        axs[2, j].imshow(r["null_map_Bz"], cmap="RdBu_r", vmin=-3, vmax=3, origin="lower")
        axs[2, j].set_title(f"null rms {r['null_rms']:.2f}, corr. len. {r['null_corr_len_px']:.0f} px", fontsize=9)
        axs[3, j].imshow((r["example"][2] - B[2]) / s0, cmap="RdBu_r", vmin=-3, vmax=3, origin="lower")
        axs[3, j].set_title(f"short kept {r['short_kept']:.2f}, invented {r['short_invented']:+.2f}", fontsize=9)

    for a in axs.ravel():
        a.set_xticks([]); a.set_yticks([])

    fig.tight_layout(); fig.savefig(out / "16_denoise.png", dpi=110); plt.close(fig)

    for n in names:
        for k in ("example", "bias_map_Bz", "null_map_Bz"):
            rep[n].pop(k)

    res = dict(standoff_um=D * 1e6, draws=nd, sigma_uT=s0 * 1e6, weak_short=dict(resistance=R, peak_sigma=peak),
               methods=rep, seconds=time.time() - t0, version=q.__version__, n2n=args.n2n)

    (out / "denoise.json").write_text(json.dumps(res, indent=2))
    for n in names:
        r = rep[n]
        print(f"{n:18s} rms {np.round(r['rms_valid'], 2)} masked {np.round(r['rms_masked'], 2) if r['rms_masked'] else '-'} "
              f"bias {r['bias_rms']:.2f} null {r['null_rms']:.2f}/{r['null_peak']:.1f}/{r['null_corr_len_px']:.0f}px "
              f"short kept {r['short_kept']:.2f} inv {r['short_invented']:+.2f} "
              f"J tik {r['tikhonov_map_err']:.3f} lay {r['layout_map_err']:.3f} IA {r['layout_IA_err_pct']:+.2f}%")


if __name__ == "__main__":
    main()
