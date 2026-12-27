"""Evaluate a trained model: held-out random chips vs Fourier/Tikhonov/layout prior,
hallucination metrics, and the UMD data (arXiv:2407.14553) if given.

    python scripts/eval_learned.py --ckpt runs/unet/best.pt --dataverse ~/Desktop/imaging/dataverse_files

Inference is light, so it runs on CPU by default (--device cuda to use the GPU).
Writes 11_learned_eval.png, 12_learned_examples.png, 13_umd.png, learned_eval.json.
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

from qdmsim.learn.evaluate import (CONDITIONS, UMD_DX, evaluate_chips, evaluate_umd_ood,
                                   load_umd_experimental, predict)
from qdmsim.learn.train import load_model


def med(rows, key, **sel):
    v = [r[key] for r in rows if key in r and all(r[k] == x for k, x in sel.items())]
    return float(np.median(v)) if v else None


IN_DIST = ("d=2um", "d=5um", "d=10um")


def hallucination(rows, methods):
    """Medians over the in-distribution conditions only (out-of-range blow-ups
    of the Fourier method would otherwise dominate the plots)."""
    rr = [r for r in rows if r["condition"] in IN_DIST]

    return {m: dict(phantom=med(rr, "phantom", method=m), open_leak=med(rr, "open_leak", method=m),
                    short_ratio=med(rr, "short_ratio", method=m)) for m in methods}


def figure11(rows, summary, methods, conds, path):
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    w = 0.8 / len(methods)
    for j, m in enumerate(methods):
        axs[0].bar(np.arange(len(conds)) + j * w, [summary["median"][c][m] for c in conds], w, label=m)
    axs[0].set_xticks(np.arange(len(conds)) + 0.4 - w / 2, conds, rotation=20, fontsize=8)
    axs[0].set(ylabel="median relative L2 error", title="J map error (bars clipped at 1.5)", ylim=(0, 1.5))
    axs[0].legend(fontsize=8)
    for ax, key, title, ideal in ((axs[1], "phantom", "current outside metal (in-distribution)", 0),
                                  (axs[2], "open_leak", "current across an open (truth 0; in-dist.)", 0),
                                  (axs[3], "short_ratio", "current on a short (truth 1; in-dist.)", 1)):
        data = [[r[key] for r in rows if key in r and r["method"] == m and r["condition"] in IN_DIST] for m in methods]
        ax.boxplot([d if d else [np.nan] for d in data], tick_labels=methods); ax.axhline(ideal, color="k", lw=0.8, ls="--")
        ax.set_title(title, fontsize=10); ax.tick_params(axis="x", labelsize=8, rotation=15)

    for ax in axs:
        ax.grid(alpha=0.3)

    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=20, help="chips per condition")
    ap.add_argument("--no-layout-prior", action="store_true", help="skip the slow layout-prior baseline")
    ap.add_argument("--dataverse", default=None, help="folder of the UMD replication data")
    ap.add_argument("--umd-keras-pred", default=None, help="npy from scripts/umd_keras_predict.py")
    ap.add_argument("--umd-noise", type=float, default=0.02, help="noise added to UMD OOD set, x rms(B)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="", help="suffix for output files (compare runs)")
    ap.add_argument("--replot", action="store_true", help="redo figure 11 from an existing learned_eval json")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.replot:
        jf = out / f"learned_eval{a.tag}.json"
        summary = json.loads(jf.read_text())
        rows = summary["rows"]
        methods = list(dict.fromkeys(r["method"] for r in rows))
        summary["hallucination"] = hallucination(rows, methods)
        figure11(rows, summary, methods, list(CONDITIONS), out / f"11_learned_eval{a.tag}.png")
        jf.write_text(json.dumps(summary, indent=2, default=float))
        print(json.dumps(summary["hallucination"], indent=2))

        return

    model, ck = load_model(a.ckpt, a.device)
    model.to(a.device)
    t0 = time.time()
    rows, ex = evaluate_chips(model, a.n, layout_prior=not a.no_layout_prior, device=a.device)
    methods = list(dict.fromkeys(r["method"] for r in rows))
    conds = list(CONDITIONS)
    summary = dict(ckpt=str(a.ckpt), model_cfg=ck["model_cfg"], train_args=ck["args"], best_val=ck["state"]["best"],
                   chips_per_condition=a.n, median={}, hallucination={})
    for c in conds:
        summary["median"][c] = {m: med(rows, "map_rel_err", condition=c, method=m) for m in methods}

    summary["hallucination"] = hallucination(rows, methods)
    figure11(rows, summary, methods, conds, out / f"11_learned_eval{a.tag}.png")
    # figure 12: example maps (one per defect kind at 5 um, plus OOD standoff)
    picks = [k for k in ex if k[0] in ("d=5um", "OOD d=30um")][:6]
    fig, axs = plt.subplots(len(picks), len(methods) + 1, figsize=(2.6 * (len(methods) + 1), 2.6 * len(picks)))
    axs = np.atleast_2d(axs)
    for r, k in enumerate(picks):
        e = ex[k]
        vmax = np.percentile(np.hypot(*e["J"]), 99.5)
        maps = [("truth", e["J"])] + [(m, e["res"][m]) for m in methods]
        for cidx, (nm, Jm) in enumerate(maps):
            ax = axs[r, cidx]
            ax.imshow(np.hypot(*Jm), vmin=0, vmax=vmax, cmap="magma", origin="lower")
            ax.contour(e["design"], [0.5], colors="w", linewidths=0.3)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{nm}" + (f"\n{k[0]}, {e['defect']}" if cidx == 0 else ""), fontsize=8)

    fig.tight_layout(); fig.savefig(out / f"12_learned_examples{a.tag}.png", dpi=110); plt.close(fig)

    if a.dataverse:
        dv = Path(a.dataverse).expanduser()
        kp = np.load(a.umd_keras_pred) if a.umd_keras_pred else None
        urows, u = evaluate_umd_ood(model, dv / "Data/OutOfDistribution", a.umd_noise, device=a.device, keras_pred=kp)
        um = list(dict.fromkeys(r["method"] for r in urows))
        summary["umd_ood"] = {m: dict(map_rel_err=med(urows, "map_rel_err", method=m),
                                      scale_free_err=med(urows, "scale_free_err", method=m)) for m in um}
        close, far = load_umd_experimental(dv / "Data/Experimental")
        # standoffs are nominal (their close/far settings). dx assumed equal to the simulations
        Jc = predict(model, close, None, None, UMD_DX, 50e-6, device=a.device)
        Jf = predict(model, far, None, None, UMD_DX, 500e-6, device=a.device)
        differ = [i for i in range(len(close)) if not np.allclose(close[i], far[i])]
        cons = [float(np.corrcoef(np.hypot(*Jc[i]).ravel(), np.hypot(*Jf[i]).ravel())[0, 1]) for i in differ]
        summary["umd_experimental"] = dict(n_frames=len(close), frames_close_differs_from_far=differ,
                                           corr_absJ_close_vs_far=cons,
                                           note="nominal standoffs 50/500 um and 31.25 um pixels assumed")
        fig, axs = plt.subplots(3, 2 + len(um), figsize=(2.6 * (2 + len(um)), 8))
        for r, i in enumerate([0, 30, 60]):
            axs[r, 0].imshow(u["B"][i, 2], cmap="RdBu_r", origin="lower"); axs[r, 0].set_title("their B_z (+noise)", fontsize=8)
            vmax = np.percentile(np.hypot(*u["J"][i]), 99.5)
            axs[r, 1].imshow(np.hypot(*u["J"][i]), cmap="magma", vmin=0, vmax=vmax, origin="lower"); axs[r, 1].set_title("their truth |J|", fontsize=8)
            for cidx, m in enumerate(um):
                Jm = u["preds"][m][i] if m in u["preds"] else None
                if Jm is None:
                    import qdmsim as q
                    sg = a.umd_noise * np.sqrt((u["B"][i] ** 2).mean())
                    Jm = (q.fourier(u["B"][i, 2], UMD_DX, 50e-6, sg)[0] if m == "Fourier"
                          else q.tikhonov(u["B"][i, 2], UMD_DX, 50e-6, sg)[0])

                err = [x["map_rel_err"] for x in urows if x["i"] == i and x["method"] == m][0]
                axs[r, 2 + cidx].imshow(np.hypot(*Jm), cmap="magma", vmin=0, vmax=vmax, origin="lower")
                axs[r, 2 + cidx].set_title(f"{m}\nerr {err:.2f}", fontsize=8)

        for ax in axs.ravel():
            ax.set_xticks([]); ax.set_yticks([])

        fig.tight_layout(); fig.savefig(out / f"13_umd{a.tag}.png", dpi=110); plt.close(fig)
        if differ:
            fig, axs = plt.subplots(2, min(4, len(differ)), figsize=(3 * min(4, len(differ)), 6), squeeze=False)
            for c, i in enumerate(differ[:4]):
                axs[0, c].imshow(np.hypot(*Jc[i]), cmap="magma", origin="lower"); axs[0, c].set_title(f"frame {i}: from close", fontsize=8)
                axs[1, c].imshow(np.hypot(*Jf[i]), cmap="magma", origin="lower"); axs[1, c].set_title(f"from far (corr {cons[c]:.2f})", fontsize=8)

            for ax in axs.ravel():
                ax.set_xticks([]); ax.set_yticks([])

            fig.tight_layout(); fig.savefig(out / f"14_umd_experimental{a.tag}.png", dpi=110); plt.close(fig)

    summary["rows"] = rows
    (out / f"learned_eval{a.tag}.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "train_args")}, indent=2, default=float))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
