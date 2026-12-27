"""Evaluation of a trained model against the classical reconstructions.

Metrics (per chip):
  map_rel_err   ||J - J_true|| / ||J_true||                           (lower is better)
  phantom       ||J outside the fabricated metal (+2 px)|| / ||J_true||  (invented current)
  open_leak     mean |J| in an open's gap / mean |J_true| on metal      (truth ~0: hallucinated continuity)
  short_ratio   sum |J| on a short / sum |J_true| on it                (1 ideal; <1 suppressed)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .data import N_BASE_CH, from_normalised_J, normalise

UMD_DX = 2e-3 / 64            # 2 mm field of view on 64 px
UMD_THICKNESS = 14e-6         # current layer thickness: volume density [A/m^2] -> sheet [A/m]


def predict(model, B, sigma, valid, dx, standoff, design=None, device="cpu", batch=16):
    """J [A/m] for one map (B (3,H,W)) or a batch (B (N,3,H,W)); sigma may be None (estimated)."""
    import torch
    single = B.ndim == 3
    Bs = B[None] if single else B
    vs = np.broadcast_to(valid, Bs[:, 0].shape) if valid is not None else np.ones(Bs[:, 0].shape, bool)
    xs, ss = [], []
    for i in range(len(Bs)):
        sg = sigma[i] if (sigma is not None and not single and np.ndim(sigma) and len(sigma) == len(Bs)) else sigma
        x, s = normalise(Bs[i], sg, vs[i], dx, standoff if np.isscalar(standoff) else standoff[i])
        if model.cfg["in_ch"] > N_BASE_CH:
            dsg = design if (design is None or single or design.ndim == 2) else design[i]
            x = np.concatenate([x, (np.zeros_like(x[:1]) if dsg is None else dsg[None].astype(np.float32))])

        xs.append(x); ss.append(s)
    out = []
    with torch.no_grad():
        for i in range(0, len(xs), batch):
            xb = torch.from_numpy(np.stack(xs[i:i + batch])).to(device)
            out.append(model(xb).float().cpu().numpy())

    Jn = np.concatenate(out)
    J = np.stack([from_normalised_J(Jn[i], ss[i]) for i in range(len(xs))])

    return J[0] if single else J


def chip_metrics(Jr, s, actual_metal):
    J = s["J"]
    nrm = np.linalg.norm(J)
    out = dict(map_rel_err=float(np.linalg.norm(Jr - J) / nrm))
    outside = ~ndi.binary_dilation(actual_metal, iterations=2)
    out["phantom"] = float(np.linalg.norm(Jr[:, outside]) / nrm)
    mag, mag_t = np.hypot(*Jr), np.hypot(*J)
    if s["defect_kind"] == "open" and s["defect_mask"].any():
        out["open_leak"] = float(mag[s["defect_mask"]].mean() / mag_t[actual_metal].mean())

    if s["defect_kind"] == "short" and s["defect_mask"].any():
        out["short_ratio"] = float(mag[s["defect_mask"]].sum() / max(mag_t[s["defect_mask"]].sum(), 1e-30))

    return out


CONDITIONS = {
    # name: (standoff_um, GenConfig overrides)
    "d=2um": (2.0, {}),
    "d=5um": (5.0, {}),
    "d=10um": (10.0, {}),
    "OOD d=30um": (30.0, {}),
    "OOD wide traces": (5.0, dict(width=(10, 16), n_driven=(1, 3))),
}


def evaluate_chips(model, n=20, conditions=CONDITIONS, layout_prior=True, device="cpu", seed=777, log=print):
    """Held-out chips (disjoint seed stream from training). Returns a list of rows."""
    import qdmsim as q
    from qdmsim.generate import random_chip, sample
    from qdmsim.instrument import InstrumentConfig
    from qdmsim.reconstruct import layout_constrained

    from .data import GenConfig

    rows, examples = [], {}
    for ci, (name, (d_um, over)) in enumerate(conditions.items()):
        rng = np.random.default_rng([seed, ci])
        gc = GenConfig(**over)
        for i in range(n):
            chip = random_chip(rng, width=gc.width, n_driven=gc.n_driven, defect=["none", "short", "open"][i % 3])
            cfg = InstrumentConfig(seed=int(rng.integers(1 << 30)))
            s = sample(chip, current=1e-3, standoff=d_um * 1e-6, cfg=cfg)
            m = chip.design.margin
            actual = chip.actual.metal[m:-m, m:-m]
            res = {}
            res["Learned"] = predict(model, s["B"], s["sigma"], s["valid"], s["dx"], s["standoff"],
                                     design=s["design_metal"], device=device)
            sig = float(np.median(s["sigma"][2][s["valid"]]))
            bz = q.inpaint(s["B"][2], s["valid"])
            res["Fourier"], _ = q.fourier(bz, s["dx"], s["standoff"], sig)
            res["Tikhonov"], lam, _ = q.tikhonov(bz, s["dx"], s["standoff"], sig)
            if layout_prior:
                prob = q.Problem(s["B"], s["sigma"], s["dx"], s["standoff"], pad=m + 48)
                res["Layout prior"], _ = layout_constrained(prob, lam, chip.design.metal, maxiter=600)

            for k, Jr in res.items():
                rows.append(dict(condition=name, i=i, defect=s["defect_kind"], method=k, **chip_metrics(Jr, s, actual)))

            if i < 3:
                examples[(name, i)] = dict(J=s["J"], B=s["B"], res=res, defect=s["defect_kind"], design=s["design_metal"])

        med = {k: np.median([r["map_rel_err"] for r in rows if r["condition"] == name and r["method"] == k]) for k in res}
        log(f"{name}: median map error " + ", ".join(f"{k} {v:.3f}" for k, v in med.items()))

    return rows, examples


# UMD data (arXiv:2407.14553, Harvard Dataverse)
def load_umd_ood(folder):
    """Their out-of-distribution validation set as qdmsim arrays.

    Files are [config, row, col, component]; column index is x, Jxy is a volume
    density [A/m^2] in a 14 um layer."""
    from pathlib import Path
    f = Path(folder)
    B = np.load(f / "OutOfDistVal_64x64_50um_Bxyz.npy").astype(float)[..., :3]
    J = np.load(f / "OutOfDistVal_64x64_50um_Jxy.npy").astype(float)

    return np.moveaxis(B, -1, 1), np.moveaxis(J, -1, 1) * UMD_THICKNESS


def load_umd_experimental(folder):
    from pathlib import Path
    f = Path(folder)
    close = np.load(f / "64x64_close_standoff_experimentaldata.npy").astype(float)
    far = np.load(f / "64x64_far_standoff_experimentaldata.npy").astype(float)

    return np.moveaxis(close, -1, 1), np.moveaxis(far, -1, 1)


def scale_free_err(Jr, J):
    """Error after the best positive scalar fit (separates shape from the
    thickness/standoff calibration of a foreign dataset)."""
    a = max((Jr * J).sum() / max((Jr ** 2).sum(), 1e-300), 0.0)
    return float(np.linalg.norm(a * Jr - J) / np.linalg.norm(J))


def evaluate_umd_ood(model, folder, noise_frac=0.02, standoff=50e-6, device="cpu", seed=0, keras_pred=None):
    """Learned vs Fourier vs Tikhonov on their simulated OOD set, with white
    noise of ``noise_frac`` x rms(B) added. ``keras_pred``: optional array of their
    pretrained U-Net's predictions in their units (scripts/umd_keras_predict.py)."""
    import qdmsim as q
    B, J = load_umd_ood(folder)
    rng = np.random.default_rng(seed)
    rows = []
    sig_all = noise_frac * np.sqrt((B ** 2).mean((1, 2, 3)))
    Bn = B + sig_all[:, None, None, None] * rng.standard_normal(B.shape)
    valid = np.ones(B.shape[-2:], bool)
    JL = predict(model, Bn, sig_all, valid, UMD_DX, standoff, device=device)
    preds = {"Learned (qdmsim)": JL}
    if keras_pred is not None:
        preds["UMD U-Net (pretrained)"] = np.moveaxis(np.asarray(keras_pred, float), -1, 1) * UMD_THICKNESS

    for i in range(len(B)):
        res = {k: v[i] for k, v in preds.items()}
        res["Fourier"], _ = q.fourier(Bn[i, 2], UMD_DX, standoff, sig_all[i])
        res["Tikhonov"], _, _ = q.tikhonov(Bn[i, 2], UMD_DX, standoff, sig_all[i])
        for k, Jr in res.items():
            rows.append(dict(i=i, method=k, map_rel_err=float(np.linalg.norm(Jr - J[i]) / np.linalg.norm(J[i])),
                             scale_free_err=scale_free_err(Jr, J[i])))

    return rows, dict(B=Bn, J=J, preds=preds)
