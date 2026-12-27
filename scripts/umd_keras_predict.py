"""Predictions of the UMD pretrained U-Net on their OOD set (optional comparison).

Needs tensorflow <= 2.15 (their requirement), so run it in a separate env:
    python scripts/umd_keras_predict.py --dataverse ~/Desktop/imaging/dataverse_files \
        --model MAGIC_UNet_64x64_50um --out results/umd_keras_pred.npy
then pass --umd-keras-pred results/umd_keras_pred.npy to eval_learned.py.
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dataverse", required=True)
ap.add_argument("--model", default="MAGIC_UNet_64x64_50um", help="folder (under --dataverse) holding the SavedModel")
ap.add_argument("--out", default="results/umd_keras_pred.npy")
a = ap.parse_args()

import tensorflow as tf

root = Path(a.dataverse)
cands = [p.parent for p in (root / a.model).rglob("saved_model.pb")] or [root / a.model]
model = tf.keras.models.load_model(str(cands[0]))
B = np.load(root / "Data/OutOfDistribution/OutOfDistVal_64x64_50um_Bxyz.npy")[..., :3].astype(np.float32)
norm = np.sqrt((B ** 2).sum(-1)).max(axis=(1, 2))
x = B / np.where(norm > 0, norm, 1)[:, None, None, None]
jx, jy = model.predict(x)
J = np.concatenate([jx, jy], -1) * norm[:, None, None, None] * 1e11
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.save(a.out, J)
print(f"saved {J.shape} to {a.out}")
