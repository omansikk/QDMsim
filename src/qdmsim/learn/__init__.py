"""Learned B -> J reconstruction (optional; needs PyTorch for model/train/evaluate).

``data`` is numpy-only: it builds normalised, sharded training sets from
:mod:`qdmsim.generate`. ``model``, ``train`` and ``evaluate`` import torch.

Normalisation (pixel units, scale-free):
    s      = rms of the measured B over valid pixels           [T]
    B_n    = B / s
    J_n    = MU0 * J / (2 s)                                    (J sheet current [A/m])
    d_px   = standoff / dx
so that  Bz_n(k) = exp(-k d_px) * i (kx Jy_n - ky Jx_n) / k  with k in rad/px.
The same network therefore applies to any current, pixel size or standoff
(within the trained d_px range), including the UMD data (31 um pixels).
"""
