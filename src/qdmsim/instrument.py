"""A toy wide-field NV instrument: tiles, NV projections and artefacts.

* Four NV axes of a (100)-cut diamond; each tile records the projection of B on every axis.
* Overlapping tiles. Each tile has a Gaussian illumination profile.
  Sensitivity scales with light level (noise ~ sigma0 / sqrt(light)).
  An uncorrected gain error proportional to the light level mimics a missing flat-field correction.
* A per-tile, per-axis offset (background drift between acquisitions).
* Scratches on the diamond: low light and corrupted values along a line.

The instrument hands the analysis the raw tiles, the light maps and its own noise estimate,
which is roughly what a real QDM records.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NV_AXES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3.0)


@dataclass
class Tile:
    rows: slice
    cols: slice
    nv: np.ndarray     # (4, h, w) measured projections [T]
    light: np.ndarray  # (h, w) relative light level, 1 = nominal
    sigma: np.ndarray  # (h, w) per-pixel noise estimate [T] for each projection


@dataclass
class InstrumentConfig:
    tile: int = 64             # tile size [px]
    overlap: int = 12          # tile overlap [px]
    sigma0: float = 0.3e-6     # per-pixel noise at nominal light [T]
    vignetting: float = 0.6    # light at tile corner relative to centre
    gain_error: float = 0.05   # uncorrected gain ~ 1 + gain_error * (light - 1)
    offset_rms: float = 1.0e-6 # per-tile, per-axis background offset [T]
    n_scratches: int = 1
    seed: int = 0              # instrument state: tiles, offsets, scratches
    noise_seed: int | None = None  # shot noise; defaults to ``seed``
    extra: dict = field(default_factory=dict)


def _tile_starts(n, tile, overlap):
    step = tile - overlap
    starts = list(range(0, max(n - tile, 0) + 1, step))
    if starts[-1] + tile < n:
        starts.append(n - tile)

    return starts


def _light_profile(h, w, vignetting):
    y = np.linspace(-1, 1, h)[:, None]
    x = np.linspace(-1, 1, w)[None, :]
    s2 = -1.0 / np.log(vignetting) if vignetting < 1 else np.inf

    return np.exp(-(x ** 2 + y ** 2) / (2 * s2))


def _scratch_mask(shape, rng, n):
    m = np.zeros(shape, dtype=bool)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for _ in range(n):
        p = rng.uniform(0.2, 0.8, 2) * np.array(shape)
        a = rng.uniform(0, np.pi)
        dist = np.abs((yy - p[0]) * np.cos(a) - (xx - p[1]) * np.sin(a))
        along = (yy - p[0]) * np.sin(a) + (xx - p[1]) * np.cos(a)
        m |= (dist < 1.0) & (np.abs(along) < 0.35 * shape[0])

    return m


def measure(B: np.ndarray, cfg: InstrumentConfig = InstrumentConfig()):
    """Simulate a tiled acquisition of the true field B (3, ny, nx).

    Returns (tiles, scratch) where scratch is the true scratch mask (for scoring).
    """
    rng = np.random.default_rng(cfg.seed)
    nrng = rng if cfg.noise_seed is None else np.random.default_rng(cfg.noise_seed)
    ny, nx = B.shape[1:]
    proj = np.einsum("ac,cyx->ayx", NV_AXES, B)
    scratch = _scratch_mask((ny, nx), rng, cfg.n_scratches)
    tiles = []
    for r0 in _tile_starts(ny, cfg.tile, cfg.overlap):
        for c0 in _tile_starts(nx, cfg.tile, cfg.overlap):
            rs, cs = slice(r0, r0 + cfg.tile), slice(c0, c0 + cfg.tile)
            h, w = proj[:, rs, cs].shape[1:]
            light = _light_profile(h, w, cfg.vignetting) * rng.uniform(0.85, 1.15)
            light = np.where(scratch[rs, cs], 0.08 * light, light)
            sigma = cfg.sigma0 / np.sqrt(light)
            gain = 1 + cfg.gain_error * (light - 1)
            offset = rng.normal(0, cfg.offset_rms, (4, 1, 1))
            nv = gain * proj[:, rs, cs] + offset + sigma * nrng.standard_normal((4, h, w))
            # scratches also scatter light: values there are junk, not just noisy
            nv = np.where(scratch[rs, cs], nv + nrng.normal(0, 20 * cfg.sigma0, (4, h, w)), nv)
            tiles.append(Tile(rs, cs, nv, light, sigma))

    return tiles, scratch
