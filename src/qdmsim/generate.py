"""Random chip layouts and defects, for training and testing at scale.

Layouts follow the same circuit as ``demo_layout``.

* **driven nets** run from the left bus to the right bus as Manhattan
  polylines (horizontal runs with vertical jogs), with random widths and
  sheet resistances.
* **stubs** touch only one bus, so they carry no current unless shorted.

Nets keep a minimum spacing, so a healthy layout has no accidental shorts.
Each layout comes with a net-id map, which is used to place defects and to score diagnoses:
* ``short``: a bridge (optionally resistive) across the narrowest gap between two different nets.
* ``open``: a cut through a driven net.
* ``none``: healthy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.ndimage as ndi

from .layout import Layout

BUS = -1


@dataclass
class Chip:
    design: Layout             # what the designer drew
    actual: Layout             # what was fabricated (design + defect)
    nets: np.ndarray           # int (N, N): 0 empty, -1 bus, k > 0 net id (design)
    driven: list[int]          # ids of nets connected to both buses
    defect: dict = field(default_factory=lambda: {"kind": "none"})


def _buses(N, o=4, bw=4):
    bus = np.zeros((N, N), dtype=bool)
    bus[o:N - o, o:o + bw] = True
    bus[o:N - o, N - o - bw:N - o] = True
    bus[o:o + bw, o:N - o] = True
    mid = N // 2
    src = np.zeros((N, N), dtype=bool); snk = np.zeros((N, N), dtype=bool)
    src[o:o + bw, mid - 3:mid] = True
    snk[o:o + bw, mid:mid + 3] = True

    return bus, src, snk, o + bw, N - o - bw  # inner edges of left/right bus


def _route(rng, N, m, x_start, x_end, w, max_jogs):
    """A Manhattan polyline from x_start to x_end as a list of boxes (r0, r1, c0, c1)."""
    n = N - 2 * m
    y = int(rng.integers(m + 4, N - m - 4 - w))
    njog = int(rng.integers(0, max_jogs + 1))
    xs = sorted(rng.choice(np.arange(m + 8, N - m - 8 - w), size=njog, replace=False)) if njog else []
    boxes, x = [], x_start
    for xj in xs:
        boxes.append((y, y + w, x, xj + w))
        y2 = int(np.clip(y + rng.integers(-n // 3, n // 3 + 1), m + 4, N - m - 4 - w))
        boxes.append((min(y, y2), max(y, y2) + w, xj, xj + w))
        y, x = y2, xj

    boxes.append((y, y + w, x, x_end))

    return boxes


def random_chip(rng=None, n: int = 160, dx: float = 1e-6, margin: int = 48,
                n_driven=(2, 4), n_stubs=(0, 2), width=(3, 9), space: int = 4,
                max_jogs: int = 2, resistance=(0.7, 1.5), defect: str | None = None,
                short_resistance=(1.0, 30.0), max_tries: int = 200) -> Chip:
    """Draw a random chip. ``defect`` is 'short', 'open', 'none' or None (random)."""
    rng = np.random.default_rng(rng)
    N = n + 2 * margin
    bus, src, snk, xl, xr = _buses(N)
    nets = np.where(bus, BUS, 0)
    res = np.ones((N, N))
    want_driven = int(rng.integers(n_driven[0], n_driven[1] + 1))
    want_stub = int(rng.integers(n_stubs[0], n_stubs[1] + 1))
    driven, nid = [], 0
    plan = ["driven"] * want_driven + ["stub"] * want_stub
    for kind in plan:
        for _ in range(max_tries):
            w = int(rng.integers(width[0], width[1] + 1))
            if kind == "driven":
                boxes = _route(rng, N, margin, xl - 1, xr + 1, w, max_jogs)

            else:  # stub: tied to one bus, other end free inside the FOV
                cut = int(rng.integers(margin + n // 5, N - margin - n // 5))
                if rng.random() < 0.5:
                    boxes = _route(rng, N, margin, xl - 1, cut, w, 0)

                else:
                    boxes = _route(rng, N, margin, cut, xr + 1, w, 0)

            mask = np.zeros((N, N), dtype=bool)
            for r0, r1, c0, c1 in boxes:
                mask[r0:r1, c0:c1] = True

            others = ndi.binary_dilation(nets > 0, iterations=space)
            if (mask & others).any():
                continue

            nid += 1
            nets[mask & (nets == 0)] = nid
            res[mask] = rng.uniform(*resistance)
            if kind == "driven":
                driven.append(nid)

            break

    if len(driven) == 0:
        return random_chip(rng, n, dx, margin, n_driven, n_stubs, width, space, max_jogs,
                           resistance, defect, short_resistance, max_tries)

    design = Layout(metal=nets != 0, source=src, sink=snk, dx=dx, margin=margin, name="random", resistance=res)
    chip = Chip(design=design, actual=design, nets=nets, driven=driven)
    kind = defect or rng.choice(["none", "short", "open"])
    if kind == "short":
        chip = add_short(chip, rng, short_resistance)

    elif kind == "open":
        chip = add_open(chip, rng)

    return chip


def _runs(col):
    """(start, stop, value) for runs of equal non-zero values in a 1-D int array."""
    out, i = [], 0
    while i < col.size:
        if col[i] != 0:
            j = i
            while j < col.size and col[j] == col[i]:
                j += 1

            out.append((i, j, int(col[i])))
            i = j

        else:
            i += 1

    return out


def add_short(chip: Chip, rng, resistance=(1.0, 30.0), max_gap: int = 16, width=(1, 3)) -> Chip:
    """Bridge the gap between two different nets, vertically or horizontally."""
    m = chip.design.margin
    N = chip.nets.shape[0]
    cands = []
    for axis in (0, 1):
        for i in range(m + 2, N - m - 2):
            line = chip.nets[:, i] if axis == 0 else chip.nets[i, :]
            runs = [r for r in _runs(line) if r[2] > 0]
            for (a0, a1, na), (b0, b1, nb) in zip(runs, runs[1:]):
                gap = b0 - a1
                if na != nb and 0 < gap <= max_gap and m < a1 and b0 < N - m:
                    cands.append((axis, i, a1, b0, na, nb))

    if not cands:
        return chip

    axis, i, g0, g1, na, nb = cands[int(rng.integers(len(cands)))]
    w = int(rng.integers(width[0], width[1] + 1))
    bridge = np.zeros_like(chip.design.metal)
    if axis == 0:
        bridge[g0:g1, i:i + w] = True

    else:
        bridge[i:i + w, g0:g1] = True

    bridge &= ~chip.design.metal
    r = float(np.exp(rng.uniform(np.log(resistance[0]), np.log(resistance[1]))))
    actual = chip.design.with_metal(add=bridge, name="short", add_resistance=r)
    rows, cols = np.nonzero(bridge)
    defect = dict(kind="short", nets=[na, nb], resistance=r, bbox_fov=[int(rows.min() - m), int(rows.max() - m + 1),
                  int(cols.min() - m), int(cols.max() - m + 1)], mask=bridge)

    return Chip(chip.design, actual, chip.nets, chip.driven, defect)


def add_open(chip: Chip, rng, width=(1, 3)) -> Chip:
    """Cut a driven net across its full width somewhere inside the FOV."""
    m = chip.design.margin
    N = chip.nets.shape[0]
    net = int(rng.choice(chip.driven))
    on = np.argwhere(chip.nets[m:N - m, m:N - m] == net) + m
    for _ in range(100):
        y, x = on[int(rng.integers(len(on)))]
        w = int(rng.integers(width[0], width[1] + 1))
        # cut across the trace: find the run through (y, x) along the narrower direction
        col_run = [r for r in _runs(chip.nets[:, x]) if r[0] <= y < r[1]][0]
        row_run = [r for r in _runs(chip.nets[y, :]) if r[0] <= x < r[1]][0]
        cut = np.zeros_like(chip.design.metal)
        if col_run[1] - col_run[0] <= row_run[1] - row_run[0]:
            cut[col_run[0]:col_run[1], x:x + w] = True

        else:
            cut[y:y + w, row_run[0]:row_run[1]] = True

        cut &= chip.nets == net
        if cut.any():
            break

    actual = chip.design.with_metal(remove=cut, name="open")
    rows, cols = np.nonzero(cut)
    defect = dict(kind="open", nets=[net], bbox_fov=[int(rows.min() - m), int(rows.max() - m + 1), int(cols.min() - m),
                  int(cols.max() - m + 1)], mask=cut)

    return Chip(chip.design, actual, chip.nets, chip.driven, defect)


def net_current(J_full: np.ndarray, chip: Chip, net: int) -> float:
    """Total current [A] carried by a net."""
    m = chip.design.margin
    N = chip.nets.shape[0]
    best = 0.0
    for c in range(m, N - m):
        sel = chip.nets[:, c] == net
        if sel.any():
            best = max(best, abs(J_full[0][sel, c].sum()) * chip.design.dx)

    return best


def sample(chip: Chip, current: float = 1e-3, standoff: float = 5e-6, cfg=None, seed: int = 0) -> dict:
    """One training/test example: truth and a realistic stitched measurement.

    Returns a dict with FOV arrays: ``J`` (true) [A/m], ``B_true`` and ``B`` (measured, after flat-field/stitch) [T],
     ``sigma`` [T] (inf where masked), ``valid``, ``design_metal``, ``defect_mask``, plus the scalars used.
    """
    from .instrument import InstrumentConfig, measure
    from .processing import stitch, to_vector
    from .simulate import ground_truth

    cfg = cfg or InstrumentConfig(seed=seed)
    J, B = ground_truth(chip.actual, current, standoff)
    tiles, _ = measure(B, cfg)
    nv, sig, valid = stitch(tiles, B.shape[1:], gain_error=cfg.gain_error)
    Bm, sB = to_vector(nv, sig)
    m = chip.design.margin
    dmask = chip.defect.get("mask")

    return dict(
        J=J, B_true=B, B=np.where(valid, Bm, 0.0), sigma=np.where(valid, sB, np.inf), valid=valid,
        design_metal=chip.design.metal[m:-m, m:-m],
        defect_mask=(dmask[m:-m, m:-m] if dmask is not None else np.zeros(J.shape[1:], bool)),
        defect_kind=chip.defect["kind"], current=current, standoff=standoff, dx=chip.design.dx,
        instrument_seed=cfg.seed,
    )
