"""Synthetic chip layouts: a metal mask plus a battery that drives it.

A layout is one metal layer on a square pixel grid. The grid is the field of
view (FOV) plus a ``margin`` on every side. Traces run out of the FOV into the
margin, where buses close the circuit through a "battery", i.e. a source pad at
V = 1 touching a sink pad at V = 0. Closing the loop keeps the current
divergence-free everywhere except at that one far-away point. Without it, the
part of the current a magnetometer can see would not be confined to the metal.

Defects are edits of the mask: a short adds metal that is not in the design,
an open removes a bit.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Layout:
    metal: np.ndarray   # bool (Ny, Nx) on the full grid, True where there is metal
    source: np.ndarray  # bool, pads held at V = 1
    sink: np.ndarray    # bool, pads held at V = 0
    dx: float           # pixel size [m]
    margin: int         # pixels of grid outside the FOV on each side
    name: str = "layout"
    resistance: np.ndarray | None = None  # relative sheet resistance per pixel (default 1)

    @property
    def shape(self) -> tuple[int, int]:
        return self.metal.shape

    @property
    def fov(self) -> tuple[slice, slice]:
        m = self.margin

        return slice(m, self.shape[0] - m), slice(m, self.shape[1] - m)

    @property
    def fov_metal(self) -> np.ndarray:
        return self.metal[self.fov]

    def sheet_resistance(self) -> np.ndarray:
        r = np.ones(self.shape) if self.resistance is None else self.resistance

        return np.where(self.metal, r, np.inf)

    def with_metal(self, add=None, remove=None, name: str | None = None, add_resistance: float = 1.0) -> "Layout":
        metal = self.metal.copy()
        res = np.ones(self.shape) if self.resistance is None else self.resistance.copy()
        if add is not None:
            res = np.where(add & ~metal, add_resistance, res)
            metal |= add

        if remove is not None:
            metal &= ~remove

        return replace(self, metal=metal, resistance=res, name=name or self.name)


def demo_layout(n: int = 160, dx: float = 1e-6, margin: int = 48) -> Layout:
    """Three nets in an n x n FOV (default 160 um).

    * Trace A: straight, from the left (V = 1) bus to the right (V = 0) bus.
    * Trace B: a meander, left bus to right bus.
    * Trace C: a stub tied to the right bus only. It carries no current unless
      something shorts it to a driven net.
    """
    m = margin
    N = n + 2 * m
    s = (N, N)
    metal = np.zeros(s, dtype=bool)
    w = max(4, n // 20)  # trace width
    bw = 4               # bus width
    o = 4                # bus offset from the grid edge

    def box(r0, r1, c0, c1):
        metal[m + r0:m + r1, m + c0:m + c1] = True

    rA = int(0.18 * n)
    rC = rA + 3 * w
    rB = int(0.50 * n)
    rB2 = int(0.80 * n)
    cB = int(0.60 * n)
    left, right = o - m, N - m - o  # bus columns in FOV coordinates

    box(rA, rA + w, left, right)                 # A
    box(rC, rC + w, int(0.25 * n), right)        # C
    box(rB, rB + w, left, cB + w)                # B, first leg
    box(rB, rB2 + w, cB, cB + w)                 # B, riser
    box(rB2, rB2 + w, cB, right)                 # B, last leg

    # buses
    metal[o:N - o, o:o + bw] = True              # left bus
    metal[o:N - o, N - o - bw:N - o] = True      # right bus
    metal[o:o + bw, o:N - o] = True              # top bus with the battery in it

    mid = N // 2
    source = np.zeros(s, dtype=bool)
    sink = np.zeros(s, dtype=bool)
    source[o:o + bw, mid - 3:mid] = True
    sink[o:o + bw, mid:mid + 3] = True

    return Layout(metal=metal, source=source, sink=sink, dx=dx, margin=m, name="nominal")


def _fov_box(layout: Layout, rows, cols) -> np.ndarray:
    b = np.zeros(layout.shape, dtype=bool)
    m = layout.margin
    b[m + rows[0]:m + rows[1], m + cols[0]:m + cols[1]] = True

    return b


def with_short(layout: Layout, col_frac: float = 0.45, width: int | None = None, resistance: float = 1.0) -> Layout:
    """Bridge trace A to the grounded stub C (a short).

    ``resistance`` is the bridge's sheet resistance relative to the design metal.
    Real shorts (residue, filaments, damaged dielectric) are often resistive,
    which makes them hot spots in thermal imaging.
    """
    fm = layout.fov_metal
    n = fm.shape[1]
    w = width or max(2, n // 60)
    c = int(col_frac * n)
    rows = np.where(fm[:, c])[0]
    runs = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
    top, bot = runs[0][-1], runs[1][0]

    return layout.with_metal(add=_fov_box(layout, (top, bot + 1), (c, c + w)), name="short",  add_resistance=resistance)


def with_open(layout: Layout, col_frac: float = 0.35, width: int | None = None) -> Layout:
    """Cut the first leg of the meander B (an open)."""
    ny, nx = layout.fov_metal.shape
    w = width or max(2, nx // 60)
    c = int(col_frac * nx)
    cut = _fov_box(layout, (int(0.45 * ny), int(0.62 * ny)), (c, c + w))

    return layout.with_metal(remove=cut, name="open")


def fa_bias(layout: Layout) -> Layout:
    """Failure-analysis bias: drive net A against the grounded stub C.

    This is the standard set-up for finding a short: bias two nets that should be isolated,
    so any current that flows is leakage. The buses are removed and pads go on A's left end (V = 1)
    and C's right end (V = 0). No current flows in an undamaged circuit.
    With a short, all of it goes through the short, and a resistive short becomes the dominant heat source.
    """
    N = layout.shape[0]
    o, bw = 4, 4
    metal = layout.metal.copy()
    metal[:, o:o + bw] = False
    metal[:, N - o - bw:N - o] = False
    metal[o:o + bw, :] = False
    n = N - 2 * layout.margin
    w = max(4, n // 20)
    m = layout.margin
    rA = m + int(0.18 * n)
    rC = rA + 3 * w
    source = np.zeros(layout.shape, dtype=bool)
    sink = np.zeros(layout.shape, dtype=bool)
    cA = np.nonzero(metal[rA])[0].min()
    cC = np.nonzero(metal[rC])[0].max()
    source[rA:rA + w, cA:cA + 3] = True
    sink[rC:rC + w, cC - 2:cC + 1] = True

    return replace(layout, metal=metal, source=source, sink=sink, name=layout.name + "+fa")
