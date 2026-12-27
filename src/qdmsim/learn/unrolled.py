"""Unrolled physics-informed network: B -> J.

Each stage does two things to a running estimate of the current J:

1. **Data step** (known physics, two learned numbers). Solve

       min_J  ||A J - B||^2 / (sigma^2 + floor^2)  +  ||J - J_prev||^2 / tau^2

   where A is Biot-Savart at the given standoff. ``tau`` says how far J may move
   from the previous estimate: large = trust the data, small = trust the network.
   What the standoff erased (exp(-kd) far below the noise) is left as it was.
2. **Clean-up** (learned prior). A small U-Net sees the measurement, the current
   estimate and what is left of the misfit, and adds a correction.

"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import D_SCALE
from .model import UNet


class SheetField:
    """A: J on an (h, w) periodic grid -> B on the interior (``pad`` cropped), for a
    batch of standoffs. Same convention as :func:`qdmsim.learn.model.forward_field`.

    Only the divergence-free part of J makes a field, and it is one scalar per pixel.
    The half spectrum ``s`` (Bz at zero standoff, normalised units) is what
    the data step solves for: B_z = exp(-kd) s, and J = curl-like transform of s."""

    def __init__(self, h, w, d_px, pad):
        dev = d_px.device
        ky = (2 * math.pi * torch.fft.fftfreq(h, device=dev))[:, None]
        kx = (2 * math.pi * torch.fft.rfftfreq(w, device=dev))[None, :]
        k = torch.sqrt(kx ** 2 + ky ** 2)
        ks = torch.where(k == 0, torch.ones_like(k), k)
        self.ux, self.uy = kx / ks, ky / ks                         # both 0 at k = 0
        self.att = torch.exp(-k[None] * d_px.float().view(-1, 1, 1)) * (k > 0)
        self.shape, self.pad = (h, w), pad
        # half-spectrum weights that make ``dot`` equal the sum over pixels
        self.mult = torch.full((1, w // 2 + 1), 2.0, device=dev)
        self.mult[:, 0] = 1
        if w % 2 == 0:
            self.mult[:, -1] = 1

    def split(self, J):
        """Half spectrum s of the divergence-free part of J."""
        Jk = torch.fft.rfft2(J)

        return 1j * (self.ux * Jk[:, 1] - self.uy * Jk[:, 0])

    def current(self, s):
        """Divergence-free J with spectrum s."""
        return torch.fft.irfft2(torch.stack([1j * self.uy * s, -1j * self.ux * s], 1), s=self.shape)

    def field(self, s):
        Bz = self.att * s
        p, (h, w) = self.pad, self.shape
        B = torch.fft.irfft2(torch.stack([-1j * self.ux * Bz, -1j * self.uy * Bz, Bz], 1), s=(h, w))

        return B[..., p:h - p, p:w - p]

    def adjoint(self, r):
        """Adjoint of :meth:`field` with respect to :meth:`dot`."""
        p = self.pad
        rk = torch.fft.rfft2(F.pad(r, (p, p, p, p)))

        return self.att * (rk[:, 2] + 1j * (self.ux * rk[:, 0] + self.uy * rk[:, 1]))

    def dot(self, a, b):
        re = a.real * b.real + a.imag * b.imag

        return (self.mult * re).sum((-2, -1), keepdim=True) / (self.shape[0] * self.shape[1])


class UnrolledNet(nn.Module):
    """``stages`` x (data step, small U-Net) + a last data step. Input and output
    are those of :class:`UNet`, so training and evaluation treat both alike."""

    def __init__(self, in_ch=6, base=16, depth=4, stages=4, cg_iters=6, pad=32):
        super().__init__()
        self.cfg = dict(arch="unrolled", in_ch=in_ch, base=base, depth=depth, stages=stages,
                        cg_iters=cg_iters, pad=pad)
        self.cg_iters, self.pad = cg_iters, pad
        self.nets = nn.ModuleList(UNet(in_ch + 5, base, depth) for _ in range(stages))   # + J (2), misfit (3)
        for net in self.nets:   # untrained network = physics only
            nn.init.zeros_(net.head.weight); nn.init.zeros_(net.head.bias)

        # in normalised units, where rms(B) = 1 and rms(J) is about 1-3
        self.log_tau = nn.Parameter(torch.linspace(math.log(1.0), math.log(0.1), stages + 1))
        self.log_floor = nn.Parameter(torch.tensor(math.log(0.02)))   # errors beyond the noise: gain, layer thickness

    @staticmethod
    def _weigh(r, w):
        """w * (r - weighted mean of r): symmetric, blind to a constant offset."""
        return w * (r - (w * r).sum((-2, -1), keepdim=True) / w.sum((-2, -1), keepdim=True).clamp_min(1e-12))

    def data_step(self, J, B, w, A, lam):
        """dJ from (A'WA + lam) dJ = A'W (B - A J): conjugate gradients from dJ = 0,
        preconditioned by the exact solution for evenly weighted pixels everywhere.
        dJ is divergence-free, so the divergence of J is left to the network."""
        lam = lam.view(-1, 1, 1)
        inv = 1 / (2 * A.att ** 2 + lam)
        r = A.adjoint(self._weigh(B - A.field(A.split(J)), w))
        ds = torch.zeros_like(r)
        z = inv * r
        p, rz = z, A.dot(r, z)
        for _ in range(self.cg_iters):
            q = A.adjoint(self._weigh(A.field(p), w)) + lam * p
            a = rz / A.dot(p, q).clamp_min(1e-20)
            ds, r = ds + a * p, r - a * q
            z = inv * r
            rz, old = A.dot(r, z), rz
            p = z + rz / old.clamp_min(1e-20) * p

        return J + A.current(ds)

    def forward(self, x):
        N, _, H, W = x.shape
        P = self.pad
        with torch.autocast(x.device.type, enabled=False):  # FFTs and CG in float32
            x = x.float()
            B, valid, sig = x[:, :3], x[:, 3:4], x[:, 4:5]
            A = SheetField(H + 2 * P, W + 2 * P, x[:, 5].mean((-1, -2)) * D_SCALE, P)
            var = sig ** 2 + torch.exp(2 * self.log_floor)
            # weights relative to the image's typical noise, so that w is about 1
            ref = (var * valid).sum((-2, -1), keepdim=True) / valid.sum((-2, -1), keepdim=True).clamp_min(1)
            w = valid * ref / var
            J = x.new_zeros(N, 2, H + 2 * P, W + 2 * P)

        for t in range(len(self.nets) + 1):
            with torch.autocast(x.device.type, enabled=False):
                J = self.data_step(J, B, w, A, (ref * torch.exp(-2 * self.log_tau[t])).view(N))
                if t == len(self.nets):
                    break

                Jin = J[..., P:P + H, P:P + W]
                misfit = (self._weigh(B - A.field(A.split(J)), w) / ref.sqrt()).clamp(-10, 10)
            dJ = self.nets[t](torch.cat([x, Jin, misfit], 1))
            J = J + F.pad(dJ.float(), (P, P, P, P))

        return J[..., P:P + H, P:P + W]


def build_model(cfg):
    """Model from a checkpoint's ``model_cfg``; configs without ``arch`` are U-Nets."""
    cfg = dict(cfg)
    return {"unet": UNet, "unrolled": UnrolledNet}[cfg.pop("arch", "unet")](**cfg)
