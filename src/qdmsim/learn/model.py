"""U-Net for normalised B -> J, plus a differentiable forward model."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout, groups=8):
        super().__init__()
        g = min(groups, cout)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(g, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(g, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))

        return F.silu(h + self.skip(x))


class UNet(nn.Module):
    """Plain residual U-Net. ``depth`` poolings. Input H, W must be divisible
    by 2**depth (160 and 64 both work with depth 4).

    ``out='J'`` predicts (Jx_n, Jy_n) directly; ``out='g'`` predicts a stream
    function and returns J = (dg/dy, -dg/dx) by central differences, so J is
    divergence-free by construction (at the price of damping the Nyquist row).
    """

    def __init__(self, in_ch=6, base=32, depth=4, out="J"):
        super().__init__()
        self.cfg = dict(in_ch=in_ch, base=base, depth=depth, out=out)
        chs = [base * 2 ** min(i, 3) for i in range(depth + 1)]
        self.inc = Block(in_ch, chs[0])
        self.down = nn.ModuleList(Block(chs[i], chs[i + 1]) for i in range(depth))
        self.up = nn.ModuleList(Block(chs[i + 1] + chs[i], chs[i]) for i in reversed(range(depth)))
        self.mid = nn.Sequential(Block(chs[-1], chs[-1]),
                                 nn.Conv2d(chs[-1], chs[-1], 3, padding=2, dilation=2), nn.SiLU())
        self.head = nn.Conv2d(chs[0], 2 if out == "J" else 1, 1)
        self.out = out

    def forward(self, x):
        h = self.inc(x)
        skips = [h]
        for blk in self.down:
            h = blk(F.avg_pool2d(h, 2))
            skips.append(h)

        h = h + self.mid(h)
        skips.pop()
        for blk in self.up:
            s = skips.pop()
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = blk(torch.cat([h, s], 1))

        o = self.head(h)
        if self.out == "g":
            g = F.pad(o, (1, 1, 1, 1), mode="replicate")
            Jx = (g[:, :, 2:, 1:-1] - g[:, :, :-2, 1:-1]) / 2
            Jy = -(g[:, :, 1:-1, 2:] - g[:, :, 1:-1, :-2]) / 2
            o = torch.cat([Jx, Jy], 1)

        return o


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def forward_field(Jn, d_px, pad=32):
    """Normalised field (Bx_n, By_n, Bz_n) of normalised sheet current Jn
    (N, 2, H, W), standoff d_px (N,) in pixels. Zero padding (current outside
    the image is unknown), computed in float32."""
    Jn = Jn.float()
    N, _, H, W = Jn.shape
    Jp = F.pad(Jn, (pad, pad, pad, pad))
    h, w = Jp.shape[-2:]
    ky = (2 * math.pi * torch.fft.fftfreq(h, device=Jn.device))[:, None]
    kx = (2 * math.pi * torch.fft.rfftfreq(w, device=Jn.device))[None, :]
    k = torch.sqrt(kx ** 2 + ky ** 2)
    ks = torch.where(k == 0, torch.ones_like(k), k)
    Jk = torch.fft.rfft2(Jp)
    att = torch.exp(-k[None] * d_px.float().view(N, 1, 1))
    Bz = att * 1j * (kx * Jk[:, 1] - ky * Jk[:, 0]) / ks
    Bz = torch.where(k == 0, torch.zeros_like(Bz), Bz)
    Bx = -1j * kx / ks * Bz
    By = -1j * ky / ks * Bz
    B = torch.stack([torch.fft.irfft2(c, s=(h, w)) for c in (Bx, By, Bz)], 1)

    return B[..., pad:pad + H, pad:pad + W]


def field_loss(Jn_pred, Jn_true, x, d_scale=10.0, floor=0.02):
    """Per-sample misfit between the fields of the predicted and the true current:
    mean of |A (J_pred - J_true)|^2 / (sigma^2 + floor^2) over pixels and components.

    About 1 means the error in J changes the field by as much as the noise. The
    measured field is not used: it contains the field of the leads outside the image
    (20-60 % of its rms), which a cropped J cannot reproduce, so even the true J would
    be penalised. In the difference that field cancels, as do offsets and noise.
    ``floor`` (in units of rms B) keeps chips with very little noise from dominating.
    Needs the true J, so it is for simulated training data only."""
    dB = forward_field(Jn_pred.float() - Jn_true.float(), x[:, 5].mean((-1, -2)) * d_scale)
    valid, sig = x[:, 3:4].float(), x[:, 4:5].float()
    chi2 = valid * dB ** 2 / (sig ** 2 + floor ** 2)

    return chi2.sum((1, 2, 3)) / (3 * valid.sum((1, 2, 3))).clamp_min(1)
