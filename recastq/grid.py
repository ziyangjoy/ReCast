# Copyright 2026 The ReCast Authors. Licensed under the Apache License, Version 2.0.
"""Target grids, scale initialisation and the grid-alignment penalty.

Convention: weights are ``(..., out, in)`` (``nn.Linear`` layout; any leading dims are batch dims).  A group is
``group_size`` consecutive INPUT columns of one output row.  A grid is a per-group scale ``s`` and offset ``z`` with
integer codes ``K in {0, ..., 2^bits - 1}`` and dequantised value ``s * (K - z)``; ``s`` and ``z`` have shape
``(..., out, in // group_size)``.
"""
from dataclasses import dataclass, field
import math

import torch

SCHEMES = ("sym_signed", "sym", "midrise", "asym")


@dataclass
class GridSpec:
    """The grid the shaped weights are pulled toward -- choose the one your quantizer will use.

    scheme
      ``sym_signed``  symmetric levels s*{-2^(b-1), ..., 2^(b-1)-1} with a SIGNED per-group scale: a negative clip ratio
                      gives the mirror image (the default; GSQ's 2-bit grid s*{-2,-1,0,1} with signed s)
      ``sym``         standard signed integer grid s*{-2^(b-1), ..., 2^(b-1)-1} (e.g. GPTQ / AutoRound ``sym=True``)
      ``midrise``     symmetric grid without zero, s*{-(2^b-1)/2, ..., (2^b-1)/2}
      ``asym``        min-max affine grid with an integer zero point per group (e.g. ``sym=False`` quantizers)
    group_size        input columns per scale; ``-1`` = one scale per output row (per-channel)
    clip_grid         signed clip ratios searched per group at initialisation (diag(H)-weighted rounding error).  |c| = 1
                      is the smallest grid covering the group's range, |c| < 1 clips outliers, |c| > 1 coarsens the grid;
                      c < 0 flips the grid (negative scale).  Default -1.50 .. -0.20 and 0.20 .. 1.50 in steps of 0.05.
                      Negative ratios only change the grid for ``sym_signed``; the other schemes use |c|.
    """
    bits: int = 2
    group_size: int = 128
    scheme: str = "sym_signed"
    clip_grid: tuple = field(default_factory=lambda: tuple(round(sg * (0.20 + 0.05 * i), 2) for sg in (-1, 1)
                                                          for i in range(27)))   # +-0.20 .. +-1.50

    def __post_init__(self):
        assert self.scheme in SCHEMES, f"scheme must be one of {SCHEMES}"
        assert self.bits >= 1

    @property
    def qmax(self):
        return (1 << self.bits) - 1

    def groups(self, n_in):
        g = n_in if self.group_size in (-1, 0) else self.group_size
        assert n_in % g == 0, f"input dim {n_in} not divisible by group size {g}"
        return g


def _grouped(W, g):
    return W.reshape(*W.shape[:-1], W.shape[-1] // g, g)


def _expand(t, g):
    return t.repeat_interleave(g, dim=-1)


def rtn(W, s, z, qmax):
    """round-to-nearest on the grid: integer codes K and the dequantised weights."""
    g = W.shape[-1] // s.shape[-1]
    sf, zf = _expand(s, g).clamp_min(1e-8), _expand(z, g)
    K = (W / sf + zf).round().clamp(0, qmax)
    return K, (K - zf) * sf


@torch.no_grad()
def init_grid(W, h, spec: GridSpec):
    """Initial (s, z) for weights ``W`` (..., out, in) with importance ``h`` (..., in): for every group, the signed clip
    ratio in ``spec.clip_grid`` with the lowest diag(H)-weighted RTN error.

    Internal form: s > 0 always.  For ``sym_signed`` a negative ratio (scale -s on the zero point 2^(b-1)) is stored as
    the equivalent mirrored grid, scale s on the zero point 2^(b-1) - 1; ``to_signed`` converts to the signed form."""
    W = W.float(); qmax = spec.qmax; g = spec.groups(W.shape[-1])
    Wg = _grouped(W, g)                                              # (..., out, ng, g)
    hg = _grouped(h.float(), g).unsqueeze(-3)                        # (..., 1, ng, g)
    mn, mx = Wg.amin(-1), Wg.amax(-1)
    if spec.scheme in ("sym_signed", "sym"):
        def cover(zz):                                               # smallest s whose levels s*(0..qmax - zz) cover [mn, mx]
            neg = mn.neg().relu() / zz if zz > 0 else torch.zeros_like(mn)
            pos = mx.relu() / (qmax - zz) if qmax > zz else torch.zeros_like(mx)
            return torch.maximum(neg, pos)
        zhi = float(1 << (spec.bits - 1))                            # levels s*{-zhi, ..., qmax - zhi}
        cand = {1: (zhi, cover(zhi))}
        if spec.scheme == "sym_signed":                              # c < 0: mirror image s*{-(zhi-1), ..., zhi}
            cand[-1] = (zhi - 1, cover(zhi - 1))
    elif spec.scheme == "midrise":
        cand = {1: (qmax / 2.0, Wg.abs().amax(-1) / (qmax / 2.0))}
    else:                                                            # asym: min-max, integer zero point
        cand = {1: (None, (mx - mn) / qmax)}
    best_e = best_s = best_z = None
    ratios = {(1 if c > 0 else -1, abs(c)) for c in spec.clip_grid if c != 0}
    if spec.scheme != "sym_signed":                                  # the sign only matters for sym_signed
        ratios = {(1, a) for _, a in ratios}
    ratios = sorted(ratios, key=lambda t: (t[1], -t[0]))             # by |c|, positive orientation first (ties keep it)
    for sg, c in ratios:
        if sg in cand:
            z0, s1 = cand[sg]
            s = (c * s1).clamp_min(1e-8)
            if z0 is None:
                z = (-(c * mn + (1 - c) * (mn + mx) / 2) / s).round().clamp(0, qmax)
            else:
                z = torch.full_like(s, z0)
            K = (Wg / s.unsqueeze(-1) + z.unsqueeze(-1)).round().clamp(0, qmax)
            e = (hg * (Wg - (K - z.unsqueeze(-1)) * s.unsqueeze(-1)).pow(2)).sum(-1)
            if best_e is None:
                best_e, best_s, best_z = e, s, z
            else:
                m = e < best_e
                best_e, best_s, best_z = torch.where(m, e, best_e), torch.where(m, s, best_s), torch.where(m, z, best_z)
    return best_s, best_z


def to_signed(s, z, spec: GridSpec, K=None):
    """Internal (s > 0, z) -> the exported form.  For ``sym_signed``: every group on the zero point 2^(b-1) with a
    signed scale (mirrored groups get -s and codes qmax - K); other schemes are returned unchanged."""
    if spec.scheme != "sym_signed":
        return s, z, K
    zhi = float(1 << (spec.bits - 1))
    flip = z != zhi
    s2 = torch.where(flip, -s, s); z2 = torch.full_like(z, zhi)
    if K is not None:
        g = K.shape[-1] // s.shape[-1]
        K = torch.where(_expand(flip, g), spec.qmax - K, K)
    return s2, z2, K


def sin_err(W, s, z, qmax):
    """Smooth surrogate of the rounding error in weight units: (s/pi) sin(pi v) inside the grid, plus the exact
    clipping error s (v - clamp(v)) outside it; v = W / s + z.  Zero exactly on the grid points."""
    g = W.shape[-1] // s.shape[-1]
    sf, zf = _expand(s, g).clamp_min(1e-8), _expand(z, g)
    v = W / sf + zf
    vc = v.clamp(0, qmax)
    return (sf / math.pi) * torch.sin(math.pi * vc) + sf * (v - vc)


def grid_penalty(W, s, z, h, qmax):
    """diag(H)-weighted relative grid misalignment  sum_i h_i e_i^2 / sum_i h_i W_i^2  (denominator detached, so the
    penalty cannot be lowered by inflating the weights).  ``h`` (..., in) is normalised to mean 1 per matrix."""
    e = sin_err(W, s, z, qmax)
    hh = h.unsqueeze(-2)
    return (hh * e.pow(2)).sum() / (hh * W.pow(2)).sum().detach().clamp_min(1e-12)
