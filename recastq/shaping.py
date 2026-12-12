# Copyright 2026 The ReCast Authors. Licensed under the Apache License, Version 2.0.
"""Weight shaping of one transformer block.

Shaping moves the block's weights toward a quantization grid while keeping the block's output matched to the original
(teacher) output.  It is a pre-processing step: afterwards, quantize the shaped weights with any quantizer (RTN, GPTQ,
AWQ, AutoRound, llama.cpp, ...), ideally on the grid given by the same ``GridSpec``.

Objective, per optimisation step on a random calibration micro-batch:

    L = tok_rel(block(x; W), y_teacher) + lam * (t / T) * mean_k P_k(W_k, s_k)

* ``tok_rel``: per-token relative output error, mean_t ||y_t - y*_t||^2 / ||y*_t||^2 (every token weighs the same, so a
  few massive-activation tokens cannot dominate);
* ``P_k``: diag(H)-weighted sin surrogate of the rounding + clipping error of weight k on its grid (``grid.grid_penalty``),
  with the weight lambda ramped linearly from 0 to ``lam`` over the ``T`` steps;
* trainable: the weights (fp32 master copies; the block runs in its own dtype) and the per-group scales ``s`` (which
  receive gradient only from the penalty); the zero points are fixed at their initial values.

Prefix rescaling (optional, ``prefix=``): the input x is not a fixed tensor but the output of the already QUANTIZED
preceding blocks (the prefix window), run from the quantized stream entering the window.  Their integer codes stay
frozen and their scales are trained jointly with the current block, s = s0 * exp(ds), so the prefix can absorb part of
the error the current block cannot.
"""
from dataclasses import dataclass
import math
import time

import torch
from torch.func import functional_call

from .grid import GridSpec, init_grid, grid_penalty


@dataclass
class ShapeConfig:
    steps: int = 1000          # optimisation steps per block (~16 passes over 128 windows at 2 windows per step)
    lr_w: float = 2e-5         # Adam learning rate of the weights
    lr_s: float = 2e-5         # Adam learning rate of the scales
    lam: float = 1.0           # final weight of the grid penalty (linear ramp from 0)
    seed: int = 0
    log_every: int = 250       # 0 = silent
    prefix_window: int = 2     # preceding quantized blocks whose scales are rescaled jointly (0 = off)
    lr_prefix: float = 2e-5    # Adam learning rate of the prefix log-scale deltas


def tok_rel(y, yt):
    """mean over tokens of ||y_t - yt_t||^2 / ||yt_t||^2 (fp32)."""
    d = (y.float() - yt.float()).pow(2).sum(-1)
    n = yt.float().pow(2).sum(-1).clamp_min(1e-8)
    return (d / n).mean()


def _out(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def block_error(block, xs, kws, ys, idx, device, overrides=None, inp=None):
    """mean tok_rel of the block over the micro-batches ``idx`` (``inp(i)``: the block input, default ``xs[i]``)."""
    tot = 0.0
    with torch.no_grad():
        for i in idx:
            a, k = _to(kws[i], device)
            x = inp(i) if inp is not None else xs[i].to(device)
            y = _out(functional_call(block, overrides or {}, (x, *a), k))
            tot += float(tok_rel(y, ys[i].to(device)))
    return tot / max(1, len(idx))


def _to(o, device):
    if isinstance(o, torch.Tensor):
        return o.to(device, non_blocking=True)
    if isinstance(o, (tuple, list)):
        return type(o)(_to(v, device) for v in o)
    if isinstance(o, dict):
        return {k: _to(v, device) for k, v in o.items()}
    return o


def shape_block(block, names, xs, kws, ys, h, spec: GridSpec, cfg: ShapeConfig, train_idx, holdout_idx=(), log=print,
                prefix=None):
    """Shape the weights ``names`` (parameter paths inside ``block``, each (..., out, in)) in place.

    xs, kws, ys: per micro-batch block inputs, (extra positional args, kwargs) of the block forward, and teacher outputs
                 (any device; moved to the block's device per step).
    h: name -> importance (..., in), e.g. the mean squared input activation per input column (``diag(H)``).
    prefix: optional ``(params, forward)``: ``forward(i)`` returns the block input of micro-batch i computed through the
            quantized prefix (differentiable in ``params``, the prefix log-scale deltas, trained at ``cfg.lr_prefix``).
    Returns {name: (s, z)} -- the grid the shaped weights are aligned to (scales are the trained ones).
    """
    dev = next(block.parameters()).device
    params = dict(block.named_parameters())
    W, S, Z, H = {}, {}, {}, {}
    for n in names:
        p = params[n]
        W[n] = torch.nn.Parameter(p.detach().float().clone())
        hn = h[n].float().to(dev).clamp_min(1e-12)
        H[n] = hn / hn.mean(-1, keepdim=True)
        s0, z0 = init_grid(W[n].data, H[n], spec)
        S[n] = torch.nn.Parameter(s0); Z[n] = z0
    groups = [{"params": list(S.values()), "lr": cfg.lr_s}, {"params": list(W.values()), "lr": cfg.lr_w}]
    if prefix is not None:
        groups.append({"params": list(prefix[0]), "lr": cfg.lr_prefix})
    opt = torch.optim.Adam(groups)
    inp = prefix[1] if prefix is not None else (lambda i: xs[i].to(dev))
    gen = torch.Generator().manual_seed(cfg.seed)
    dtype = {n: params[n].dtype for n in names}
    t0 = time.time()
    e0 = block_error(block, xs, kws, ys, holdout_idx, dev, inp=inp) if holdout_idx and cfg.log_every else None
    for it in range(1, cfg.steps + 1):
        i = train_idx[int(torch.randint(len(train_idx), (1,), generator=gen))]
        over = {n: W[n].to(dtype[n]) for n in names}
        a, k = _to(kws[i], dev)
        y = _out(functional_call(block, over, (inp(i), *a), k))
        out_loss = tok_rel(y, ys[i].to(dev))
        pen = sum(grid_penalty(W[n], S[n], Z[n], H[n], spec.qmax) for n in names) / len(names)
        loss = out_loss + cfg.lam * (it / cfg.steps) * pen
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if cfg.log_every and (it == 1 or it % cfg.log_every == 0):
            log(f"    step {it:5d}  output {out_loss.item():.3e}  grid penalty {pen.item():.4f}  ({time.time() - t0:.0f}s)")
    with torch.no_grad():
        for n in names:
            params[n].data.copy_(W[n].data.to(dtype[n]))
    if holdout_idx and cfg.log_every:
        log(f"    held-out output error: original {e0:.3e} -> shaped {block_error(block, xs, kws, ys, holdout_idx, dev, inp=inp):.3e}")
    return {n: (S[n].detach().clamp_min(1e-8), Z[n]) for n in names}
