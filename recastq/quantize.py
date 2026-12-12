# Copyright 2026 The ReCast Authors. Licensed under the Apache License, Version 2.0.
"""GPTQ on a FIXED grid: the quantizer step of the ReCast recipe.

After a block is shaped, each of its linear weights is quantized by one GPTQ pass at the shaped per-group scales and zero
points, which are kept fixed (no min/max refit, no scale refinement afterwards).  Layers are quantized in forward order;
the input Gram of each layer is taken on the student (quantized) stream with the earlier layers of the block already
quantized.
"""
import torch

from .grid import GridSpec, _expand


@torch.no_grad()
def gptq_fixed_grid(W, H, s, z, qmax, percdamp=0.01, block_size=128):
    """GPTQ with fixed grid.  W (out, in), H (in, in) input Gram, s / z (out, in // group).  Returns integer codes K
    and dequantised weights, both (out, in).  Columns are processed in natural order."""
    W = W.float(); out_f, n = W.shape
    g = n // s.shape[-1]
    sf, zf = _expand(s.float(), g), _expand(z.float(), g)             # (out, in)
    sf = torch.where(sf.abs() < 1e-8, torch.full_like(sf, 1e-8), sf)
    Hw = H.float().clone()
    idx = torch.arange(n, device=W.device)
    mean_d = Hw.diagonal().mean().clamp(min=1e-12)
    Hw[idx, idx] += percdamp * mean_d
    L = None
    for boost in (1.0, 10.0, 100.0, 1000.0):                         # non-PD H: retry with more damping
        try:
            L = torch.linalg.cholesky(Hw); break
        except torch.linalg.LinAlgError:
            Hw[idx, idx] += boost * percdamp * mean_d
    if L is None:
        L = torch.linalg.cholesky(Hw)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    U = W.t().contiguous()                                           # (in, out): one row per input column
    S, Z = sf.t(), zf.t()
    K = torch.zeros_like(U); Q = torch.zeros_like(U)
    for b0 in range(0, n, block_size):
        b1 = min(b0 + block_size, n)
        Ub = U[b0:b1].clone(); Eb = torch.zeros_like(Ub); Hb = Hinv[b0:b1, b0:b1]
        for j in range(b1 - b0):
            i = b0 + j
            k = (Ub[j] / S[i] + Z[i]).round().clamp(0, qmax)
            q = S[i] * (k - Z[i])
            K[i], Q[i] = k, q
            e = (Ub[j] - q) / Hb[j, j]
            Eb[j] = e
            Ub[j + 1:] -= Hb[j, j + 1:].unsqueeze(-1) * e.unsqueeze(0)
        if b1 < n:
            U[b1:] -= Hinv[b0:b1, b1:].t() @ Eb
    return K.t().contiguous(), Q.t().contiguous()


def gptq_quantize_fn(spec: GridSpec, percdamp=0.01, block_size=128, log=print):
    """A ``quantize_fn`` for ``shape_model`` implementing the ReCast recipe: one GPTQ pass per linear weight at the
    shaped (s, z), kept fixed, in forward order on the quantized stream.  Writes the dequantised weights back (fake
    quantization) and attaches ``layer._recast_codes = {name: (K uint8, s, z)}``."""
    def fn(layer, grids, run):
        params = dict(layer.named_parameters()); mods = dict(layer.named_modules())
        codes = {}
        for n, (s, z) in grids.items():
            p = params[n]
            mod = mods[n.rsplit(".", 1)[0]]
            acc = {"H": None, "n": 0}

            def hook(m, args):
                x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                acc["H"] = x.t() @ x if acc["H"] is None else acc["H"].addmm_(x.t(), x)
                acc["n"] += x.shape[0]
            h = mod.register_forward_pre_hook(hook)
            run()                                                # student stream, earlier layers already quantized
            h.remove()
            K, Wq = gptq_fixed_grid(p.data, acc["H"] / max(acc["n"], 1), s.to(p.device), z.to(p.device),
                                    spec.qmax, percdamp, block_size)
            with torch.no_grad():
                p.data.copy_(Wq.to(p.dtype))
            codes[n] = (K.to(torch.uint8).cpu(), s.cpu(), z.cpu())
        layer._recast_codes = codes
    fn.needs_inputs = True
    return fn
