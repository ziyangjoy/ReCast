# Copyright 2026 The ReCast Authors. Licensed under the Apache License, Version 2.0.
import math

import torch

from recastq import GridSpec, ShapeConfig, init_grid, sin_err, grid_penalty, rtn, shape_model


def test_sin_err_zero_on_grid():
    torch.manual_seed(0)
    s = torch.rand(4, 2) + 0.1; z = torch.full_like(s, 2.0)
    K = torch.randint(0, 4, (4, 32)).float()
    W = (K - 2.0) * s.repeat_interleave(16, -1)
    assert sin_err(W, s, z, 3).abs().max() < 1e-5
    K2, Wq = rtn(W, s, z, 3)
    assert torch.equal(K2, K) and torch.allclose(Wq, W)


def test_clipping_term():
    s = torch.ones(1, 1); z = torch.full_like(s, 2.0)
    W = torch.full((1, 16), 3.0)                                   # v = 5, grid top at 3 -> clip error 2 * s
    assert torch.allclose(sin_err(W, s, z, 3), torch.full((1, 16), 2.0), atol=1e-6)


def _research_pick(Wt, h, g, cs, qmax=3, zhi=2.0, zlo=1.0):
    """the research implementation's signed-symmetric per-group pick, on W^T (in, out) with groups down the rows"""
    Wg = Wt.reshape(-1, g, Wt.shape[1]); hp = h.reshape(-1, g, 1)
    mn, mx = Wg.amin(1), Wg.amax(1)
    s1 = torch.maximum(mn.neg().relu() / zhi, mx.relu() / (qmax - zhi)); s1b = torch.maximum(mn.neg().relu() / zlo, mx.relu() / (qmax - zlo))
    best = None
    for c in cs:
        for z0, sb in ((zhi, s1), (zlo, s1b)):
            s = (c * sb).clamp_min(1e-8)
            e = (hp * (Wg - ((Wg / s.unsqueeze(1) + z0).round().clamp(0, qmax) - z0) * s.unsqueeze(1)).pow(2)).sum(1)
            zz = torch.full_like(s, z0)
            if best is None:
                best = [e, s, zz]
            else:
                m = e < best[0]; best = [torch.where(m, e, best[0]), torch.where(m, s, best[1]), torch.where(m, zz, best[2])]
    return best[1], best[2]                                        # (in/g, out)


def test_init_matches_research_pick():
    torch.manual_seed(0)
    W = torch.randn(48, 256); h = torch.rand(256) + 0.01
    spec = GridSpec(bits=2, group_size=64, scheme="sym_signed")
    s, z = init_grid(W, h, spec)
    sr, zr = _research_pick(W.t(), h, 64, spec.clip_grid)
    assert torch.allclose(s, sr.t()) and torch.equal(z, zr.t())


def test_shape_tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    model = LlamaForCausalLM(cfg).float()
    ids = torch.randint(0, 128, (12, 32))
    spec = GridSpec(bits=2, group_size=32)
    before = {n: p.clone() for n, p in model.named_parameters()}
    logs = []
    grids = shape_model(model, ids, spec, ShapeConfig(steps=60, lr_w=1e-3, lr_s=1e-3, log_every=20), n_holdout=4,
                        micro_batch=2, device="cpu", log=logs.append)
    assert len(grids) == 2 * 7                                       # q k v o gate up down per layer
    pens = [float(l.split("grid penalty ")[1].split()[0]) for l in logs if "grid penalty" in l]
    assert pens[-1] < pens[0], pens                                  # weights move toward the grid
    changed = [n for n, p in model.named_parameters() if not torch.equal(p, before[n])]
    assert all(".weight" in n and "norm" not in n for n in changed) and len(changed) == 14


def test_gptq_quantize_fn_fixed_grid():
    """The recipe's quantizer step: every shaped weight ends on its shaped grid (scales unchanged), and GPTQ's block
    output error is no larger than RTN's on the same shaped grid."""
    import copy
    from transformers import LlamaConfig, LlamaForCausalLM
    from recastq import gptq_quantize_fn, rtn_quantize_fn
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    base = LlamaForCausalLM(cfg).float()
    ids = torch.randint(0, 128, (12, 32))
    spec = GridSpec(bits=2, group_size=32)
    sc = ShapeConfig(steps=20, lr_w=1e-3, lr_s=1e-3, log_every=20)
    outs = {}
    for name, qf in (("gptq", gptq_quantize_fn(spec, log=lambda *_: None)), ("rtn", rtn_quantize_fn(spec))):
        m = copy.deepcopy(base)
        grids = shape_model(m, ids, spec, sc, n_holdout=4, micro_batch=2, device="cpu", quantize_fn=qf, log=lambda *_: None)
        params = dict(m.named_parameters())
        for n, (s, z) in grids.items():
            K, Wq = rtn(params[n].float(), s, z, spec.qmax)          # already on the grid: re-rounding is exact
            assert torch.allclose(Wq, params[n].float(), atol=1e-6), n
        with torch.no_grad():
            outs[name] = m(ids[:8]).logits
    with torch.no_grad():
        ref = base(ids[:8]).logits
    e = {k: float((v - ref).pow(2).mean()) for k, v in outs.items()}
    assert e["gptq"] <= e["rtn"] * 1.05, e


def test_signed_clip_ratios():
    """The default clip grid has negative ratios; for sym_signed the picked grids use both signs, and the signed export
    (negative scale, zero point 2^(b-1), codes qmax - K) dequantises to exactly the same weights."""
    from recastq import to_signed
    torch.manual_seed(0)
    spec = GridSpec(bits=2, group_size=32, scheme="sym_signed")
    assert min(spec.clip_grid) == -1.5 and max(spec.clip_grid) == 1.5
    W = torch.randn(16, 128) * 0.02
    s, z = init_grid(W, torch.ones(128), spec)
    K, Wq = rtn(W, s, z, spec.qmax)
    s2, z2, K2 = to_signed(s, z, spec, K)
    assert (s2 < 0).any() and (s2 > 0).any() and torch.all(z2 == 2)
    g = 32
    Wq2 = s2.repeat_interleave(g, -1) * (K2 - z2.repeat_interleave(g, -1))
    assert torch.allclose(Wq, Wq2, atol=1e-7)
    only_pos = GridSpec(bits=2, group_size=32, scheme="sym_signed", clip_grid=tuple(c for c in spec.clip_grid if c > 0))
    s3, z3 = init_grid(W, torch.ones(128), only_pos)
    assert torch.all(z3 == 2)                                        # no negative ratios -> no flipped groups


def test_prefix_rescaling():
    """With a quantizer, earlier layers' scales are rescaled while their codes stay fixed, and the returned grids
    describe the final weights exactly."""
    import copy
    from transformers import LlamaConfig, LlamaForCausalLM
    from recastq import gptq_quantize_fn
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    m = LlamaForCausalLM(cfg).float()
    ids = torch.randint(0, 128, (12, 32))
    spec = GridSpec(bits=2, group_size=32)
    logs = []
    sc = ShapeConfig(steps=30, lr_w=1e-3, lr_s=1e-3, log_every=30, prefix_window=2, lr_prefix=1e-2)
    snap = {}
    qf = gptq_quantize_fn(spec, log=lambda *_: None)
    def qf_snap(layer, grids, run):
        qf(layer, grids, run)
        snap.update({id(layer): {n: (K.clone(), s.clone()) for n, (K, s, z) in layer._recast_codes.items()}})
    qf_snap.needs_inputs = True
    grids = shape_model(m, ids, spec, sc, n_holdout=4, micro_batch=2, device="cpu", quantize_fn=qf_snap, log=logs.append)
    assert any("rescaling" in l for l in logs), logs
    params = dict(m.named_parameters())
    for n, (s, z) in grids.items():
        assert torch.allclose(rtn(params[n].float(), s, z, spec.qmax)[1], params[n].float(), atol=1e-6), n
    lay0 = m.model.layers[0]
    moved = 0
    for n, (K, s, z) in lay0._recast_codes.items():
        K0, s0 = snap[id(lay0)][n]
        assert torch.equal(K.to(torch.uint8), K0.to(torch.uint8)), n      # codes frozen
        moved += int(not torch.allclose(s, s0))
    assert moved > 0                                                 # scales were rescaled
