# Copyright 2026 The ReCast Authors. Licensed under the Apache License, Version 2.0.
"""Calibration data, saving shaped models, and a reference RTN quantizer."""
import dataclasses
import json
import os
import random

import torch
from safetensors.torch import save_file

from .grid import GridSpec, rtn, to_signed


def calibration_windows(tokenizer, source="wikitext2", n=128, seqlen=2048, n_holdout=16, seed=0):
    """``n`` random training windows of ``seqlen`` tokens followed by ``n_holdout`` held-out windows, as (n + n_holdout, seqlen).

    source: ``wikitext2`` (train split; held-out windows from the validation split), ``c4`` (en, first shard), or a path to
    a text file / a ``.pt`` tensor of token ids (N, T) (then the last ``n_holdout`` rows are the held-out ones)."""
    if source.endswith(".pt"):
        ids = torch.load(source).long()
        assert ids.shape[0] >= n + n_holdout and ids.shape[1] >= seqlen
        return torch.cat([ids[:n], ids[ids.shape[0] - n_holdout:]])[:, :seqlen] if n_holdout else ids[:n, :seqlen]
    from datasets import load_dataset
    if source == "wikitext2":
        tr = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
        va = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    elif source == "c4":
        d = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz",
                                                    "validation": "en/c4-validation.00000-of-00008.json.gz"})
        tr = "\n\n".join(d["train"]["text"][:20000]); va = "\n\n".join(d["validation"]["text"][:2000])
    elif os.path.isfile(source):
        txt = open(source).read(); cut = int(0.95 * len(txt)); tr, va = txt[:cut], txt[cut:]
    else:
        raise ValueError(f"unknown calibration source {source}")
    enc = tokenizer(tr, return_tensors="pt").input_ids[0]                # the GPTQ / MagR sampler
    rng = random.Random(seed)
    starts = [rng.randint(0, enc.numel() - seqlen - 1) for _ in range(n)]
    out = [enc[s:s + seqlen] for s in starts]
    if n_holdout:
        ev = tokenizer(va, return_tensors="pt").input_ids[0]
        out += [ev[i * seqlen:(i + 1) * seqlen] for i in range(n_holdout)]
    return torch.stack(out).long()


def rtn_quantize_fn(spec: GridSpec):
    """A ``quantize_fn`` for ``shape_model``: round-to-nearest on the shaped grid, written back as dequantised weights
    (fake quantization -- for evaluation, or as the simplest quantizer).  Codes and scales are attached to the layer as
    ``_recast_codes`` for export."""
    def fn(layer, grids):
        params = dict(layer.named_parameters())
        codes = {}
        with torch.no_grad():
            for n, (s, z) in grids.items():
                K, Wq = rtn(params[n].float(), s, z, spec.qmax)
                params[n].data.copy_(Wq.to(params[n].dtype)); codes[n] = (K.to(torch.uint8).cpu(), s.cpu(), z.cpu())
        layer._recast_codes = codes
    return fn


def save_shaped(model, tokenizer, grids, out_dir, spec: GridSpec, cfg=None, extra=None):
    """Save the shaped model (a normal HF checkpoint) plus ``recast_grids.safetensors`` and ``recast.json`` (grid +
    shaping settings).  Per weight: scales ``.s`` and zero points ``.z``, shape (..., out, in // group), and, if the
    model was quantized inside ReCast, the integer codes ``.codes`` (uint8, (..., out, in)); dequantised weight =
    s * (codes - z).  For ``sym_signed`` the scales are SIGNED (zero point 2^(b-1) everywhere)."""
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    flat = {}
    for n, (s, z) in grids.items():
        s2, z2, _ = to_signed(s.float().cpu(), z.float().cpu(), spec)
        flat[f"{n}.s"] = s2.contiguous(); flat[f"{n}.z"] = z2.contiguous()
    for mname, mod in model.named_modules():
        for n, (K, s, z) in getattr(mod, "_recast_codes", {}).items():
            s2, z2, K2 = to_signed(s.float().cpu(), z.float().cpu(), spec, K.cpu())
            key = f"{mname}.{n}" if mname else n
            flat[f"{key}.s"] = s2.contiguous(); flat[f"{key}.z"] = z2.contiguous()
            flat[f"{key}.codes"] = K2.to(torch.uint8).contiguous()
    save_file(flat, os.path.join(out_dir, "recast_grids.safetensors"))
    meta = {"grid": dataclasses.asdict(spec), "shaping": dataclasses.asdict(cfg) if cfg else None, **(extra or {})}
    json.dump(meta, open(os.path.join(out_dir, "recast.json"), "w"), indent=1)
