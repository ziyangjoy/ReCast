# Copyright 2026 The ReCast Authors. Licensed under the Apache License, Version 2.0.
"""Command line:  python -m recastq.cli --model <hf id or dir> --out <dir> [--bits 2 --group 128 --scheme sym_signed]

Shapes the model block by block and, by default, quantizes each block right after shaping with GPTQ at the shaped
scales, kept fixed (``--quantize gptq``, the ReCast recipe), so later blocks are shaped on the quantized stream.  The
saved checkpoint then holds the dequantised weights (fake quantization) plus the grids.  ``--quantize rtn`` rounds to
nearest on the shaped grid instead; ``--quantize none`` saves the shaped, unquantized model for an external quantizer.
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import GridSpec, ShapeConfig, shape_model, calibration_windows, rtn_quantize_fn, gptq_quantize_fn, save_shaped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=2); ap.add_argument("--group", type=int, default=128, help="-1 = per channel")
    ap.add_argument("--scheme", default="sym_signed", choices=["sym_signed", "sym", "midrise", "asym"])
    ap.add_argument("--calib", default="wikitext2", help="wikitext2 | c4 | <text file> | <ids.pt>")
    ap.add_argument("--nsamples", type=int, default=128); ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--holdout", type=int, default=16); ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--lr_w", type=float, default=2e-5)
    ap.add_argument("--lr_s", type=float, default=2e-5); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--prefix_window", type=int, default=2, help="preceding quantized blocks rescaled jointly (0 = off)")
    ap.add_argument("--lr_prefix", type=float, default=2e-5)
    ap.add_argument("--include", default=None, help="regex on module paths to shape (default: all linear layers)")
    ap.add_argument("--exclude", default=r"lm_head")
    ap.add_argument("--quantize", default="gptq", choices=["gptq", "rtn", "none"],
                    help="quantize each block after shaping at the fixed shaped grid (default gptq = the ReCast recipe)")
    ap.add_argument("--rtn", action="store_true", help="same as --quantize rtn")
    ap.add_argument("--dtype", default="auto"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.rtn:
        a.quantize = "rtn"

    tok = AutoTokenizer.from_pretrained(a.model)
    dtype = "auto" if a.dtype == "auto" else getattr(torch, a.dtype)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, device_map="cpu")
    spec = GridSpec(bits=a.bits, group_size=a.group, scheme=a.scheme)
    cfg = ShapeConfig(steps=a.steps, lr_w=a.lr_w, lr_s=a.lr_s, lam=a.lam, seed=a.seed,
                      prefix_window=a.prefix_window, lr_prefix=a.lr_prefix)
    ids = calibration_windows(tok, a.calib, a.nsamples, a.seqlen, a.holdout, a.seed)
    grids = shape_model(model, ids, spec, cfg, n_holdout=a.holdout, micro_batch=a.micro_batch, include=a.include,
                        exclude=a.exclude, quantize_fn={"gptq": gptq_quantize_fn(spec), "rtn": rtn_quantize_fn(spec),
                                                         "none": None}[a.quantize])
    save_shaped(model, tok, grids, a.out, spec, cfg, extra={"model": a.model, "calib": a.calib, "nsamples": a.nsamples,
                                                            "seqlen": a.seqlen, "quantize": a.quantize})
    print(f"[recast] saved to {a.out}")


if __name__ == "__main__":
    main()
