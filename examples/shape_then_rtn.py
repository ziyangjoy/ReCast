# Copyright 2026 The ReCast Authors. Licensed under the Apache License, Version 2.0.
"""Shape a model for W2 g128, round each layer to its shaped grid as it goes, and compare WikiText-2 perplexity with plain
RTN on the original weights.

    python examples/shape_then_rtn.py --model Qwen/Qwen3-0.6B-Base
"""
import argparse
import copy

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from recastq import GridSpec, ShapeConfig, shape_model, calibration_windows, rtn_quantize_fn, init_grid, rtn
from recastq.hf import decoder_layers, shaped_weight_names


@torch.no_grad()
def wikitext_ppl(model, tok, seqlen=2048, device="cuda"):
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids
    model.to(device)
    nll, n = 0.0, 0
    for i in range(ids.shape[1] // seqlen):
        x = ids[:, i * seqlen:(i + 1) * seqlen].to(device)
        nll += float(model(x, labels=x).loss) * seqlen; n += seqlen
    model.to("cpu")
    return float(torch.exp(torch.tensor(nll / n)))


@torch.no_grad()
def plain_rtn(model, spec):
    """RTN on the original weights (unit importance for the clip pick)."""
    for layer in decoder_layers(model):
        params = dict(layer.named_parameters())
        for n in shaped_weight_names(layer, spec):
            W = params[n].float()
            s, z = init_grid(W, torch.ones(W.shape[:-2] + (W.shape[-1],)), spec)
            params[n].copy_(rtn(W, s, z, spec.qmax)[1].to(params[n].dtype))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base"); ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group", type=int, default=128); ap.add_argument("--scheme", default="sym")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cpu")
    spec = GridSpec(bits=a.bits, group_size=a.group, scheme=a.scheme)

    base = copy.deepcopy(model); plain_rtn(base, spec)
    print(f"RTN W{a.bits} g{a.group}: wikitext-2 ppl {wikitext_ppl(base, tok):.2f}"); del base

    ids = calibration_windows(tok, "wikitext2", 128, 2048, 16)
    shape_model(model, ids, spec, ShapeConfig(), quantize_fn=rtn_quantize_fn(spec))
    print(f"ReCast + RTN W{a.bits} g{a.group}: wikitext-2 ppl {wikitext_ppl(model, tok):.2f}")


if __name__ == "__main__":
    main()
