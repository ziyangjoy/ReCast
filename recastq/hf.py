# Copyright 2026 The ReCast Authors. Licensed under the Apache License, Version 2.0.
"""Shape a Hugging Face decoder model block by block.

For every decoder layer, in order:
  1. teacher targets: the ORIGINAL layer applied to the teacher stream (the original model's hidden states);
  2. importance h (mean squared input activation per input column) of every shaped weight, from the student stream;
  3. shaping (``shaping.shape_block``) of the selected weights against the teacher targets;
  4. optional ``quantize_fn(layer, grids)``: quantize the layer now, at the shaped grids, so later layers are shaped on the
     quantized stream (the ReCast recipe uses ``gptq_quantize_fn``: GPTQ with the shaped scales fixed; without a
     quantize_fn the student stream carries the shaped, unquantized layers).  A quantize_fn with ``needs_inputs = True``
     is called as ``quantize_fn(layer, grids, run)``, ``run()`` forwarding the training micro-batches of the student
     stream through the layer (for capturing layer inputs with hooks);
  5. advance both streams.
With a quantizer and ``cfg.prefix_window = W > 0`` (the recipe; W = 2), step 3 also rescales the preceding W quantized
blocks: their codes stay frozen and their scales train jointly with the current block's shaping, on the quantized
stream entering the window; afterwards the new scales are written back and the stream is recomputed through the window
before step 4.
Hidden-state streams are kept in host memory and moved to the GPU one micro-batch at a time.
"""
import re
import time

import torch

import torch.utils.checkpoint as _ckpt
from torch.func import functional_call

from .grid import GridSpec, _expand
from .shaping import ShapeConfig, shape_block, _to, _out

DEFAULT_EXCLUDE = r"lm_head"


def decoder_layers(model):
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers", "transformer.h", "model.decoder.layers"):
        m = model
        try:
            for a in path.split("."):
                m = getattr(m, a)
            return m
        except AttributeError:
            continue
    raise ValueError("could not find the decoder layers; pass them explicitly")


def shaped_weight_names(layer, spec: GridSpec, include=None, exclude=DEFAULT_EXCLUDE):
    """Parameter names of ``layer`` to shape: every nn.Linear weight whose input dim is divisible by the group size,
    filtered by the ``include`` / ``exclude`` regexes (matched on the module path)."""
    names = []
    for mname, mod in layer.named_modules():
        cands = []
        if isinstance(mod, torch.nn.Linear):
            cands = [("weight", mod.weight)]
        for pn, p in cands:
            if exclude and re.search(exclude, mname):
                continue
            if include and not re.search(include, mname):
                continue
            g = p.shape[-1] if spec.group_size in (-1, 0) else spec.group_size
            if p.shape[-1] % g:
                print(f"[recast] skipping {mname}.{pn}: input dim {p.shape[-1]} not divisible by group size {g}")
                continue
            names.append(f"{mname}.{pn}" if mname else pn)
    return names


class _Importance:
    """accumulates h = mean over tokens of x^2 per input column for the shaped weights of one layer."""

    def __init__(self, layer, names):
        self.acc, self.cnt, self.handles = {}, {}, []
        mods = dict(layer.named_modules())
        for n in names:
            mname = n.rsplit(".", 1)[0] if "." in n else ""
            self.handles.append(mods[mname].register_forward_pre_hook(self._linear_hook(n)))

    def _add(self, n, e, c):
        self.acc[n] = e if n not in self.acc else self.acc[n] + e
        self.cnt[n] = c if n not in self.cnt else self.cnt[n] + c

    def _linear_hook(self, n):
        def hook(mod, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            self._add(n, x.pow(2).sum(0), x.shape[0])
        return hook

    def result(self):
        out = {}
        for n, e in self.acc.items():
            out[n] = e / max(self.cnt[n], 1)
        return out

    def remove(self):
        for hd in self.handles:
            hd.remove()


class _Stop(Exception):
    pass


@torch.no_grad()
def capture_layer0_inputs(model, layers, ids, micro_batch, device):
    """hidden states and forward args entering layer 0 for each micro-batch of calibration windows ``ids`` (N, T)."""
    xs, kws = [], []
    first = layers[0]

    class Catcher(torch.nn.Module):
        def __init__(self, inner):
            super().__init__(); self.inner = inner

        def forward(self, hidden_states, *args, **kwargs):
            for k in ("past_key_values", "past_key_value", "cache"):        # no KV cache during calibration
                if k in kwargs:
                    kwargs[k] = None
            if "use_cache" in kwargs:
                kwargs["use_cache"] = False
            xs.append(hidden_states.detach().cpu()); kws.append(_cpu((args, kwargs)))
            raise _Stop

    layers[0] = Catcher(first)
    try:
        for i in range(0, ids.shape[0], micro_batch):
            try:
                model(input_ids=ids[i:i + micro_batch].to(device), use_cache=False)
            except _Stop:
                pass
    finally:
        layers[0] = first
    return xs, kws


def _cpu(o):
    if isinstance(o, torch.Tensor):
        return o.detach().cpu()
    if isinstance(o, (tuple, list)):
        return type(o)(_cpu(v) for v in o)
    if isinstance(o, dict):
        return {k: _cpu(v) for k, v in o.items()}
    return o


def _move_non_layers(model, layers, device):
    """move everything except the decoder layers to ``device`` (embeddings, rotary, norms)."""
    lid = {id(m) for m in layers.modules()}
    for mod in model.modules():
        if id(mod) in lid:
            continue
        for p in list(mod.parameters(recurse=False)) + list(mod.buffers(recurse=False)):
            p.data = p.data.to(device)


def shape_model(model, ids, spec: GridSpec, cfg: ShapeConfig = ShapeConfig(), n_holdout=16, micro_batch=2,
                include=None, exclude=DEFAULT_EXCLUDE, quantize_fn=None, layers=None, device="cuda", max_layers=None, log=print):
    """Shape every decoder layer of ``model`` in place on the calibration windows ``ids`` (N, T): the last ``n_holdout``
    windows are held out (logged only).  ``max_layers`` stops after that many layers (debugging).  Returns {full parameter name: (s, z)} -- the grids the weights were aligned to."""
    layers = decoder_layers(model) if layers is None else layers
    pfx = next(n for n, m in model.named_modules() if m is layers) + "."
    model.eval(); model.config.use_cache = False
    _move_non_layers(model, layers, device)
    xs, kws = capture_layer0_inputs(model, layers, ids, micro_batch, device)
    _move_non_layers(model, layers, "cpu"); torch.cuda.empty_cache()
    n_ho_mb = -(-n_holdout // micro_batch) if n_holdout else 0
    train_idx = list(range(len(xs) - n_ho_mb)); ho_idx = list(range(len(xs) - n_ho_mb, len(xs)))
    xt = [x.clone() for x in xs]                                     # teacher stream; xs = student stream
    log(f"[recast] {ids.shape[0]} windows x {ids.shape[1]} tokens -> {len(train_idx)} train / {len(ho_idx)} held-out micro-batches")
    grids = {}
    W_pre = cfg.prefix_window if quantize_fn is not None else 0
    if cfg.prefix_window and quantize_fn is None:
        log("[recast] prefix rescaling needs a quantize_fn (frozen codes); running without it")
    hist = {}                                                        # block j -> student-stream input of block j
    for b, layer in enumerate(layers):
        if max_layers is not None and b >= max_layers:
            break
        t0 = time.time()
        layer.to(device)
        names = shaped_weight_names(layer, spec, include, exclude)
        with torch.no_grad():                                        # 1. teacher targets
            ys = [_out(layer(xt[i].to(device), *_to(kws[i], device)[0], **_to(kws[i], device)[1])).cpu() for i in range(len(xs))]
            imp = _Importance(layer, names)                          # 2. importance on the student stream
            for i in train_idx:
                layer(xs[i].to(device), *_to(kws[i], device)[0], **_to(kws[i], device)[1])
            imp.remove(); h = imp.result()
        log(f"[recast] layer {b}: shaping {len(names)} weights")
        lo = max(0, b - W_pre)
        pre = _Prefix(layers, range(lo, b), hist.get(lo), kws, device) if W_pre and b > 0 else None
        if pre is not None and not pre.ds:
            pre = None
        if pre is not None:
            log(f"[recast] layer {b}: rescaling {len(pre.ds)} quantized weights of layers {lo}..{b - 1}")
        g = shape_block(layer, names, xs, kws, ys, h, spec, cfg, train_idx, ho_idx, log=log,
                        prefix=(pre.ds.values(), pre.forward) if pre is not None else None)   # 3.
        if pre is not None:                                          # write back the prefix scales, recompute the stream
            for (j, n), (s_new, z) in pre.write_back().items():
                grids[f"{pfx}{j}.{n}"] = (s_new, z)
            xs = pre.recompute(hist, len(xs))
            pre.release()
        if quantize_fn is not None:                                  # 4.
            if getattr(quantize_fn, "needs_inputs", False):          # e.g. GPTQ: gets a callable that runs the student
                def run():                                           # stream's training micro-batches through the layer
                    with torch.no_grad():
                        for i in train_idx:
                            layer(xs[i].to(device), *_to(kws[i], device)[0], **_to(kws[i], device)[1])
                quantize_fn(layer, g, run)
            else:
                quantize_fn(layer, g)
        if W_pre:
            hist[b] = xs
            hist.pop(b - W_pre, None)
        with torch.no_grad():                                        # 5.
            xs = [_out(layer(xs[i].to(device), *_to(kws[i], device)[0], **_to(kws[i], device)[1])).cpu() for i in range(len(xs))]
        xt = ys
        grids.update({f"{pfx}{b}.{n}": v for n, v in g.items()})
        layer.to("cpu"); torch.cuda.empty_cache()
        log(f"[recast] layer {b} done in {time.time() - t0:.0f}s")
    return grids


class _Prefix:
    """The quantized blocks ``js`` in front of the current block, with frozen integer codes and trainable log-scale
    deltas ds (s = s0 * exp(ds)).  Needs ``layer._recast_codes`` = {name: (K, s, z)} from the quantize_fn."""

    def __init__(self, layers, js, x_lo, kws, device):
        self.layers, self.js, self.x_lo, self.kws, self.dev = layers, list(js), x_lo, kws, device
        self.ds, self.base = {}, {}
        for j in self.js:
            lay = layers[j].to(device)
            for p in lay.parameters():
                p.requires_grad_(False)
            params = dict(lay.named_parameters())
            for n, (K, s, z) in getattr(lay, "_recast_codes", {}).items():
                s0 = s.float().to(device)
                self.base[(j, n)] = (K.to(device), s0, z.float().to(device), params[n].dtype)
                self.ds[(j, n)] = torch.nn.Parameter(torch.zeros_like(s0))

    def _weights(self, j):
        out = {}
        for (jj, n), (K, s0, z, dt) in self.base.items():
            if jj == j:
                g = K.shape[-1] // s0.shape[-1]
                s = s0 * torch.exp(self.ds[(j, n)])
                out[n] = (_expand(s, g) * (K.float() - _expand(z, g))).to(dt)
        return out

    def _block(self, j, x, i):
        a, k = _to(self.kws[i], self.dev)
        return _out(functional_call(self.layers[j], self._weights(j), (x, *a), k))

    def forward(self, i):
        x = self.x_lo[i].to(self.dev)
        for j in self.js:
            x = _ckpt.checkpoint(self._block, j, x, i, use_reentrant=False) if torch.is_grad_enabled() else self._block(j, x, i)
        return x

    @torch.no_grad()
    def write_back(self):
        new = {}
        for (j, n), (K, s0, z, dt) in self.base.items():
            s = s0 * torch.exp(self.ds[(j, n)])
            g = K.shape[-1] // s.shape[-1]
            lay = self.layers[j]
            dict(lay.named_parameters())[n].data.copy_((_expand(s, g) * (K.float() - _expand(z, g))).to(dt))
            lay._recast_codes[n] = (K.to(torch.uint8).cpu(), s.cpu(), z.cpu())
            new[(j, n)] = (s.cpu(), z.cpu())
        return new

    @torch.no_grad()
    def recompute(self, hist, n_mb):
        """Re-run the window on the stream entering it; updates ``hist`` for the window blocks; returns the new input
        of the current block."""
        xs = self.x_lo
        for j in self.js:
            hist[j] = xs
            xs = [self._block(j, xs[i].to(self.dev), i).cpu() for i in range(n_mb)]
        return xs

    def release(self):
        for j in self.js:
            self.layers[j].to("cpu")
        torch.cuda.empty_cache()
