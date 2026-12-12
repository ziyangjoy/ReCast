# ReCast

**Weight recasting as preprocessing for low-bit LLM quantization.** ReCast is quantizer-agnostic: it reshapes the
weights of a pretrained model so that any post-training quantizer loses less accuracy.

ReCast is a pre-processing step. Before quantizing, it nudges every weight of a transformer block toward the
quantization grid you are going to use, while keeping the block's output matched to the original model. After shaping,
the weights sit close to grid points, so rounding them costs little. You can then quantize the shaped model with any
quantizer: RTN, GPTQ, AWQ, AutoRound, llama.cpp, and so on.

Shaping changes only the weight values. The output is a standard Hugging Face checkpoint with the same architecture and
dtype, so there is no runtime overhead.

## Method

Blocks are processed in order. For decoder block `b` with teacher input `x*` (the original model's hidden states) and
student input `x` (the hidden states of the already shaped or quantized prefix):

```
y* = block_b(x*; W_original)                                  # teacher target

minimise over W, s, ds_prefix:   tok_rel(block_b(x; W), y*)  +  lam * (t / T) * mean_k P_k(W_k, s_k)

x = prefix(x_window; s0 * exp(ds_prefix), frozen codes)      # blocks b-W .. b-1, already quantized

tok_rel(y, y*) = mean over tokens of ||y_t - y*_t||^2 / ||y*_t||^2

P_k = sum_i h_i e_i^2 / sum_i h_i W_i^2    (denominator not differentiated)
e   = (s/pi) sin(pi v)  +  s (v - clamp(v, 0, qmax)),    v = W / s + z
```

- **Per-token loss.** `tok_rel` weighs every token equally, so a few massive-activation tokens cannot dominate the fit.
- **Grid penalty.** `P_k` is a smooth surrogate of the rounding and clipping error of weight matrix `k` on its grid. It
  is zero exactly on grid points.
- **Importance.** `h_i` is the mean squared input activation of input column `i` (the diagonal of the layer Hessian).
- **Ramp.** The penalty weight rises linearly from 0 to `lam` over the `T` steps. Early steps keep the output matched;
  later steps pull the weights onto the grid.
- **Trainable parameters.** The weights (fp32 master copies) and the per-group scales `s` are trained with Adam. The
  scales get gradient only from the penalty. Zero points stay fixed.
- **Scale initialization.** Before shaping, each group's clip ratio is picked from the signed set -1.50 ... -0.20 and
  0.20 ... 1.50 (step 0.05), minimising the importance-weighted rounding error. A negative ratio flips the grid
  (a negative scale), so on the default signed symmetric grid each group picks the orientation that fits it best.
- **Prefix rescaling.** The preceding `W` blocks (default 2) are already quantized. Their integer codes stay frozen, and
  their scales are trained jointly with block `b` (`s = s0 * exp(ds)`), with `x` computed through them from the
  quantized stream entering the window. They can thus absorb part of the error block `b` cannot. Afterwards their
  new scales are written back and the stream is recomputed.
- **Quantization.** Right after shaping (and prefix rescaling), block `b` is quantized by one GPTQ pass at the shaped
  scales, held fixed, and the next block is shaped on the quantized stream.

Default hyperparameters: 1000 steps per block, 2 calibration windows per step, learning rate 2e-5 for weights, scales and
prefix scales, `lam = 1`, prefix window 2, and 128 calibration windows of 2048 tokens.

## Install

```bash
pip install -e .            # requires torch >= 2.1 and transformers
```

## Quick start

Shape a model for 2-bit, group-128 quantization:

```bash
python -m recastq.cli --model Qwen/Qwen3-8B-Base --out qwen3-8b-shaped --bits 2 --group 128 --scheme sym
```

By default this runs the ReCast recipe: each block is quantized right after it is shaped, with one GPTQ pass at the
shaped scales and zero points, **kept fixed** (no min/max refit and no scale refinement afterwards). Later blocks are
then shaped on the quantized stream. The output directory holds the dequantized weights (fake quantization, for
evaluation) and the grids in `recast_grids.safetensors`; the integer codes are those grids applied to the weights.

`--quantize rtn` rounds to nearest on the shaped grid instead of GPTQ. `--quantize none` saves the shaped, unquantized
model for an external quantizer (see below); prefix rescaling needs frozen codes, so it is skipped in that mode.
`--prefix_window 0` turns prefix rescaling off.

For the default `sym_signed` grid the saved scales are signed (zero point `2^(b-1)` in every group, GSQ's storage form).
When the model is quantized inside ReCast, `recast_grids.safetensors` also holds the integer codes (`<param>.codes`),
with dequantized weight `s * (codes - z)`.

## Python API

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from recastq import GridSpec, ShapeConfig, shape_model, calibration_windows, gptq_quantize_fn, save_shaped

tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cpu")
ids = calibration_windows(tok, "wikitext2", n=128, seqlen=2048, n_holdout=16)

spec = GridSpec(bits=2, group_size=128, scheme="sym")            # the grid your quantizer uses
grids = shape_model(model, ids, spec, ShapeConfig(), quantize_fn=gptq_quantize_fn(spec))
save_shaped(model, tok, grids, "out_dir", spec)
```

### Plugging in your quantizer

The best results come from quantizing each block right after it is shaped, **on the shaped grid**: the weights were
pulled toward that grid's points, so the quantizer should assign codes with the shaped scales and zero points held
fixed. Re-deriving scales (e.g. GPTQ's default min/max fit) moves the grid away from where the weights were placed.

Pass a `quantize_fn(layer, grids)`. It receives the decoder layer, already holding its shaped weights, and
`{param_name: (s, z)}` for the shaped grid, and must quantize the layer in place. If it sets `needs_inputs = True`, it
is called as `quantize_fn(layer, grids, run)`, where `run()` forwards the calibration batches of the quantized stream
through the layer, so the function can capture each sub-layer's inputs with hooks. Two implementations are included:

- `recastq.gptq_quantize_fn(spec)`: the recipe. One GPTQ pass per linear weight with the grid fixed (damping 1% of the
  mean Hessian diagonal, natural column order, blocks of 128), sub-layers in forward order, each on inputs produced
  with the earlier sub-layers already quantized.
- `recastq.rtn_quantize_fn(spec)`: round-to-nearest on the shaped grid.

If you instead quantize afterwards, outside ReCast, shape with `quantize_fn=None` and run your quantizer on the saved
checkpoint, using the shaped grids in `recast_grids.safetensors` (`<param>.s` and `<param>.z`, shape
`(..., out, in // group)`) as **fixed** scales and zero points. In this mode later blocks are shaped on the unquantized
stream, so they cannot compensate for earlier rounding.

### Grids

| `scheme` | levels | typical quantizer setting |
|---|---|---|
| `sym` | `s * {-2^(b-1), ..., 2^(b-1)-1}` | `sym=True` in GPTQ / AutoRound |
| `sym_signed` | `sym` with a signed per-group scale (negative clip ratio = mirror image) | grids with a signed per-group scale (e.g. GSQ) |
| `midrise` | `s * {-(2^b-1)/2, ..., (2^b-1)/2}` | symmetric grids without zero |
| `asym` | `s * (K - z)`, `z` an integer zero point per group | `sym=False` |

`group_size=-1` gives one scale per output channel.

### Models

ReCast works on Hugging Face decoder models whose layers are under `model.layers` (Llama, Qwen, Mistral, Gemma,
Phi, and others).

- **Which weights are shaped.** Every `nn.Linear` in a decoder layer.
- **Choosing weights.** Use `include` / `exclude` regexes on module paths to change the selection.
- **Dense models only.** Mixture-of-experts models are not supported yet.

Hidden-state streams are kept in CPU memory and moved to the GPU one micro-batch at a time. Each decoder layer is moved
to the GPU only while it is being processed.

## Tests

```bash
python -m pytest tests/
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
