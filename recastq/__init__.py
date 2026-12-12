# Copyright 2026 The ReCast Authors. Licensed under the Apache License, Version 2.0.
"""ReCast: quantizer-agnostic weight shaping for low-bit post-training quantization."""
from .grid import GridSpec, init_grid, sin_err, grid_penalty, rtn, to_signed
from .shaping import ShapeConfig, shape_block, tok_rel
from .hf import shape_model, decoder_layers, shaped_weight_names
from .io import calibration_windows, rtn_quantize_fn, save_shaped
from .quantize import gptq_fixed_grid, gptq_quantize_fn

__version__ = "0.2.0"
__all__ = ["GridSpec", "ShapeConfig", "shape_model", "shape_block", "init_grid", "sin_err", "grid_penalty", "rtn", "to_signed", "tok_rel",
           "decoder_layers", "shaped_weight_names", "calibration_windows", "rtn_quantize_fn", "save_shaped",
           "gptq_fixed_grid", "gptq_quantize_fn"]
