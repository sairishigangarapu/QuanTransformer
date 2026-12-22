"""QuatBook Transformer package."""

from .algebra import QHRoPE, QLinear, QRMSNorm, qconj, qexp_safe, qinner, qmul, qrot
from .baseline import BaselineConfig, StandardTransformerLM
from .checkpoint import load_safetensors_bundle, save_safetensors_bundle
from .full_qattn import FullQAttn, FullQAttnState
from .model import QuatBookBlock, QuatBookConfig, QuatBookCUDAGraphDecoder, QuatBookLM, QuatSwiGLU
from .qloba import QLOBA, QLOBAState
from .quant import QuantizedQLinear, quantize_quatbook_model
from .stitching import stitch_grow_width

__all__ = [
    "qmul",
    "qconj",
    "qrot",
    "qexp_safe",
    "qinner",
    "QLinear",
    "QRMSNorm",
    "QHRoPE",
    "FullQAttn",
    "FullQAttnState",
    "QLOBA",
    "QLOBAState",
    "QuatSwiGLU",
    "QuatBookBlock",
    "QuatBookConfig",
    "QuatBookLM",
    "BaselineConfig",
    "StandardTransformerLM",
    "save_safetensors_bundle",
    "load_safetensors_bundle",
    "stitch_grow_width",
]
