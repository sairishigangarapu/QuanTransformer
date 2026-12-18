"""Zero-Seam Quaternion Horizontal Network Stitching for QuatBookLM.

Allows smoothly growing a trained QuatBook model horizontally along whole quaternion
channels, attention heads (preserving dh in [16, 32] for Triton), and FFN width —
with **function-preserving zero-seam initialization** so loss does NOT spike at the
stitch boundary.

Example growth trajectory (keeping n_layers fixed):
    d_quat = 32 (H=2, H_kv=1) -> 48 (H=3, H_kv=1/3*) -> 64 (H=4, H_kv=2) -> 128 (H=8, H_kv=4)
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn

from .algebra import QLinear, QRMSNorm, init_quaternion_weight
from .model import QuatBookConfig, QuatBookLM


def _stitch_qlinear(
    old: QLinear,
    new_in: int,
    new_out: int,
    zero_new_out_from_in: Optional[int] = None,
    zero_new_in_cols: bool = False,
    init_scale: float = 1.0,
) -> QLinear:
    """Expand QLinear(old_in, old_out) -> QLinear(new_in, new_out) preserving old block."""
    dev, dt = old.weight.device, old.weight.dtype
    old_out, old_in, _ = old.weight.shape
    new_layer = QLinear(new_in, new_out, bias=(old.bias is not None), init_scale=init_scale).to(
        device=dev, dtype=dt
    )
    with torch.no_grad():
        # Fresh isotropic init for newly added weights (ensures immediate gradient flow)
        new_layer.weight.copy_(
            init_quaternion_weight(new_out, new_in, scale=init_scale, device=dev, dtype=dt)
        )
        # Optionally zero new output rows' input columns for exact zero-seam residual addition
        if zero_new_in_cols:
            new_layer.weight[:, old_in:] = 0.0
        if zero_new_out_from_in is not None:
            # Make outputs strictly identical for any input whose [zero_new_out_from_in:] is 0
            # AND strictly ignore any newly added heads at [old_in:]
            new_layer.weight[:old_out, old_in:] = 0.0
            new_layer.weight[old_out:] = 0.0
        # Copy trained weights verbatim into top-left block
        new_layer.weight[:old_out, :old_in].copy_(old.weight)
        if old.bias is not None and new_layer.bias is not None:
            new_layer.bias.zero_()
            new_layer.bias[:old_out].copy_(old.bias)
    return new_layer


def _stitch_rmsnorm(old: QRMSNorm, new_dim: int) -> QRMSNorm:
    """Expand QRMSNorm preserving exact output for zero-padded new quaternion channels.

    Since RMS divides by sqrt(4 * D), scaling old gains by sqrt(new_dim / old_dim)
    keeps g * x / rms bit-exact identical when x[old_dim:] == 0!
    """
    dev, dt = old.gain.device, old.gain.dtype
    old_dim = old.dim
    new_norm = QRMSNorm(new_dim, eps=old.eps).to(device=dev, dtype=dt)
    with torch.no_grad():
        scale_factor = math.sqrt(old_dim / new_dim)
        new_norm.gain.fill_(1.0)
        new_norm.gain[:old_dim].copy_(old.gain * scale_factor)
    return new_norm


def _stitch_linear_rows(
    old: nn.Linear, new_in: int, new_out: int, zero_new_in: bool = False
) -> nn.Linear:
    """Expand real nn.Linear(old_in, old_out) -> nn.Linear(new_in, new_out)."""
    dev, dt = old.weight.device, old.weight.dtype
    old_out, old_in = old.weight.shape
    new_lin = nn.Linear(new_in, new_out, bias=(old.bias is not None)).to(device=dev, dtype=dt)
    with torch.no_grad():
        nn.init.normal_(new_lin.weight, std=0.02)
        if zero_new_in:
            new_lin.weight[:, old_in:] = 0.0
        new_lin.weight[:old_out, :old_in].copy_(old.weight)
        if old.bias is not None and new_lin.bias is not None:
            new_lin.bias.zero_()
            new_lin.bias[:old_out].copy_(old.bias)
    return new_lin


def stitch_grow_width(
    model: QuatBookLM,
    new_d_quat: int,
    new_n_heads: int,
    new_n_kv_heads: int,
) -> QuatBookLM:
    """Function-preserving horizontal stitch of a QuatBookLM to a wider model.

    Requirements:
        - new_d_quat >= old_d_quat
        - new_n_heads >= old_n_heads and new_d_quat // new_n_heads == old_d_quat // old_n_heads
          (preserves exact head_dim dh so QHRoPE axes and Triton register shapes stay intact!)
        - new_n_kv_heads >= old_n_kv_heads and new_n_heads % new_n_kv_heads == 0
    """
    old_cfg = model.cfg
    old_dq = old_cfg.d_quat
    old_h = old_cfg.n_heads
    old_hkv = old_cfg.n_kv_heads if old_cfg.n_kv_heads is not None else old_h
    dh = old_dq // old_h

    assert new_d_quat >= old_dq, "new_d_quat must be >= old_d_quat"
    assert new_n_heads >= old_h, "new_n_heads must be >= old_n_heads"
    assert new_d_quat % new_n_heads == 0, "new_d_quat must be divisible by new_n_heads"
    assert new_d_quat // new_n_heads == dh, (
        f"Horizontal stitch preserves dh={dh}; got {new_d_quat // new_n_heads}. "
        "Add heads (new_d_quat = new_n_heads * dh)."
    )
    assert new_n_kv_heads >= old_hkv, "new_n_kv_heads must be >= old_n_kv_heads"
    assert new_n_heads % new_n_kv_heads == 0, "new_n_heads must be divisible by new_n_kv_heads"

    new_cfg = copy.deepcopy(old_cfg)
    new_cfg.d_quat = new_d_quat
    new_cfg.n_heads = new_n_heads
    new_cfg.n_kv_heads = new_n_kv_heads

    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    new_model = QuatBookLM(new_cfg).to(device=dev, dtype=dt)

    depth_scale = 1.0 / math.sqrt(2.0 * old_cfg.n_layers)
    old_ffn = int(round(old_dq * old_cfg.ffn_mult))
    new_ffn = int(round(new_d_quat * new_cfg.ffn_mult))
    old_dkv = old_hkv * dh
    new_dkv = new_n_kv_heads * dh

    with torch.no_grad():
        # 1. Embeddings (new quaternion channels start at 0 -> exact norm & logit preservation)
        new_model.embed.weight.zero_()
        new_model.embed.weight[:, : 4 * old_dq].copy_(model.embed.weight)
        if new_cfg.tie_embeddings:
            new_model.lm_head.weight = new_model.embed.weight
            new_model.logit_scale.copy_(model.logit_scale)
        else:
            new_model.lm_head.weight.zero_()
            new_model.lm_head.weight[:, : 4 * old_dq].copy_(model.lm_head.weight)

        # 2. Stitch every Transformer block horizontally
        for old_blk, new_blk in zip(model.blocks, new_model.blocks):
            new_blk.norm1 = _stitch_rmsnorm(old_blk.norm1, new_d_quat)
            new_blk.norm2 = _stitch_rmsnorm(old_blk.norm2, new_d_quat)

            oa, na = old_blk.attn, new_blk.attn
            na.w_bid = _stitch_qlinear(oa.w_bid, new_d_quat, new_d_quat)
            na.w_ask = _stitch_qlinear(oa.w_ask, new_d_quat, new_dkv)
            na.w_val = _stitch_qlinear(oa.w_val, new_d_quat, new_dkv)
            # Zero-seam output projection: new heads contribute EXACT 0.0 at stitch step 0
            na.w_out = _stitch_qlinear(
                oa.w_out, new_d_quat, new_d_quat, zero_new_out_from_in=old_dq, init_scale=depth_scale
            )

            # Copy microstructure control heads
            if hasattr(oa, "tau_proj"):
                na.tau_proj = _stitch_linear_rows(oa.tau_proj, 4 * new_d_quat, new_n_heads)
            else:
                na.gamma_proj = _stitch_linear_rows(oa.gamma_proj, 4 * new_d_quat, new_n_kv_heads)
                na.write_proj = _stitch_linear_rows(oa.write_proj, 4 * new_d_quat, new_n_kv_heads)
                na.tau_bid_proj = _stitch_linear_rows(oa.tau_bid_proj, 4 * new_d_quat, new_n_heads, zero_new_in=True)
                na.tau_loc_proj = _stitch_linear_rows(oa.tau_loc_proj, 4 * new_d_quat, new_n_heads, zero_new_in=True)
                # Compensate sigma2 = sum(||dx||^2) / (4*D) scaling when D grows & new channels are 0
                vol_scale = new_d_quat / old_dq
                na.kappa_bid[:old_h].copy_(oa.kappa_bid * vol_scale)
                na.eta_bid[:old_h].copy_(oa.eta_bid * vol_scale)
                na.glob_gain[:old_h].copy_(oa.glob_gain)

            # Stitch QuatSwiGLU FFN (zero-seam w_down columns for new FFN channels)
            new_blk.ffn.w_gate = _stitch_qlinear(old_blk.ffn.w_gate, new_d_quat, new_ffn)
            new_blk.ffn.w_up = _stitch_qlinear(old_blk.ffn.w_up, new_d_quat, new_ffn)
            new_blk.ffn.w_down = _stitch_qlinear(
                old_blk.ffn.w_down, new_ffn, new_d_quat, zero_new_out_from_in=old_ffn, init_scale=depth_scale
            )

        # 3. Final norm & Risk Head
        new_model.final_norm = _stitch_rmsnorm(model.final_norm, new_d_quat)
        new_model.risk_state_proj = _stitch_linear_rows(
            model.risk_state_proj, 4 * new_d_quat, 16
        )
        new_model.risk_head.load_state_dict(model.risk_head.state_dict())

    return new_model
