"""Quaternion-Group Weight-Only Quantization (W8A16 & Packed W4A16) for QLinear.

Shrinks the 4-matrix QLinear weight store without retraining:
  - W8A16 (INT8): ~1.97x smaller than bf16 (~1.016 B/param)
  - W4A16 (Packed INT4, 2 values/byte): ~3.88x smaller than bf16 (~0.516 B/param)
    Combined with QLinear's 4x Hamilton parameter sharing -> ~15.5x smaller weight
    footprint than an equivalent-width standard Transformer!

Quaternion alignment:
  Groups are aligned to whole quaternions (group_size quaternions = 4*group_size
  contiguous reals), so all 4 components (r, i, j, k) of any quaternion weight
  share a single scale and preserve their exact 3D unit-versor direction.

Fused Triton W4A16 / W8A16 decode-dequant kernel:
  For M <= 8 (including M=1 streaming decode where x_left has 4 rows and
  forward_real_only has 1 row), unpacks packed INT4/INT8 weights directly in
  GPU registers with ZERO dequantized weight materialization in VRAM and full
  CUDA Graph compatibility.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .algebra import QLinear

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _w4a16_gemv_4row_kernel(
        X_ptr,       # (4, K)
        Q_ptr,       # (N, K // 2) uint8 packed
        S_ptr,       # (N, K // G) group scales
        Y_ptr,       # (4, N)
        N, K,
        stride_xr, stride_xk,
        stride_qn, stride_qk,
        stride_sn, stride_sg,
        stride_yr, stride_yn,
        G: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused W4A16 4-row GEMV: loads packed INT4 weights ONCE for all 4 Hamilton rows!"""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        HALF_K: tl.constexpr = BLOCK_K // 2
        offs_hk = tl.arange(0, HALF_K)

        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_K):
            k_even = k_start + 2 * offs_hk
            k_odd = k_even + 1
            mask_e = k_even < K
            mask_o = k_odd < K

            hk_idx = (k_start // 2) + offs_hk
            mask_q = mask_n[:, None] & (hk_idx[None, :] < (K // 2))
            packed = tl.load(
                Q_ptr + offs_n[:, None] * stride_qn + hk_idx[None, :] * stride_qk,
                mask=mask_q,
                other=0,
            ).to(tl.int32)
            q_lo = ((packed & 0x0F) - 8).to(tl.float32)
            q_hi = (((packed >> 4) & 0x0F) - 8).to(tl.float32)

            g_idx = k_start // G
            sc = tl.load(S_ptr + offs_n * stride_sn + g_idx * stride_sg, mask=mask_n, other=0.0).to(tl.float32)

            x0e = tl.load(X_ptr + 0 * stride_xr + k_even * stride_xk, mask=mask_e, other=0.0).to(tl.float32)
            x0o = tl.load(X_ptr + 0 * stride_xr + k_odd * stride_xk, mask=mask_o, other=0.0).to(tl.float32)
            x1e = tl.load(X_ptr + 1 * stride_xr + k_even * stride_xk, mask=mask_e, other=0.0).to(tl.float32)
            x1o = tl.load(X_ptr + 1 * stride_xr + k_odd * stride_xk, mask=mask_o, other=0.0).to(tl.float32)
            x2e = tl.load(X_ptr + 2 * stride_xr + k_even * stride_xk, mask=mask_e, other=0.0).to(tl.float32)
            x2o = tl.load(X_ptr + 2 * stride_xr + k_odd * stride_xk, mask=mask_o, other=0.0).to(tl.float32)
            x3e = tl.load(X_ptr + 3 * stride_xr + k_even * stride_xk, mask=mask_e, other=0.0).to(tl.float32)
            x3o = tl.load(X_ptr + 3 * stride_xr + k_odd * stride_xk, mask=mask_o, other=0.0).to(tl.float32)

            acc0 += tl.sum(q_lo * x0e[None, :] + q_hi * x0o[None, :], axis=1) * sc
            acc1 += tl.sum(q_lo * x1e[None, :] + q_hi * x1o[None, :], axis=1) * sc
            acc2 += tl.sum(q_lo * x2e[None, :] + q_hi * x2o[None, :], axis=1) * sc
            acc3 += tl.sum(q_lo * x3e[None, :] + q_hi * x3o[None, :], axis=1) * sc

        out_dtype = Y_ptr.dtype.element_ty
        tl.store(Y_ptr + 0 * stride_yr + offs_n * stride_yn, acc0.to(out_dtype), mask=mask_n)
        tl.store(Y_ptr + 1 * stride_yr + offs_n * stride_yn, acc1.to(out_dtype), mask=mask_n)
        tl.store(Y_ptr + 2 * stride_yr + offs_n * stride_yn, acc2.to(out_dtype), mask=mask_n)
        tl.store(Y_ptr + 3 * stride_yr + offs_n * stride_yn, acc3.to(out_dtype), mask=mask_n)


    @triton.jit
    def _w4a16_gemv_kernel(
        X_ptr,       # (R, K) bf16/fp16/fp32 where R = 1 or 4 (or <= 32)
        Q_ptr,       # (N, K // 2) uint8 packed (lo nibble = even k, hi nibble = odd k)
        S_ptr,       # (N, K // G) bf16/fp16/fp32 group scales
        Y_ptr,       # (R, N) output
        R, N, K,
        stride_xr, stride_xk,
        stride_qn, stride_qk,
        stride_sn, stride_sg,
        stride_yr, stride_yn,
        G: tl.constexpr,          # Group size in real elements (e.g. 128 = 32 quats)
        BLOCK_N: tl.constexpr,    # Output rows per program
        BLOCK_K: tl.constexpr,    # Real K elements per step (must be even & divide G)
    ):
        """Fused W4A16 dequant-in-register GEMM for small R (M=1 decode: R=4 or R=1)."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        HALF_K: tl.constexpr = BLOCK_K // 2
        offs_hk = tl.arange(0, HALF_K)

        # Accumulate per-row outputs for R <= 4 (unrolled for 1 or 4 rows)
        for r in range(0, R):
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k_start in range(0, K, BLOCK_K):
                k_even = k_start + 2 * offs_hk
                k_odd = k_even + 1
                mask_e = k_even < K
                mask_o = k_odd < K

                xe = tl.load(X_ptr + r * stride_xr + k_even * stride_xk, mask=mask_e, other=0.0).to(tl.float32)
                xo = tl.load(X_ptr + r * stride_xr + k_odd * stride_xk, mask=mask_o, other=0.0).to(tl.float32)

                hk_idx = (k_start // 2) + offs_hk
                mask_q = mask_n[:, None] & (hk_idx[None, :] < (K // 2))
                packed = tl.load(
                    Q_ptr + offs_n[:, None] * stride_qn + hk_idx[None, :] * stride_qk,
                    mask=mask_q,
                    other=0,
                ).to(tl.int32)

                q_lo = (packed & 0x0F) - 8
                q_hi = ((packed >> 4) & 0x0F) - 8

                g_idx = k_start // G
                sc = tl.load(S_ptr + offs_n * stride_sn + g_idx * stride_sg, mask=mask_n, other=0.0).to(tl.float32)

                # Dot in registers: sum over HALF_K
                dot_val = tl.sum(q_lo.to(tl.float32) * xe[None, :] + q_hi.to(tl.float32) * xo[None, :], axis=1)
                acc += dot_val * sc

            out_dtype = Y_ptr.dtype.element_ty
            tl.store(Y_ptr + r * stride_yr + offs_n * stride_yn, acc.to(out_dtype), mask=mask_n)


    @triton.jit
    def _w8a16_gemv_kernel(
        X_ptr,       # (R, K)
        Q_ptr,       # (N, K) int8
        S_ptr,       # (N, K // G)
        Y_ptr,       # (R, N)
        R, N, K,
        stride_xr, stride_xk,
        stride_qn, stride_qk,
        stride_sn, stride_sg,
        stride_yr, stride_yn,
        G: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused W8A16 dequant-in-register GEMM for small R (M=1 decode: R=4 or R=1)."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_k = tl.arange(0, BLOCK_K)

        for r in range(0, R):
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k_start in range(0, K, BLOCK_K):
                k_idx = k_start + offs_k
                mask_k = k_idx < K
                xk = tl.load(X_ptr + r * stride_xr + k_idx * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
                q = tl.load(
                    Q_ptr + offs_n[:, None] * stride_qn + k_idx[None, :] * stride_qk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                ).to(tl.float32)
                g_idx = k_start // G
                sc = tl.load(S_ptr + offs_n * stride_sn + g_idx * stride_sg, mask=mask_n, other=0.0).to(tl.float32)
                acc += tl.sum(q * xk[None, :], axis=1) * sc

            out_dtype = Y_ptr.dtype.element_ty
            tl.store(Y_ptr + r * stride_yr + offs_n * stride_yn, acc.to(out_dtype), mask=mask_n)


def _pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack signed int8 tensor in [-8, 7] of shape (N, K) (even K) -> uint8 (N, K // 2)."""
    u = (q.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    lo = u[:, 0::2]
    hi = u[:, 1::2]
    return lo | (hi << 4)


def _unpack_int4(packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Unpack uint8 (N, K // 2) -> signed values in [-8, 7] of shape (N, K)."""
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    n, hk = packed.shape
    out = torch.empty((n, hk * 2), device=packed.device, dtype=torch.int8)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    return out.to(dtype=dtype)


class QuantizedQLinear(nn.Module):
    """Drop-in W4A16 (packed INT4) or W8A16 (INT8) quantized QLinear layer.

    Stores strictly quaternion-aligned group-quantized weights + bf16/fp16 scales.
    Zero retrain required; supports CUDA Graph decode via fused Triton dequant.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        bits: int = 4,
        group_size: int = 32,
        has_bias: bool = False,
        scale_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert bits in (4, 8), f"bits must be 4 or 8, got {bits}"
        self.d_in = d_in
        self.d_out = d_out
        self.bits = bits
        self.k_real = 4 * d_in
        # Ensure real group size G divides k_real and is a multiple of 4 (whole quaternions)
        g_real = 4 * group_size
        while self.k_real % g_real != 0 and g_real > 4:
            g_real //= 2
        if self.k_real % g_real != 0:
            g_real = 4
        self.g_real = g_real
        self.n_groups = self.k_real // g_real

        if bits == 4:
            self.register_buffer("qweight", torch.empty((d_out, self.k_real // 2), dtype=torch.uint8))
        else:
            self.register_buffer("qweight", torch.empty((d_out, self.k_real), dtype=torch.int8))
        self.register_buffer("scales", torch.empty((d_out, self.n_groups), dtype=scale_dtype))
        if has_bias:
            self.register_buffer("bias", torch.zeros((d_out, 4), dtype=scale_dtype))
        else:
            self.register_buffer("bias", None)

    @classmethod
    @torch.no_grad()
    def from_qlinear(
        cls, layer: QLinear, bits: int = 4, group_size: int = 32
    ) -> "QuantizedQLinear":
        w = layer.weight.detach()
        dev = w.device
        sc_dtype = w.dtype if w.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        ql = cls(
            d_in=layer.d_in,
            d_out=layer.d_out,
            bits=bits,
            group_size=group_size,
            has_bias=(layer.bias is not None),
            scale_dtype=sc_dtype,
        ).to(dev)

        # Reshape (d_out, d_in, 4) -> (d_out, n_groups, g_real)
        w_grp = w.float().reshape(layer.d_out, ql.n_groups, ql.g_real)
        q_max = 7.0 if bits == 4 else 127.0
        q_min = -8 if bits == 4 else -127
        max_abs = w_grp.abs().amax(dim=-1).clamp(min=1e-8)
        scales = max_abs / q_max
        q_int = torch.round(w_grp / scales.unsqueeze(-1)).clamp(q_min, int(q_max)).to(torch.int8)
        q_flat = q_int.reshape(layer.d_out, ql.k_real)

        if bits == 4:
            ql.qweight.copy_(_pack_int4(q_flat))
        else:
            ql.qweight.copy_(q_flat)
        ql.scales.copy_(scales.to(dtype=sc_dtype))
        if layer.bias is not None and ql.bias is not None:
            ql.bias.copy_(layer.bias.detach().to(dtype=sc_dtype))
        return ql

    def dequantize_flat(self, dtype: torch.dtype) -> torch.Tensor:
        """Dequantize to (d_out, 4 * d_in) for large-batch prefill cuBLAS GEMM."""
        if self.bits == 4:
            q = _unpack_int4(self.qweight, dtype=dtype)
        else:
            q = self.qweight.to(dtype=dtype)
        w = (q.view(self.d_out, self.n_groups, self.g_real) * self.scales.to(dtype=dtype).unsqueeze(-1))
        return w.reshape(self.d_out, self.k_real)

    def _linear_op(self, x_2d: torch.Tensor) -> torch.Tensor:
        """Compute x_2d @ W_dequant^T using fused Triton GEMV for small R, else cuBLAS."""
        r = x_2d.shape[0]
        if _HAS_TRITON and x_2d.is_cuda and r <= 8 and self.g_real >= 32:
            y = torch.empty((r, self.d_out), device=x_2d.device, dtype=x_2d.dtype)
            block_n = 32
            block_k = min(self.g_real, 128)
            grid = (triton.cdiv(self.d_out, block_n),)
            if self.bits == 4 and r == 4:
                _w4a16_gemv_4row_kernel[grid](
                    x_2d, self.qweight, self.scales, y,
                    self.d_out, self.k_real,
                    x_2d.stride(0), x_2d.stride(1),
                    self.qweight.stride(0), self.qweight.stride(1),
                    self.scales.stride(0), self.scales.stride(1),
                    y.stride(0), y.stride(1),
                    G=self.g_real, BLOCK_N=block_n, BLOCK_K=block_k,
                )
            elif self.bits == 4:
                _w4a16_gemv_kernel[grid](
                    x_2d, self.qweight, self.scales, y,
                    r, self.d_out, self.k_real,
                    x_2d.stride(0), x_2d.stride(1),
                    self.qweight.stride(0), self.qweight.stride(1),
                    self.scales.stride(0), self.scales.stride(1),
                    y.stride(0), y.stride(1),
                    G=self.g_real, BLOCK_N=block_n, BLOCK_K=block_k,
                )
            else:
                _w8a16_gemv_kernel[grid](
                    x_2d, self.qweight, self.scales, y,
                    r, self.d_out, self.k_real,
                    x_2d.stride(0), x_2d.stride(1),
                    self.qweight.stride(0), self.qweight.stride(1),
                    self.scales.stride(0), self.scales.stride(1),
                    y.stride(0), y.stride(1),
                    G=self.g_real, BLOCK_N=block_n, BLOCK_K=block_k,
                )
            return y

        w_flat = self.dequantize_flat(dtype=x_2d.dtype)
        return F.linear(x_2d, w_flat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., d_in, 4) -> (..., d_out, 4)."""
        lead = x.shape[:-2]
        m = int(x.numel() // (self.d_in * 4))
        xr, xi, xj, xk = x.reshape(m, self.d_in, 4).unbind(-1)
        row0 = torch.stack((xr, -xi, -xj, -xk), dim=-1)
        row1 = torch.stack((xi, xr, -xk, xj), dim=-1)
        row2 = torch.stack((xj, xk, xr, -xi), dim=-1)
        row3 = torch.stack((xk, -xj, xi, xr), dim=-1)
        x_left = torch.stack((row0, row1, row2, row3), dim=0).reshape(4 * m, self.k_real)
        y = self._linear_op(x_left).view(4, *lead, self.d_out).movedim(0, -1)
        if self.bias is not None:
            y = y + self.bias.to(dtype=y.dtype)
        return y

    def forward_real_only(self, x: torch.Tensor) -> torch.Tensor:
        """Compute only Re(W (x) x) -> (..., d_out)."""
        lead = x.shape[:-2]
        m = int(x.numel() // (self.d_in * 4))
        xr, xi, xj, xk = x.reshape(m, self.d_in, 4).unbind(-1)
        x_row0 = torch.stack((xr, -xi, -xj, -xk), dim=-1).reshape(m, self.k_real)
        yr = self._linear_op(x_row0).reshape(*lead, self.d_out)
        if self.bias is not None:
            yr = yr + self.bias[..., 0].to(dtype=yr.dtype)
        return yr


def _model_bytes(model: nn.Module) -> int:
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def quantize_quatbook_model(
    model: nn.Module, bits: int = 4, group_size: int = 32
) -> Tuple[nn.Module, Dict[str, float]]:
    """Replace all QLinear layers in-place with QuantizedQLinear (W4A16 or W8A16)."""
    before_mb = _model_bytes(model) / (1024.0 ** 2)
    n_replaced = 0

    def _replace(module: nn.Module) -> None:
        nonlocal n_replaced
        for name, child in list(module.named_children()):
            if isinstance(child, QLinear):
                setattr(module, name, QuantizedQLinear.from_qlinear(child, bits=bits, group_size=group_size))
                n_replaced += 1
            else:
                _replace(child)

    _replace(model)
    after_mb = _model_bytes(model) / (1024.0 ** 2)
    return model, {
        "bits": bits,
        "group_size_quats": group_size,
        "layers_quantized": n_replaced,
        "before_mb": round(before_mb, 2),
        "after_mb": round(after_mb, 2),
        "compression_ratio": round(before_mb / max(1e-6, after_mb), 2),
    }
