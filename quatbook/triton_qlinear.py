"""Fused Triton Rank-8 Howell-Lafon Quaternion Linear Kernel (QLinear).

Computes the exact Hamilton linear projection Y = X (x) W^T in 8 Tensor Core
tl.dot operations instead of 16 (exact 4n -> 2n FLOP reduction) with:
  - Strictly 4 permanent weight matrices (d_out, d_in, 4) in RAM/VRAM
  - Zero intermediate (8, M, K) or (16, K, N) VRAM expansion
  - Unified rank-8 bilinear kernel powering Forward, dX, and dW in autograd

Mathematical identity (Howell-Lafon 1975 / de Groote 1975):
    T[a, b, c] = sum_{m=0}^{7} A[m, a] * B[m, b] * C[m, c]   (fp64 err 1.44e-15)
    Y_c = sum_{m=0}^{7} C[m, c] * (sum_a A[m, a] X_a) @ (sum_b B[m, b] W_b)^T
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
    ],
    key=["N", "K"],
)
@triton.jit
def _hl8_qlinear_kernel(
    # U: (M, K, 4), V: (N, K, 4) -> Y: (M, N, 4)
    U_ptr, V_ptr, Y_ptr,
    # Factor tables: A (8, 4), B (8, 4), C (8, 4) in fp32
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_um, stride_uk, stride_uc,
    stride_vn, stride_vk, stride_vc,
    stride_ym, stride_yn, stride_yc,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    """Fused tiled rank-8 Howell-Lafon GEMM: loads 4 U tiles + 4 V tiles ONCE per K-step."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # 4 fp32 output accumulators in registers (half the register pressure of 8!)
    acc_r = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_i = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_j = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_k = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    u_base = offs_m[:, None] * stride_um + offs_k[None, :] * stride_uk
    v_base = offs_k[:, None] * stride_vk + offs_n[None, :] * stride_vn

    for k_start in range(0, K, BLOCK_K):
        mask_k = (k_start + offs_k) < K
        u_mask = mask_m[:, None] & mask_k[None, :]
        v_mask = mask_k[:, None] & mask_n[None, :]
        k_off_u = k_start * stride_uk
        k_off_v = k_start * stride_vk

        # Load the 4 quaternion components ONCE from HBM into SRAM/registers
        ur = tl.load(U_ptr + u_base + k_off_u + 0 * stride_uc, mask=u_mask, other=0.0)
        ui = tl.load(U_ptr + u_base + k_off_u + 1 * stride_uc, mask=u_mask, other=0.0)
        uj = tl.load(U_ptr + u_base + k_off_u + 2 * stride_uc, mask=u_mask, other=0.0)
        uk = tl.load(U_ptr + u_base + k_off_u + 3 * stride_uc, mask=u_mask, other=0.0)

        vr = tl.load(V_ptr + v_base + k_off_v + 0 * stride_vc, mask=v_mask, other=0.0)
        vi = tl.load(V_ptr + v_base + k_off_v + 1 * stride_vc, mask=v_mask, other=0.0)
        vj = tl.load(V_ptr + v_base + k_off_v + 2 * stride_vc, mask=v_mask, other=0.0)
        vk = tl.load(V_ptr + v_base + k_off_v + 3 * stride_vc, mask=v_mask, other=0.0)

        in_dtype = ur.dtype

        # Unrolled 8-term Howell-Lafon bilinear sum (8 Tensor Core tl.dots instead of 16!)
        for m in tl.static_range(8):
            a0 = tl.load(A_ptr + m * 4 + 0)
            a1 = tl.load(A_ptr + m * 4 + 1)
            a2 = tl.load(A_ptr + m * 4 + 2)
            a3 = tl.load(A_ptr + m * 4 + 3)

            b0 = tl.load(B_ptr + m * 4 + 0)
            b1 = tl.load(B_ptr + m * 4 + 1)
            b2 = tl.load(B_ptr + m * 4 + 2)
            b3 = tl.load(B_ptr + m * 4 + 3)

            c0 = tl.load(C_ptr + m * 4 + 0)
            c1 = tl.load(C_ptr + m * 4 + 1)
            c2 = tl.load(C_ptr + m * 4 + 2)
            c3 = tl.load(C_ptr + m * 4 + 3)

            um = (a0 * ur + a1 * ui + a2 * uj + a3 * uk).to(in_dtype)
            vm = (b0 * vr + b1 * vi + b2 * vj + b3 * vk).to(in_dtype)
            pm = tl.dot(um, vm, out_dtype=tl.float32, input_precision=INPUT_PRECISION)

            acc_r += c0 * pm
            acc_i += c1 * pm
            acc_j += c2 * pm
            acc_k += c3 * pm

    y_base = offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    y_mask = mask_m[:, None] & mask_n[None, :]
    out_dtype = Y_ptr.dtype.element_ty
    tl.store(Y_ptr + y_base + 0 * stride_yc, acc_r.to(out_dtype), mask=y_mask)
    tl.store(Y_ptr + y_base + 1 * stride_yc, acc_i.to(out_dtype), mask=y_mask)
    tl.store(Y_ptr + y_base + 2 * stride_yc, acc_j.to(out_dtype), mask=y_mask)
    tl.store(Y_ptr + y_base + 3 * stride_yc, acc_k.to(out_dtype), mask=y_mask)


def _launch_hl8_gemm(
    u: torch.Tensor,  # (M, K, 4)
    v: torch.Tensor,  # (N, K, 4)
    a_f: torch.Tensor,  # (8, 4) fp32
    b_f: torch.Tensor,  # (8, 4) fp32
    c_f: torch.Tensor,  # (8, 4) fp32
) -> torch.Tensor:
    M, K, _ = u.shape
    N = v.shape[0]
    y = torch.empty((M, N, 4), device=u.device, dtype=u.dtype)
    inp_prec = "ieee" if u.dtype == torch.float32 else "tf32"
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _hl8_qlinear_kernel[grid](
        u, v, y,
        a_f, b_f, c_f,
        M, N, K,
        u.stride(0), u.stride(1), u.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        y.stride(0), y.stride(1), y.stride(2),
        INPUT_PRECISION=inp_prec,
    )
    return y


class _TritonHL8QLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,   # (M, d_in, 4)
        w: torch.Tensor,      # (d_out, d_in, 4)
        a_f: torch.Tensor,    # (8, 4) fp32
        b_f: torch.Tensor,    # (8, 4) fp32
        c_f: torch.Tensor,    # (8, 4) fp32
    ) -> torch.Tensor:
        w_cast = w.to(dtype=x_2d.dtype)
        y = _launch_hl8_gemm(x_2d, w_cast, a_f, b_f, c_f)
        ctx.save_for_backward(x_2d, w_cast, a_f, b_f, c_f)
        ctx.w_dtype = w.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_2d, w_cast, a_f, b_f, c_f = ctx.saved_tensors
        gy = grad_y.to(dtype=x_2d.dtype)
        # dX: (M, d_in, 4) = HL8(gy [M, N, 4], w^T [K, N, 4], C, B, A)
        grad_x = _launch_hl8_gemm(gy, w_cast.transpose(0, 1), c_f, b_f, a_f)
        # dW: (N, K, 4) = HL8(gy^T [N, M, 4], x^T [K, M, 4], C, A, B)
        grad_w = _launch_hl8_gemm(gy.transpose(0, 1), x_2d.transpose(0, 1), c_f, a_f, b_f).to(
            dtype=ctx.w_dtype
        )
        return grad_x, grad_w, None, None, None


def triton_hl8_qlinear(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    a_f: torch.Tensor,
    b_f: torch.Tensor,
    c_f: torch.Tensor,
) -> torch.Tensor:
    """Fused Triton rank-8 Howell-Lafon QLinear with exact autograd backward."""
    return _TritonHL8QLinearFn.apply(x_2d, w, a_f, b_f, c_f)
