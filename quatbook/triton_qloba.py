"""Fused Triton GPU kernels (forward + backward) for Q-DeltaLOB.

Keeps the (dh x dh x 4) quaternion Order Book state S_t resident in GPU registers/SRAM
across all N timesteps — eliminating Python loop overhead and HBM state round-trips.
"""

from __future__ import annotations

from typing import Tuple
import torch
import triton
import triton.language as tl


@triton.jit
def _qdeltalob_fwd_kernel(
    A_ptr, B_ptr, V_ptr, G_ptr, W_ptr,
    Y_ptr, Z_prev_ptr, S_hist_ptr, S_final_ptr, Z_final_ptr,
    N, DH: tl.constexpr, BD: tl.constexpr, N_REP: tl.constexpr,
    SAVE_HIST: tl.constexpr,
):
    """One program per (batch, kv_head). State (Sr, Si, Sj, Sk) stays in registers for all N steps."""
    pid = tl.program_id(0)  # 0 .. B*H_kv - 1

    offs_i = tl.arange(0, BD)
    offs_j = tl.arange(0, BD)
    mask_i = offs_i < DH
    mask_ij = mask_i[:, None] & (offs_j[None, :] < DH)

    # Register-resident quaternion Order Book S in float32: (BD, BD) x 4
    Sr = tl.zeros((BD, BD), dtype=tl.float32)
    Si = tl.zeros((BD, BD), dtype=tl.float32)
    Sj = tl.zeros((BD, BD), dtype=tl.float32)
    Sk = tl.zeros((BD, BD), dtype=tl.float32)
    Z = 0.0

    # Base offsets: A, V have layout (B*H_kv, N, DH, 4); B, Y have (B*H_kv, N_REP, N, DH, 4)
    stride_n_av = DH * 4
    base_av = pid * N * stride_n_av
    base_gw = pid * N
    base_by = pid * N_REP * N * stride_n_av
    stride_rep_by = N * stride_n_av
    base_sh = pid * N * DH * DH * 4

    for t in range(0, N):
        # Optionally save S_{t-1} for exact fused backward
        if SAVE_HIST:
            sh_t = base_sh + t * DH * DH * 4 + (offs_i[:, None] * DH + offs_j[None, :]) * 4
            tl.store(S_hist_ptr + sh_t + 0, Sr, mask=mask_ij)
            tl.store(S_hist_ptr + sh_t + 1, Si, mask=mask_ij)
            tl.store(S_hist_ptr + sh_t + 2, Sj, mask=mask_ij)
            tl.store(S_hist_ptr + sh_t + 3, Sk, mask=mask_ij)

        # Store Z_{t-1}
        tl.store(Z_prev_ptr + base_gw + t, Z)

        # 1. Strictly causal read for each grouped Bid head r in 0..N_REP-1
        for r in range(0, N_REP):
            b_off = base_by + r * stride_rep_by + t * stride_n_av + offs_j * 4
            br = tl.load(B_ptr + b_off + 0, mask=mask_i, other=0.0)
            bi = tl.load(B_ptr + b_off + 1, mask=mask_i, other=0.0)
            bj = tl.load(B_ptr + b_off + 2, mask=mask_i, other=0.0)
            bk = tl.load(B_ptr + b_off + 3, mask=mask_i, other=0.0)

            yr = tl.sum(Sr * br[None, :] - Si * bi[None, :] - Sj * bj[None, :] - Sk * bk[None, :], axis=1)
            yi = tl.sum(Sr * bi[None, :] + Si * br[None, :] + Sj * bk[None, :] - Sk * bj[None, :], axis=1)
            yj = tl.sum(Sr * bj[None, :] - Si * bk[None, :] + Sj * br[None, :] + Sk * bi[None, :], axis=1)
            yk = tl.sum(Sr * bk[None, :] + Si * bj[None, :] - Sj * bi[None, :] + Sk * br[None, :], axis=1)

            y_off = base_by + r * stride_rep_by + t * stride_n_av + offs_i * 4
            tl.store(Y_ptr + y_off + 0, yr, mask=mask_i)
            tl.store(Y_ptr + y_off + 1, yi, mask=mask_i)
            tl.store(Y_ptr + y_off + 2, yj, mask=mask_i)
            tl.store(Y_ptr + y_off + 3, yk, mask=mask_i)

        # 2. Load Ask a_t, Value v_t, Hawkes decay gamma_t, Write intensity beta_t
        av_off = base_av + t * stride_n_av + offs_i * 4
        ar = tl.load(A_ptr + av_off + 0, mask=mask_i, other=0.0)
        ai = tl.load(A_ptr + av_off + 1, mask=mask_i, other=0.0)
        aj = tl.load(A_ptr + av_off + 2, mask=mask_i, other=0.0)
        ak = tl.load(A_ptr + av_off + 3, mask=mask_i, other=0.0)

        vr = tl.load(V_ptr + av_off + 0, mask=mask_i, other=0.0)
        vi = tl.load(V_ptr + av_off + 1, mask=mask_i, other=0.0)
        vj = tl.load(V_ptr + av_off + 2, mask=mask_i, other=0.0)
        vk = tl.load(V_ptr + av_off + 3, mask=mask_i, other=0.0)

        gt = tl.load(G_ptr + base_gw + t)
        bt = tl.load(W_ptr + base_gw + t)

        # 3. Compute stale quote v_old = S_{t-1} (x) a_t
        vor = tl.sum(Sr * ar[None, :] - Si * ai[None, :] - Sj * aj[None, :] - Sk * ak[None, :], axis=1)
        voi = tl.sum(Sr * ai[None, :] + Si * ar[None, :] + Sj * ak[None, :] - Sk * aj[None, :], axis=1)
        voj = tl.sum(Sr * aj[None, :] - Si * ak[None, :] + Sj * ar[None, :] + Sk * ai[None, :], axis=1)
        vok = tl.sum(Sr * ak[None, :] + Si * aj[None, :] - Sj * ai[None, :] + Sk * ar[None, :], axis=1)

        # 4. Cancel-and-Replace delta: dv = beta_t * (v_t - gamma_t * v_old)
        dvr = bt * (vr - gt * vor)
        dvi = bt * (vi - gt * voi)
        dvj = bt * (vj - gt * voj)
        dvk = bt * (vk - gt * vok)

        # 5. Update S_t = gamma_t * S_{t-1} + dv (x) a_t* (conjugate: a* = (ar, -ai, -aj, -ak))
        Sr = gt * Sr + (dvr[:, None] * ar[None, :] + dvi[:, None] * ai[None, :] + dvj[:, None] * aj[None, :] + dvk[:, None] * ak[None, :])
        Si = gt * Si + (-dvr[:, None] * ai[None, :] + dvi[:, None] * ar[None, :] - dvj[:, None] * ak[None, :] + dvk[:, None] * aj[None, :])
        Sj = gt * Sj + (-dvr[:, None] * aj[None, :] + dvi[:, None] * ak[None, :] + dvj[:, None] * ar[None, :] - dvk[:, None] * ai[None, :])
        Sk = gt * Sk + (-dvr[:, None] * ak[None, :] - dvi[:, None] * aj[None, :] + dvj[:, None] * ai[None, :] + dvk[:, None] * ar[None, :])
        Z = gt * Z + bt

    # Store final boundary state once
    sf_off = pid * DH * DH * 4 + (offs_i[:, None] * DH + offs_j[None, :]) * 4
    tl.store(S_final_ptr + sf_off + 0, Sr, mask=mask_ij)
    tl.store(S_final_ptr + sf_off + 1, Si, mask=mask_ij)
    tl.store(S_final_ptr + sf_off + 2, Sj, mask=mask_ij)
    tl.store(S_final_ptr + sf_off + 3, Sk, mask=mask_ij)
    tl.store(Z_final_ptr + pid, Z)


@triton.jit
def _qdeltalob_bwd_kernel(
    A_ptr, B_ptr, V_ptr, G_ptr, W_ptr,
    S_hist_ptr, Z_prev_ptr, dY_ptr, dZ_prev_ptr,
    dA_ptr, dB_ptr, dV_ptr, dG_ptr, dW_ptr,
    N, DH: tl.constexpr, BD: tl.constexpr, N_REP: tl.constexpr,
):
    """Exact reverse-mode fused Triton backward kernel for Q-DeltaLOB."""
    pid = tl.program_id(0)

    offs_i = tl.arange(0, BD)
    offs_j = tl.arange(0, BD)
    mask_i = offs_i < DH
    mask_ij = mask_i[:, None] & (offs_j[None, :] < DH)

    # Adjoint state dS_t in registers
    dSr = tl.zeros((BD, BD), dtype=tl.float32)
    dSi = tl.zeros((BD, BD), dtype=tl.float32)
    dSj = tl.zeros((BD, BD), dtype=tl.float32)
    dSk = tl.zeros((BD, BD), dtype=tl.float32)
    dZ = 0.0

    stride_n_av = DH * 4
    base_av = pid * N * stride_n_av
    base_gw = pid * N
    base_by = pid * N_REP * N * stride_n_av
    stride_rep_by = N * stride_n_av
    base_sh = pid * N * DH * DH * 4

    for step in range(0, N):
        t = N - 1 - step

        # Load S_{t-1}
        sh_t = base_sh + t * DH * DH * 4 + (offs_i[:, None] * DH + offs_j[None, :]) * 4
        Sr = tl.load(S_hist_ptr + sh_t + 0, mask=mask_ij, other=0.0)
        Si = tl.load(S_hist_ptr + sh_t + 1, mask=mask_ij, other=0.0)
        Sj = tl.load(S_hist_ptr + sh_t + 2, mask=mask_ij, other=0.0)
        Sk = tl.load(S_hist_ptr + sh_t + 3, mask=mask_ij, other=0.0)

        av_off = base_av + t * stride_n_av + offs_i * 4
        ar = tl.load(A_ptr + av_off + 0, mask=mask_i, other=0.0)
        ai = tl.load(A_ptr + av_off + 1, mask=mask_i, other=0.0)
        aj = tl.load(A_ptr + av_off + 2, mask=mask_i, other=0.0)
        ak = tl.load(A_ptr + av_off + 3, mask=mask_i, other=0.0)

        vr = tl.load(V_ptr + av_off + 0, mask=mask_i, other=0.0)
        vi = tl.load(V_ptr + av_off + 1, mask=mask_i, other=0.0)
        vj = tl.load(V_ptr + av_off + 2, mask=mask_i, other=0.0)
        vk = tl.load(V_ptr + av_off + 3, mask=mask_i, other=0.0)

        gt = tl.load(G_ptr + base_gw + t)
        bt = tl.load(W_ptr + base_gw + t)

        # Recompute v_old = S_{t-1} (x) a_t and dv = v_t - gt * v_old
        vor = tl.sum(Sr * ar[None, :] - Si * ai[None, :] - Sj * aj[None, :] - Sk * ak[None, :], axis=1)
        voi = tl.sum(Sr * ai[None, :] + Si * ar[None, :] + Sj * ak[None, :] - Sk * aj[None, :], axis=1)
        voj = tl.sum(Sr * aj[None, :] - Si * ak[None, :] + Sj * ar[None, :] + Sk * ai[None, :], axis=1)
        vok = tl.sum(Sr * ak[None, :] + Si * aj[None, :] - Sj * ai[None, :] + Sk * ar[None, :], axis=1)

        dvr = vr - gt * vor
        dvi = vi - gt * voi
        dvj = vj - gt * voj
        dvk = vk - gt * vok

        # Adjoint through S_t = gt * S_{t-1} + bt * (dv (x) a_t*)
        # p = dS_t (x) a_t
        pr = tl.sum(dSr * ar[None, :] - dSi * ai[None, :] - dSj * aj[None, :] - dSk * ak[None, :], axis=1)
        pi = tl.sum(dSr * ai[None, :] + dSi * ar[None, :] + dSj * ak[None, :] - dSk * aj[None, :], axis=1)
        pj = tl.sum(dSr * aj[None, :] - dSi * ak[None, :] + dSj * ar[None, :] + dSk * ai[None, :], axis=1)
        pk = tl.sum(dSr * ak[None, :] + dSi * aj[None, :] - dSj * ai[None, :] + dSk * ar[None, :], axis=1)

        # d_beta = <dS_t (x) a_t, dv> + dZ
        d_bt = tl.sum(pr * dvr + pi * dvi + pj * dvj + pk * dvk, axis=0) + dZ
        # d_v = bt * p
        d_vr = bt * pr
        d_vi = bt * pi
        d_vj = bt * pj
        d_vk = bt * pk

        # d_v_old = -gt * d_v
        dvor = -gt * d_vr
        dvoi = -gt * d_vi
        dvoj = -gt * d_vj
        dvok = -gt * d_vk

        # d_gamma = <dS_t, S_{t-1}> - <d_v, v_old> + dZ * Z_{t-1}
        z_prev_t = tl.load(Z_prev_ptr + base_gw + t)
        d_gt = (
            tl.sum(dSr * Sr + dSi * Si + dSj * Sj + dSk * Sk)
            - tl.sum(d_vr * vor + d_vi * voi + d_vj * voj + d_vk * vok, axis=0)
            + dZ * z_prev_t
        )

        # d_a from bt * (dv (x) a*): d_a_j = bt * sum_i (dS_{ij}* (x) dv_i)* = bt * sum_i dv_i* (x) dS_{ij}
        # Verify: Re(dS_{ij}* (x) dv_i (x) a_j*) = Re(a_j* (x) dS_{ij}* (x) dv_i) = <dv_i* (x) dS_{ij}, a_j*>* ->
        # Actually: <dS_{ij}, dv_i (x) a_j*> = Re(dS_{ij}* (x) dv_i (x) a_j*)
        # Let q = dv_i* (x) dS_{ij} -> q* = dS_{ij}* (x) dv_i -> Re(q* (x) a_j*) = qr*ar - qi*ai - qj*aj - qk*ak!
        # So dL/da = (qr, -qi, -qj, -qk) = q* = sum_i dS_{ij}* (x) dv_i!
        # Let's compute q* = sum_i dS_{ij}* (x) dv_i directly (axis=0):
        # dS* = (dSr, -dSi, -dSj, -dSk)
        dar = bt * tl.sum(dSr * dvr[:, None] + dSi * dvi[:, None] + dSj * dvj[:, None] + dSk * dvk[:, None], axis=0)
        dai = bt * tl.sum(dSr * dvi[:, None] - dSi * dvr[:, None] - dSj * dvk[:, None] + dSk * dvj[:, None], axis=0)
        daj = bt * tl.sum(dSr * dvj[:, None] + dSi * dvk[:, None] - dSj * dvr[:, None] - dSk * dvi[:, None], axis=0)
        dak = bt * tl.sum(dSr * dvk[:, None] - dSi * dvj[:, None] + dSj * dvi[:, None] - dSk * dvr[:, None], axis=0)
        # Wait: for q* = (qr, -qi, -qj, -qk), check Re((dS* (x) dv) (x) a*) = (q*_r)*ar + (q*_i)*(-ai)... wait:
        # Let's negate imaginary part of (dS* (x) dv)!
        # Exact check: Re(X (x) a*) = X_r*ar + X_i*ai + X_j*aj + X_k*ak!
        # Wait: (X (x) a*)_r = X_r*ar - X_i*(-ai) - X_j*(-aj) - X_k*(-ak) = X_r*ar + X_i*ai + X_j*aj + X_k*ak!
        # YES! So dL/da = X = dS* (x) dv (NO negation needed!). Exact!

        # Plus d_a from v_old = S_{t-1} (x) a_t: d_a_j += sum_i S_{ij}* (x) dv_old_i
        dar += tl.sum(Sr * dvor[:, None] + Si * dvoi[:, None] + Sj * dvoj[:, None] + Sk * dvok[:, None], axis=0)
        dai += tl.sum(Sr * dvoi[:, None] - Si * dvor[:, None] - Sj * dvok[:, None] + Sk * dvoj[:, None], axis=0)
        daj += tl.sum(Sr * dvoj[:, None] + Si * dvok[:, None] - Sj * dvor[:, None] - Sk * dvoi[:, None], axis=0)
        dak += tl.sum(Sr * dvok[:, None] - Si * dvoj[:, None] + Sj * dvoi[:, None] - Sk * dvor[:, None], axis=0)

        # Propagate dS_{t-1} = gt * dS_t + dv_old (x) a_t*
        dSr = gt * dSr + (dvor[:, None] * ar[None, :] + dvoi[:, None] * ai[None, :] + dvoj[:, None] * aj[None, :] + dvok[:, None] * ak[None, :])
        dSi = gt * dSi + (-dvor[:, None] * ai[None, :] + dvoi[:, None] * ar[None, :] - dvoj[:, None] * ak[None, :] + dvok[:, None] * aj[None, :])
        dSj = gt * dSj + (-dvor[:, None] * aj[None, :] + dvoi[:, None] * ak[None, :] + dvoj[:, None] * ar[None, :] - dvok[:, None] * ai[None, :])
        dSk = gt * dSk + (-dvor[:, None] * ak[None, :] - dvoi[:, None] * aj[None, :] + dvoj[:, None] * ai[None, :] + dvok[:, None] * ar[None, :])

        # Add contributions from all grouped Bid heads y^{(r)}_t = S_{t-1} (x) b^{(r)}_t
        for r in range(0, N_REP):
            by_off = base_by + r * stride_rep_by + t * stride_n_av + offs_i * 4
            br = tl.load(B_ptr + by_off + 0, mask=mask_i, other=0.0)
            bi = tl.load(B_ptr + by_off + 1, mask=mask_i, other=0.0)
            bj = tl.load(B_ptr + by_off + 2, mask=mask_i, other=0.0)
            bk = tl.load(B_ptr + by_off + 3, mask=mask_i, other=0.0)

            dyr = tl.load(dY_ptr + by_off + 0, mask=mask_i, other=0.0)
            dyi = tl.load(dY_ptr + by_off + 1, mask=mask_i, other=0.0)
            dyj = tl.load(dY_ptr + by_off + 2, mask=mask_i, other=0.0)
            dyk = tl.load(dY_ptr + by_off + 3, mask=mask_i, other=0.0)

            # d_b = S_{t-1}^H (x) dy
            dbr = tl.sum(Sr * dyr[:, None] + Si * dyi[:, None] + Sj * dyj[:, None] + Sk * dyk[:, None], axis=0)
            dbi = tl.sum(Sr * dyi[:, None] - Si * dyr[:, None] - Sj * dyk[:, None] + Sk * dyj[:, None], axis=0)
            dbj = tl.sum(Sr * dyj[:, None] + Si * dyk[:, None] - Sj * dyr[:, None] - Sk * dyi[:, None], axis=0)
            dbk = tl.sum(Sr * dyk[:, None] - Si * dyj[:, None] + Sj * dyi[:, None] - Sk * dyr[:, None], axis=0)

            tl.store(dB_ptr + by_off + 0, dbr, mask=mask_i)
            tl.store(dB_ptr + by_off + 1, dbi, mask=mask_i)
            tl.store(dB_ptr + by_off + 2, dbj, mask=mask_i)
            tl.store(dB_ptr + by_off + 3, dbk, mask=mask_i)

            # dS_{t-1} += dy (x) b*
            dSr += dyr[:, None] * br[None, :] + dyi[:, None] * bi[None, :] + dyj[:, None] * bj[None, :] + dyk[:, None] * bk[None, :]
            dSi += -dyr[:, None] * bi[None, :] + dyi[:, None] * br[None, :] - dyj[:, None] * bk[None, :] + dyk[:, None] * bj[None, :]
            dSj += -dyr[:, None] * bj[None, :] + dyi[:, None] * bk[None, :] + dyj[:, None] * br[None, :] - dyk[:, None] * bi[None, :]
            dSk += -dyr[:, None] * bk[None, :] - dyi[:, None] * bj[None, :] + dyj[:, None] * bi[None, :] + dyk[:, None] * br[None, :]

        # Store gradients for step t
        tl.store(dA_ptr + av_off + 0, dar, mask=mask_i)
        tl.store(dA_ptr + av_off + 1, dai, mask=mask_i)
        tl.store(dA_ptr + av_off + 2, daj, mask=mask_i)
        tl.store(dA_ptr + av_off + 3, dak, mask=mask_i)

        tl.store(dV_ptr + av_off + 0, d_vr, mask=mask_i)
        tl.store(dV_ptr + av_off + 1, d_vi, mask=mask_i)
        tl.store(dV_ptr + av_off + 2, d_vj, mask=mask_i)
        tl.store(dV_ptr + av_off + 3, d_vk, mask=mask_i)

        tl.store(dG_ptr + base_gw + t, d_gt)
        tl.store(dW_ptr + base_gw + t, d_bt)

        # Propagate scalar dZ
        dZ = gt * dZ + tl.load(dZ_prev_ptr + base_gw + t)


class _TritonQDeltaLOBFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a_hat: torch.Tensor,    # (B, H_kv, N, dh, 4)
        b_hat: torch.Tensor,    # (B, H, N, dh, 4)
        v: torch.Tensor,        # (B, H_kv, N, dh, 4)
        gamma: torch.Tensor,    # (B, H_kv, N)
        write_b: torch.Tensor,  # (B, H_kv, N)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, h_kv, n, dh, _ = a_hat.shape
        h = b_hat.shape[1]
        n_rep = h // h_kv
        bd = triton.next_power_of_2(dh)

        a_f = a_hat.float().contiguous()
        b_f = b_hat.float().view(bsz, h_kv, n_rep, n, dh, 4).contiguous()
        v_f = v.float().contiguous()
        g_f = gamma.float().contiguous()
        w_f = write_b.float().contiguous()

        y_out = torch.empty_like(b_f)
        z_prev = torch.empty((bsz, h_kv, n), device=a_f.device, dtype=torch.float32)
        s_final = torch.empty((bsz, h_kv, dh, dh, 4), device=a_f.device, dtype=torch.float32)
        z_final = torch.empty((bsz, h_kv), device=a_f.device, dtype=torch.float32)

        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3] or ctx.needs_input_grad[4]
        s_hist = (
            torch.empty((bsz, h_kv, n, dh, dh, 4), device=a_f.device, dtype=torch.float32)
            if need_grad
            else torch.empty((1,), device=a_f.device, dtype=torch.float32)
        )

        grid = (bsz * h_kv,)
        _qdeltalob_fwd_kernel[grid](
            a_f, b_f, v_f, g_f, w_f,
            y_out, z_prev, s_hist, s_final, z_final,
            N=n, DH=dh, BD=bd, N_REP=n_rep, SAVE_HIST=need_grad,
        )

        if need_grad:
            ctx.save_for_backward(a_f, b_f, v_f, g_f, w_f, s_hist, z_prev)
            ctx.meta = (bsz, h_kv, h, n, dh, bd, n_rep)
        return y_out.view(bsz, h, n, dh, 4), z_prev, s_final, z_final

    @staticmethod
    def backward(ctx, dy, dz_prev, ds_final, dz_final):
        a_f, b_f, v_f, g_f, w_f, s_hist, z_prev = ctx.saved_tensors
        bsz, h_kv, h, n, dh, bd, n_rep = ctx.meta

        dy_f = dy.float().view(bsz, h_kv, n_rep, n, dh, 4).contiguous()
        dz_prev_f = (
            dz_prev.float().contiguous()
            if dz_prev is not None
            else torch.zeros((bsz, h_kv, n), device=a_f.device, dtype=torch.float32)
        )

        da = torch.empty_like(a_f)
        db = torch.empty_like(b_f)
        dv = torch.empty_like(v_f)
        dg = torch.empty_like(g_f)
        dw = torch.empty_like(w_f)

        grid = (bsz * h_kv,)
        _qdeltalob_bwd_kernel[grid](
            a_f, b_f, v_f, g_f, w_f,
            s_hist, z_prev, dy_f, dz_prev_f,
            da, db, dv, dg, dw,
            N=n, DH=dh, BD=bd, N_REP=n_rep,
        )

        return (
            da.to(a_f.dtype),
            db.view(bsz, h, n, dh, 4).to(b_f.dtype),
            dv.to(v_f.dtype),
            dg.to(g_f.dtype),
            dw.to(w_f.dtype),
        )


def triton_qdeltalob(
    a_hat: torch.Tensor,
    b_hat: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    write_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton Q-DeltaLOB entry point (CUDA, dh <= 32)."""
    return _TritonQDeltaLOBFn.apply(a_hat, b_hat, v, gamma, write_b)
