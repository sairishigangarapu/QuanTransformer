"""Fused Triton GPU kernels (forward + backward) for Tier-2 Local Top-of-Book Window.

Eliminates all 6D HBM unfold tensors (B, H, N, W, dh, 4) by computing:
    e_{t,j} = spread_act(Re<b_rot_t, a_rot_j> / sqrt(4*dh) - tau_loc_t)
    u_{t,j} = qexp_safe(Im<b_t, a_j> / sqrt(4*dh))
    y_loc_num[t] = sum_{j in W(t)} e_{t,j} * qrot(u_{t,j}, v_j)
    e_loc_sum[t] = sum_{j in W(t)} e_{t,j}
entirely in registers/L1 cache, reading directly from n_kv_heads without repeat_kv copies.
"""

from __future__ import annotations

import math
from typing import Tuple
import torch
import triton
import triton.language as tl


@triton.jit
def _qexp_safe_triton(wx, wy, wz):
    """Singularity-free quaternion exponential exp(0, w / 2) in Triton."""
    s = wx * wx + wy * wy + wz * wz
    small = s < 1e-8
    safe_s = tl.where(small, 1.0, s)
    h = 0.5 * tl.sqrt(safe_s)
    ur = tl.where(small, 1.0 - s * 0.125 + s * s * (1.0 / 384.0), tl.cos(h))
    sinc = tl.where(small, 1.0 - s * (1.0 / 24.0) + s * s * (1.0 / 1920.0), tl.sin(h) / h)
    half_sinc = 0.5 * sinc
    return ur, half_sinc * wx, half_sinc * wy, half_sinc * wz


@triton.jit
def _qexp_safe_bwd_triton(wx, wy, wz, dur, dui, duj, duk):
    """Exact singularity-free backward of qexp_safe(wx, wy, wz)."""
    s = wx * wx + wy * wy + wz * wz
    small = s < 1e-8
    safe_s = tl.where(small, 1.0, s)
    h = 0.5 * tl.sqrt(safe_s)
    cos_h = tl.cos(h)
    sin_h = tl.sin(h)
    sinc = tl.where(small, 1.0 - s * (1.0 / 24.0) + s * s * (1.0 / 1920.0), sin_h / h)
    half_sinc = 0.5 * sinc

    # d(ur)/ds = -0.25 * sinc(h)  (exact: d(cos(h))/ds = -sin(h)/(4*h) = -0.25*sinc(h))
    # Actually dh/ds = 1 / (4*sqrt(s)) = 1 / (8*h) => d(cos(h))/ds = -sin(h)/(8*h) = -0.125*sinc(h)!
    dur_ds = -0.125 * sinc

    # d(half_sinc)/ds = 0.5 * (h*cos_h - sin_h) / (h^2) * (1 / (8*h)) = (h*cos_h - sin_h) / (16 * h^3)
    # Small s: half_sinc = 0.5 - s/48 + s^2/3840 => d/ds = -1/48 + s/1920
    dhs_ds = tl.where(
        small,
        -(1.0 / 48.0) + s * (1.0 / 1920.0),
        (h * cos_h - sin_h) / (16.0 * h * h * h),
    )

    dot_du_w = dui * wx + duj * wy + duk * wz
    coeff_w = 2.0 * (dur * dur_ds + dot_du_w * dhs_ds)

    dwx = half_sinc * dui + coeff_w * wx
    dwy = half_sinc * duj + coeff_w * wy
    dwz = half_sinc * duk + coeff_w * wz
    return dwx, dwy, dwz


@triton.jit
def _spread_act_triton(z, beta):
    abs_z = tl.abs(z)
    sp = tl.maximum(z, 0.0) + tl.log(1.0 + tl.exp(-beta * abs_z)) / beta
    rl = tl.where(z > 0.0, z, 0.0)
    return tl.where(beta >= 100.0, rl, sp)


@triton.jit
def _spread_act_bwd_triton(z, beta):
    sp_d = tl.sigmoid(beta * z)
    rl_d = tl.where(z > 0.0, 1.0, 0.0)
    return tl.where(beta >= 100.0, rl_d, sp_d)


@triton.jit
def _qrot_triton(ur, ui, uj, uk, vr, vi, vj, vk):
    """Sandwich rotation u (x) v (x) u*."""
    # p = u (x) v
    pr = ur * vr - ui * vi - uj * vj - uk * vk
    pi = ur * vi + ui * vr + uj * vk - uk * vj
    pj = ur * vj - ui * vk + uj * vr + uk * vi
    pk = ur * vk + ui * vj - uj * vi + uk * vr
    # p (x) u* where u* = (ur, -ui, -uj, -uk)
    rr = pr * ur + pi * ui + pj * uj + pk * uk
    ri = -pr * ui + pi * ur - pj * uk + pk * uj
    rj = -pr * uj + pi * uk + pj * ur - pk * ui
    rk = -pr * uk - pi * uj + pj * ui + pk * ur
    return rr, ri, rj, rk


@triton.jit
def _qlocal_window_fwd_kernel(
    B_ptr, Brot_ptr, A_ptr, Arot_ptr, V_ptr, Tau_ptr,
    Ynum_ptr, Esum_ptr,
    N, beta, W: tl.constexpr, DH: tl.constexpr, BD: tl.constexpr,
    H: tl.constexpr, N_REP: tl.constexpr,
    SCALE: tl.constexpr,
):
    """Grid: (B * H, N). One program computes query token t across its causal window W."""
    pid_bh = tl.program_id(0)
    t = tl.program_id(1)

    b_idx = pid_bh // H
    h_idx = pid_bh % H
    h_kv = h_idx // N_REP
    H_kv = H // N_REP
    pid_bkv = b_idx * H_kv + h_kv

    offs_d = tl.arange(0, BD)
    mask_d = offs_d < DH
    stride_n = DH * 4

    base_q = pid_bh * N * stride_n + t * stride_n + offs_d * 4
    br = tl.load(B_ptr + base_q + 0, mask=mask_d, other=0.0)
    bi = tl.load(B_ptr + base_q + 1, mask=mask_d, other=0.0)
    bj = tl.load(B_ptr + base_q + 2, mask=mask_d, other=0.0)
    bk = tl.load(B_ptr + base_q + 3, mask=mask_d, other=0.0)

    brr = tl.load(Brot_ptr + base_q + 0, mask=mask_d, other=0.0)
    bri = tl.load(Brot_ptr + base_q + 1, mask=mask_d, other=0.0)
    brj = tl.load(Brot_ptr + base_q + 2, mask=mask_d, other=0.0)
    brk = tl.load(Brot_ptr + base_q + 3, mask=mask_d, other=0.0)

    tau_t = tl.load(Tau_ptr + pid_bh * N + t)

    yr_acc = tl.zeros((BD,), dtype=tl.float32)
    yi_acc = tl.zeros((BD,), dtype=tl.float32)
    yj_acc = tl.zeros((BD,), dtype=tl.float32)
    yk_acc = tl.zeros((BD,), dtype=tl.float32)
    esum = 0.0

    base_kv = pid_bkv * N * stride_n
    for k in range(0, W):
        j = t - (W - 1) + k
        if j >= 0:
            off_j = base_kv + j * stride_n + offs_d * 4
            arr = tl.load(Arot_ptr + off_j + 0, mask=mask_d, other=0.0)
            ari = tl.load(Arot_ptr + off_j + 1, mask=mask_d, other=0.0)
            arj = tl.load(Arot_ptr + off_j + 2, mask=mask_d, other=0.0)
            ark = tl.load(Arot_ptr + off_j + 3, mask=mask_d, other=0.0)

            loc_re = tl.sum(brr * arr + bri * ari + brj * arj + brk * ark, axis=0) * SCALE
            e = _spread_act_triton(loc_re - tau_t, beta)
            esum += e

            ar = tl.load(A_ptr + off_j + 0, mask=mask_d, other=0.0)
            ai = tl.load(A_ptr + off_j + 1, mask=mask_d, other=0.0)
            aj = tl.load(A_ptr + off_j + 2, mask=mask_d, other=0.0)
            ak = tl.load(A_ptr + off_j + 3, mask=mask_d, other=0.0)

            # Im<b, a> = sum_d (ar*b_v - br*a_v - b_v x a_v)
            wx = tl.sum(ar * bi - br * ai - (bj * ak - bk * aj), axis=0) * SCALE
            wy = tl.sum(ar * bj - br * aj - (bk * ai - bi * ak), axis=0) * SCALE
            wz = tl.sum(ar * bk - br * ak - (bi * aj - bj * ai), axis=0) * SCALE

            ur, ui, uj, uk = _qexp_safe_triton(wx, wy, wz)

            vr = tl.load(V_ptr + off_j + 0, mask=mask_d, other=0.0)
            vi = tl.load(V_ptr + off_j + 1, mask=mask_d, other=0.0)
            vj = tl.load(V_ptr + off_j + 2, mask=mask_d, other=0.0)
            vk = tl.load(V_ptr + off_j + 3, mask=mask_d, other=0.0)

            rr, ri, rj, rk = _qrot_triton(ur, ui, uj, uk, vr, vi, vj, vk)
            yr_acc += e * rr
            yi_acc += e * ri
            yj_acc += e * rj
            yk_acc += e * rk

    tl.store(Ynum_ptr + base_q + 0, yr_acc, mask=mask_d)
    tl.store(Ynum_ptr + base_q + 1, yi_acc, mask=mask_d)
    tl.store(Ynum_ptr + base_q + 2, yj_acc, mask=mask_d)
    tl.store(Ynum_ptr + base_q + 3, yk_acc, mask=mask_d)
    tl.store(Esum_ptr + pid_bh * N + t, esum)


@triton.jit
def _qlocal_window_bwd_q_kernel(
    B_ptr, Brot_ptr, A_ptr, Arot_ptr, V_ptr, Tau_ptr,
    dYnum_ptr, dEsum_ptr,
    dB_ptr, dBrot_ptr, dTau_ptr,
    N, beta, W: tl.constexpr, DH: tl.constexpr, BD: tl.constexpr,
    H: tl.constexpr, N_REP: tl.constexpr,
    SCALE: tl.constexpr,
):
    """Query-parallel backward kernel: computes dB, dBrot, dTau with zero atomics."""
    pid_bh = tl.program_id(0)
    t = tl.program_id(1)

    b_idx = pid_bh // H
    h_idx = pid_bh % H
    h_kv = h_idx // N_REP
    H_kv = H // N_REP
    pid_bkv = b_idx * H_kv + h_kv

    offs_d = tl.arange(0, BD)
    mask_d = offs_d < DH
    stride_n = DH * 4

    base_q = pid_bh * N * stride_n + t * stride_n + offs_d * 4
    br = tl.load(B_ptr + base_q + 0, mask=mask_d, other=0.0)
    bi = tl.load(B_ptr + base_q + 1, mask=mask_d, other=0.0)
    bj = tl.load(B_ptr + base_q + 2, mask=mask_d, other=0.0)
    bk = tl.load(B_ptr + base_q + 3, mask=mask_d, other=0.0)

    brr = tl.load(Brot_ptr + base_q + 0, mask=mask_d, other=0.0)
    bri = tl.load(Brot_ptr + base_q + 1, mask=mask_d, other=0.0)
    brj = tl.load(Brot_ptr + base_q + 2, mask=mask_d, other=0.0)
    brk = tl.load(Brot_ptr + base_q + 3, mask=mask_d, other=0.0)

    dyr = tl.load(dYnum_ptr + base_q + 0, mask=mask_d, other=0.0)
    dyi = tl.load(dYnum_ptr + base_q + 1, mask=mask_d, other=0.0)
    dyj = tl.load(dYnum_ptr + base_q + 2, mask=mask_d, other=0.0)
    dyk = tl.load(dYnum_ptr + base_q + 3, mask=mask_d, other=0.0)

    tau_t = tl.load(Tau_ptr + pid_bh * N + t)
    desum_t = tl.load(dEsum_ptr + pid_bh * N + t)

    dbr = tl.zeros((BD,), dtype=tl.float32)
    dbi = tl.zeros((BD,), dtype=tl.float32)
    dbj = tl.zeros((BD,), dtype=tl.float32)
    dbk = tl.zeros((BD,), dtype=tl.float32)

    dbrr = tl.zeros((BD,), dtype=tl.float32)
    dbri = tl.zeros((BD,), dtype=tl.float32)
    dbrj = tl.zeros((BD,), dtype=tl.float32)
    dbrk = tl.zeros((BD,), dtype=tl.float32)
    dtau = 0.0

    base_kv = pid_bkv * N * stride_n
    for k in range(0, W):
        j = t - (W - 1) + k
        if j >= 0:
            off_j = base_kv + j * stride_n + offs_d * 4
            arr = tl.load(Arot_ptr + off_j + 0, mask=mask_d, other=0.0)
            ari = tl.load(Arot_ptr + off_j + 1, mask=mask_d, other=0.0)
            arj = tl.load(Arot_ptr + off_j + 2, mask=mask_d, other=0.0)
            ark = tl.load(Arot_ptr + off_j + 3, mask=mask_d, other=0.0)

            z = tl.sum(brr * arr + bri * ari + brj * arj + brk * ark, axis=0) * SCALE - tau_t
            e = _spread_act_triton(z, beta)
            de_dz = _spread_act_bwd_triton(z, beta)

            ar = tl.load(A_ptr + off_j + 0, mask=mask_d, other=0.0)
            ai = tl.load(A_ptr + off_j + 1, mask=mask_d, other=0.0)
            aj = tl.load(A_ptr + off_j + 2, mask=mask_d, other=0.0)
            ak = tl.load(A_ptr + off_j + 3, mask=mask_d, other=0.0)

            wx = tl.sum(ar * bi - br * ai - (bj * ak - bk * aj), axis=0) * SCALE
            wy = tl.sum(ar * bj - br * aj - (bk * ai - bi * ak), axis=0) * SCALE
            wz = tl.sum(ar * bk - br * ak - (bi * aj - bj * ai), axis=0) * SCALE
            ur, ui, uj, uk = _qexp_safe_triton(wx, wy, wz)

            vr = tl.load(V_ptr + off_j + 0, mask=mask_d, other=0.0)
            vi = tl.load(V_ptr + off_j + 1, mask=mask_d, other=0.0)
            vj = tl.load(V_ptr + off_j + 2, mask=mask_d, other=0.0)
            vk = tl.load(V_ptr + off_j + 3, mask=mask_d, other=0.0)

            rr, ri, rj, rk = _qrot_triton(ur, ui, uj, uk, vr, vi, vj, vk)
            de = desum_t + tl.sum(dyr * rr + dyi * ri + dyj * rj + dyk * rk, axis=0)
            dz = de * de_dz
            dtau -= dz

            dlr = dz * SCALE
            dbrr += dlr * arr
            dbri += dlr * ari
            dbrj += dlr * arj
            dbrk += dlr * ark

            # Adjoint w.r.t. u of rv = u (x) v (x) u* with drv = e * dy:
            # du = sum_d [ (drv (x) u) (x) v* + (drv* (x) u) (x) v ]
            drvr = e * dyr
            drvi = e * dyi
            drvj = e * dyj
            drvk = e * dyk

            # t1 = drv (x) u
            t1r = drvr * ur - drvi * ui - drvj * uj - drvk * uk
            t1i = drvr * ui + drvi * ur + drvj * uk - drvk * uj
            t1j = drvr * uj - drvi * uk + drvj * ur + drvk * ui
            t1k = drvr * uk + drvi * uj - drvj * ui + drvk * ur
            # t1 (x) v*  (v* = (vr, -vi, -vj, -vk))
            du1r = t1r * vr + t1i * vi + t1j * vj + t1k * vk
            du1i = -t1r * vi + t1i * vr - t1j * vk + t1k * vj
            du1j = -t1r * vj + t1i * vk + t1j * vr - t1k * vi
            du1k = -t1r * vk - t1i * vj + t1j * vi + t1k * vr

            # t2 = drv* (x) u  (drv* = (drvr, -drvi, -drvj, -drvk))
            t2r = drvr * ur + drvi * ui + drvj * uj + drvk * uk
            t2i = drvr * ui - drvi * ur - drvj * uk + drvk * uj
            t2j = drvr * uj + drvi * uk - drvj * ur - drvk * ui
            t2k = drvr * uk - drvi * uj + drvj * ui - drvk * ur
            # t2 (x) v
            du2r = t2r * vr - t2i * vi - t2j * vj - t2k * vk
            du2i = t2r * vi + t2i * vr + t2j * vk - t2k * vj
            du2j = t2r * vj - t2i * vk + t2j * vr + t2k * vi
            du2k = t2r * vk + t2i * vj - t2j * vi + t2k * vr

            dur = tl.sum(du1r + du2r, axis=0)
            dui = tl.sum(du1i + du2i, axis=0)
            duj = tl.sum(du1j + du2j, axis=0)
            duk = tl.sum(du1k + du2k, axis=0)

            dwx, dwy, dwz = _qexp_safe_bwd_triton(wx, wy, wz, dur, dui, duj, duk)
            # W = (0, dwx, dwy, dwz) * SCALE; db += W (x) a
            Wx = dwx * SCALE
            Wy = dwy * SCALE
            Wz = dwz * SCALE
            dbr += -Wx * ai - Wy * aj - Wz * ak
            dbi += Wx * ar + Wy * ak - Wz * aj
            dbj += -Wx * ak + Wy * ar + Wz * ai
            dbk += Wx * aj - Wy * ai + Wz * ar

    tl.store(dB_ptr + base_q + 0, dbr, mask=mask_d)
    tl.store(dB_ptr + base_q + 1, dbi, mask=mask_d)
    tl.store(dB_ptr + base_q + 2, dbj, mask=mask_d)
    tl.store(dB_ptr + base_q + 3, dbk, mask=mask_d)

    tl.store(dBrot_ptr + base_q + 0, dbrr, mask=mask_d)
    tl.store(dBrot_ptr + base_q + 1, dbri, mask=mask_d)
    tl.store(dBrot_ptr + base_q + 2, dbrj, mask=mask_d)
    tl.store(dBrot_ptr + base_q + 3, dbrk, mask=mask_d)
    tl.store(dTau_ptr + pid_bh * N + t, dtau)


@triton.jit
def _qlocal_window_bwd_kv_kernel(
    B_ptr, Brot_ptr, A_ptr, Arot_ptr, V_ptr, Tau_ptr,
    dYnum_ptr, dEsum_ptr,
    dA_ptr, dArot_ptr, dV_ptr,
    N, beta, W: tl.constexpr, DH: tl.constexpr, BD: tl.constexpr,
    H: tl.constexpr, N_REP: tl.constexpr,
    SCALE: tl.constexpr,
):
    """KV-parallel backward kernel: computes dA, dArot, dV with zero atomics."""
    pid_bkv = tl.program_id(0)
    j = tl.program_id(1)

    H_kv = H // N_REP
    b_idx = pid_bkv // H_kv
    h_kv = pid_bkv % H_kv

    offs_d = tl.arange(0, BD)
    mask_d = offs_d < DH
    stride_n = DH * 4

    off_j = pid_bkv * N * stride_n + j * stride_n + offs_d * 4
    ar = tl.load(A_ptr + off_j + 0, mask=mask_d, other=0.0)
    ai = tl.load(A_ptr + off_j + 1, mask=mask_d, other=0.0)
    aj = tl.load(A_ptr + off_j + 2, mask=mask_d, other=0.0)
    ak = tl.load(A_ptr + off_j + 3, mask=mask_d, other=0.0)

    arr = tl.load(Arot_ptr + off_j + 0, mask=mask_d, other=0.0)
    ari = tl.load(Arot_ptr + off_j + 1, mask=mask_d, other=0.0)
    arj = tl.load(Arot_ptr + off_j + 2, mask=mask_d, other=0.0)
    ark = tl.load(Arot_ptr + off_j + 3, mask=mask_d, other=0.0)

    vr = tl.load(V_ptr + off_j + 0, mask=mask_d, other=0.0)
    vi = tl.load(V_ptr + off_j + 1, mask=mask_d, other=0.0)
    vj = tl.load(V_ptr + off_j + 2, mask=mask_d, other=0.0)
    vk = tl.load(V_ptr + off_j + 3, mask=mask_d, other=0.0)

    dar = tl.zeros((BD,), dtype=tl.float32)
    dai = tl.zeros((BD,), dtype=tl.float32)
    daj = tl.zeros((BD,), dtype=tl.float32)
    dak = tl.zeros((BD,), dtype=tl.float32)

    darr = tl.zeros((BD,), dtype=tl.float32)
    dari = tl.zeros((BD,), dtype=tl.float32)
    darj = tl.zeros((BD,), dtype=tl.float32)
    dark = tl.zeros((BD,), dtype=tl.float32)

    dvr = tl.zeros((BD,), dtype=tl.float32)
    dvi = tl.zeros((BD,), dtype=tl.float32)
    dvj = tl.zeros((BD,), dtype=tl.float32)
    dvk = tl.zeros((BD,), dtype=tl.float32)

    for r in range(0, N_REP):
        pid_bh = b_idx * H + h_kv * N_REP + r
        for offset in range(0, W):
            t = j + offset
            if t < N:
                off_t = pid_bh * N * stride_n + t * stride_n + offs_d * 4
                br = tl.load(B_ptr + off_t + 0, mask=mask_d, other=0.0)
                bi = tl.load(B_ptr + off_t + 1, mask=mask_d, other=0.0)
                bj = tl.load(B_ptr + off_t + 2, mask=mask_d, other=0.0)
                bk = tl.load(B_ptr + off_t + 3, mask=mask_d, other=0.0)

                brr = tl.load(Brot_ptr + off_t + 0, mask=mask_d, other=0.0)
                bri = tl.load(Brot_ptr + off_t + 1, mask=mask_d, other=0.0)
                brj = tl.load(Brot_ptr + off_t + 2, mask=mask_d, other=0.0)
                brk = tl.load(Brot_ptr + off_t + 3, mask=mask_d, other=0.0)

                dyr = tl.load(dYnum_ptr + off_t + 0, mask=mask_d, other=0.0)
                dyi = tl.load(dYnum_ptr + off_t + 1, mask=mask_d, other=0.0)
                dyj = tl.load(dYnum_ptr + off_t + 2, mask=mask_d, other=0.0)
                dyk = tl.load(dYnum_ptr + off_t + 3, mask=mask_d, other=0.0)

                tau_t = tl.load(Tau_ptr + pid_bh * N + t)
                desum_t = tl.load(dEsum_ptr + pid_bh * N + t)

                z = tl.sum(brr * arr + bri * ari + brj * arj + brk * ark, axis=0) * SCALE - tau_t
                e = _spread_act_triton(z, beta)
                de_dz = _spread_act_bwd_triton(z, beta)

                wx = tl.sum(ar * bi - br * ai - (bj * ak - bk * aj), axis=0) * SCALE
                wy = tl.sum(ar * bj - br * aj - (bk * ai - bi * ak), axis=0) * SCALE
                wz = tl.sum(ar * bk - br * ak - (bi * aj - bj * ai), axis=0) * SCALE
                ur, ui, uj, uk = _qexp_safe_triton(wx, wy, wz)

                rr, ri, rj, rk = _qrot_triton(ur, ui, uj, uk, vr, vi, vj, vk)
                de = desum_t + tl.sum(dyr * rr + dyi * ri + dyj * rj + dyk * rk, axis=0)
                dlr = de * de_dz * SCALE

                darr += dlr * brr
                dari += dlr * bri
                darj += dlr * brj
                dark += dlr * brk

                drvr = e * dyr
                drvi = e * dyi
                drvj = e * dyj
                drvk = e * dyk

                # dv += R_{u*}(drv) = u* (x) drv (x) u
                dv_r, dv_i, dv_j, dv_k = _qrot_triton(ur, -ui, -uj, -uk, drvr, drvi, drvj, drvk)
                dvr += dv_r
                dvi += dv_i
                dvj += dv_j
                dvk += dv_k

                # du -> dw -> da += (-W) (x) b
                t1r = drvr * ur - drvi * ui - drvj * uj - drvk * uk
                t1i = drvr * ui + drvi * ur + drvj * uk - drvk * uj
                t1j = drvr * uj - drvi * uk + drvj * ur + drvk * ui
                t1k = drvr * uk + drvi * uj - drvj * ui + drvk * ur
                du1r = t1r * vr + t1i * vi + t1j * vj + t1k * vk
                du1i = -t1r * vi + t1i * vr - t1j * vk + t1k * vj
                du1j = -t1r * vj + t1i * vk + t1j * vr - t1k * vi
                du1k = -t1r * vk - t1i * vj + t1j * vi + t1k * vr

                t2r = drvr * ur + drvi * ui + drvj * uj + drvk * uk
                t2i = drvr * ui - drvi * ur - drvj * uk + drvk * uj
                t2j = drvr * uj + drvi * uk - drvj * ur - drvk * ui
                t2k = drvr * uk - drvi * uj + drvj * ui - drvk * ur
                du2r = t2r * vr - t2i * vi - t2j * vj - t2k * vk
                du2i = t2r * vi + t2i * vr + t2j * vk - t2k * vj
                du2j = t2r * vj - t2i * vk + t2j * vr + t2k * vi
                du2k = t2r * vk + t2i * vj - t2j * vi + t2k * vr

                dur = tl.sum(du1r + du2r, axis=0)
                dui = tl.sum(du1i + du2i, axis=0)
                duj = tl.sum(du1j + du2j, axis=0)
                duk = tl.sum(du1k + du2k, axis=0)

                dwx, dwy, dwz = _qexp_safe_bwd_triton(wx, wy, wz, dur, dui, duj, duk)
                # (-W) = (0, -Wx, -Wy, -Wz); da += (-W) (x) b
                nWx = -dwx * SCALE
                nWy = -dwy * SCALE
                nWz = -dwz * SCALE
                dar += -nWx * bi - nWy * bj - nWz * bk
                dai += nWx * br + nWy * bk - nWz * bj
                daj += -nWx * bk + nWy * br + nWz * bi
                dak += nWx * bj - nWy * bi + nWz * br

    tl.store(dA_ptr + off_j + 0, dar, mask=mask_d)
    tl.store(dA_ptr + off_j + 1, dai, mask=mask_d)
    tl.store(dA_ptr + off_j + 2, daj, mask=mask_d)
    tl.store(dA_ptr + off_j + 3, dak, mask=mask_d)

    tl.store(dArot_ptr + off_j + 0, darr, mask=mask_d)
    tl.store(dArot_ptr + off_j + 1, dari, mask=mask_d)
    tl.store(dArot_ptr + off_j + 2, darj, mask=mask_d)
    tl.store(dArot_ptr + off_j + 3, dark, mask=mask_d)

    tl.store(dV_ptr + off_j + 0, dvr, mask=mask_d)
    tl.store(dV_ptr + off_j + 1, dvi, mask=mask_d)
    tl.store(dV_ptr + off_j + 2, dvj, mask=mask_d)
    tl.store(dV_ptr + off_j + 3, dvk, mask=mask_d)


class _TritonQLocalWindowFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        b: torch.Tensor,        # (B, H, N, dh, 4)
        b_rot: torch.Tensor,    # (B, H, N, dh, 4)
        a: torch.Tensor,        # (B, H_kv, N, dh, 4)
        a_rot: torch.Tensor,    # (B, H_kv, N, dh, 4)
        v: torch.Tensor,        # (B, H_kv, N, dh, 4)
        tau_loc: torch.Tensor,  # (B, H, N)
        window_size: int,
        beta: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, h, n, dh, _ = b.shape
        h_kv = a.shape[1]
        n_rep = h // h_kv
        bd = triton.next_power_of_2(dh)
        scale = 1.0 / math.sqrt(4.0 * dh)

        b_f = b.float().contiguous()
        br_f = b_rot.float().contiguous()
        a_f = a.float().contiguous()
        ar_f = a_rot.float().contiguous()
        v_f = v.float().contiguous()
        tau_f = tau_loc.float().contiguous()

        y_num = torch.empty_like(b_f)
        e_sum = torch.empty((bsz, h, n), device=b_f.device, dtype=torch.float32)

        _qlocal_window_fwd_kernel[(bsz * h, n)](
            b_f, br_f, a_f, ar_f, v_f, tau_f,
            y_num, e_sum,
            N=n, beta=float(beta), W=window_size, DH=dh, BD=bd, H=h, N_REP=n_rep,
            SCALE=scale,
        )

        ctx.save_for_backward(b_f, br_f, a_f, ar_f, v_f, tau_f)
        ctx.meta = (bsz, h, h_kv, n, dh, bd, n_rep, window_size, scale, float(beta), b.dtype)
        return y_num.to(b.dtype), e_sum.to(b.dtype)

    @staticmethod
    def backward(ctx, dy_num, de_sum):
        b_f, br_f, a_f, ar_f, v_f, tau_f = ctx.saved_tensors
        bsz, h, h_kv, n, dh, bd, n_rep, w_size, scale, beta, orig_dtype = ctx.meta

        dy_f = dy_num.float().contiguous()
        de_f = de_sum.float().contiguous()

        db = torch.empty_like(b_f)
        dbr = torch.empty_like(br_f)
        dtau = torch.empty_like(tau_f)
        da = torch.empty_like(a_f)
        dar = torch.empty_like(ar_f)
        dv = torch.empty_like(v_f)

        _qlocal_window_bwd_q_kernel[(bsz * h, n)](
            b_f, br_f, a_f, ar_f, v_f, tau_f,
            dy_f, de_f, db, dbr, dtau,
            N=n, beta=beta, W=w_size, DH=dh, BD=bd, H=h, N_REP=n_rep,
            SCALE=scale,
        )
        _qlocal_window_bwd_kv_kernel[(bsz * h_kv, n)](
            b_f, br_f, a_f, ar_f, v_f, tau_f,
            dy_f, de_f, da, dar, dv,
            N=n, beta=beta, W=w_size, DH=dh, BD=bd, H=h, N_REP=n_rep,
            SCALE=scale,
        )
        return (
            db.to(orig_dtype),
            dbr.to(orig_dtype),
            da.to(orig_dtype),
            dar.to(orig_dtype),
            dv.to(orig_dtype),
            dtau.to(orig_dtype),
            None,
            None,
        )


@triton.jit
def _qlocal_window_norot_fwd_kernel(
    Brot_ptr, Arot_ptr, V_ptr, Tau_ptr,
    Ynum_ptr, Esum_ptr,
    N, beta, W: tl.constexpr, DH: tl.constexpr, BD: tl.constexpr,
    H: tl.constexpr, N_REP: tl.constexpr,
    SCALE: tl.constexpr,
):
    """Fast rotation-free Tier-2 Local Window forward (no un-rotated B/A loads, no qexp/qrot)."""
    pid_bh = tl.program_id(0)
    t = tl.program_id(1)

    b_idx = pid_bh // H
    h_idx = pid_bh % H
    h_kv = h_idx // N_REP
    H_kv = H // N_REP
    pid_bkv = b_idx * H_kv + h_kv

    offs_d = tl.arange(0, BD)
    mask_d = offs_d < DH
    stride_n = DH * 4

    base_q = pid_bh * N * stride_n + t * stride_n + offs_d * 4
    brr = tl.load(Brot_ptr + base_q + 0, mask=mask_d, other=0.0)
    bri = tl.load(Brot_ptr + base_q + 1, mask=mask_d, other=0.0)
    brj = tl.load(Brot_ptr + base_q + 2, mask=mask_d, other=0.0)
    brk = tl.load(Brot_ptr + base_q + 3, mask=mask_d, other=0.0)

    tau_t = tl.load(Tau_ptr + pid_bh * N + t)

    yr_acc = tl.zeros((BD,), dtype=tl.float32)
    yi_acc = tl.zeros((BD,), dtype=tl.float32)
    yj_acc = tl.zeros((BD,), dtype=tl.float32)
    yk_acc = tl.zeros((BD,), dtype=tl.float32)
    esum = 0.0

    base_kv = pid_bkv * N * stride_n
    for k in range(0, W):
        j = t - (W - 1) + k
        if j >= 0:
            off_j = base_kv + j * stride_n + offs_d * 4
            arr = tl.load(Arot_ptr + off_j + 0, mask=mask_d, other=0.0)
            ari = tl.load(Arot_ptr + off_j + 1, mask=mask_d, other=0.0)
            arj = tl.load(Arot_ptr + off_j + 2, mask=mask_d, other=0.0)
            ark = tl.load(Arot_ptr + off_j + 3, mask=mask_d, other=0.0)

            loc_re = tl.sum(brr * arr + bri * ari + brj * arj + brk * ark, axis=0) * SCALE
            e = _spread_act_triton(loc_re - tau_t, beta)
            esum += e

            vr = tl.load(V_ptr + off_j + 0, mask=mask_d, other=0.0)
            vi = tl.load(V_ptr + off_j + 1, mask=mask_d, other=0.0)
            vj = tl.load(V_ptr + off_j + 2, mask=mask_d, other=0.0)
            vk = tl.load(V_ptr + off_j + 3, mask=mask_d, other=0.0)

            yr_acc += e * vr
            yi_acc += e * vi
            yj_acc += e * vj
            yk_acc += e * vk

    tl.store(Ynum_ptr + base_q + 0, yr_acc, mask=mask_d)
    tl.store(Ynum_ptr + base_q + 1, yi_acc, mask=mask_d)
    tl.store(Ynum_ptr + base_q + 2, yj_acc, mask=mask_d)
    tl.store(Ynum_ptr + base_q + 3, yk_acc, mask=mask_d)
    tl.store(Esum_ptr + pid_bh * N + t, esum)


@triton.jit
def _qlocal_window_norot_bwd_q_kernel(
    Brot_ptr, Arot_ptr, V_ptr, Tau_ptr,
    dYnum_ptr, dEsum_ptr,
    dBrot_ptr, dTau_ptr,
    N, beta, W: tl.constexpr, DH: tl.constexpr, BD: tl.constexpr,
    H: tl.constexpr, N_REP: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    t = tl.program_id(1)
    b_idx = pid_bh // H
    h_idx = pid_bh % H
    h_kv = h_idx // N_REP
    H_kv = H // N_REP
    pid_bkv = b_idx * H_kv + h_kv

    offs_d = tl.arange(0, BD)
    mask_d = offs_d < DH
    stride_n = DH * 4
    base_q = pid_bh * N * stride_n + t * stride_n + offs_d * 4

    brr = tl.load(Brot_ptr + base_q + 0, mask=mask_d, other=0.0)
    bri = tl.load(Brot_ptr + base_q + 1, mask=mask_d, other=0.0)
    brj = tl.load(Brot_ptr + base_q + 2, mask=mask_d, other=0.0)
    brk = tl.load(Brot_ptr + base_q + 3, mask=mask_d, other=0.0)
    tau_t = tl.load(Tau_ptr + pid_bh * N + t)

    dyr = tl.load(dYnum_ptr + base_q + 0, mask=mask_d, other=0.0)
    dyi = tl.load(dYnum_ptr + base_q + 1, mask=mask_d, other=0.0)
    dyj = tl.load(dYnum_ptr + base_q + 2, mask=mask_d, other=0.0)
    dyk = tl.load(dYnum_ptr + base_q + 3, mask=mask_d, other=0.0)
    desum = tl.load(dEsum_ptr + pid_bh * N + t)

    dbrr = tl.zeros((BD,), dtype=tl.float32)
    dbri = tl.zeros((BD,), dtype=tl.float32)
    dbrj = tl.zeros((BD,), dtype=tl.float32)
    dbrk = tl.zeros((BD,), dtype=tl.float32)
    dtau = 0.0

    base_kv = pid_bkv * N * stride_n
    for k in range(0, W):
        j = t - (W - 1) + k
        if j >= 0:
            off_j = base_kv + j * stride_n + offs_d * 4
            arr = tl.load(Arot_ptr + off_j + 0, mask=mask_d, other=0.0)
            ari = tl.load(Arot_ptr + off_j + 1, mask=mask_d, other=0.0)
            arj = tl.load(Arot_ptr + off_j + 2, mask=mask_d, other=0.0)
            ark = tl.load(Arot_ptr + off_j + 3, mask=mask_d, other=0.0)

            vr = tl.load(V_ptr + off_j + 0, mask=mask_d, other=0.0)
            vi = tl.load(V_ptr + off_j + 1, mask=mask_d, other=0.0)
            vj = tl.load(V_ptr + off_j + 2, mask=mask_d, other=0.0)
            vk = tl.load(V_ptr + off_j + 3, mask=mask_d, other=0.0)

            loc_re = tl.sum(brr * arr + bri * ari + brj * arj + brk * ark, axis=0) * SCALE
            de = tl.sum(dyr * vr + dyi * vi + dyj * vj + dyk * vk, axis=0) + desum
            dz = de * _spread_act_bwd_triton(loc_re - tau_t, beta)

            dtau -= dz
            coeff = dz * SCALE
            dbrr += coeff * arr
            dbri += coeff * ari
            dbrj += coeff * arj
            dbrk += coeff * ark

    tl.store(dBrot_ptr + base_q + 0, dbrr, mask=mask_d)
    tl.store(dBrot_ptr + base_q + 1, dbri, mask=mask_d)
    tl.store(dBrot_ptr + base_q + 2, dbrj, mask=mask_d)
    tl.store(dBrot_ptr + base_q + 3, dbrk, mask=mask_d)
    tl.store(dTau_ptr + pid_bh * N + t, dtau)


@triton.jit
def _qlocal_window_norot_bwd_kv_kernel(
    Brot_ptr, Arot_ptr, V_ptr, Tau_ptr,
    dYnum_ptr, dEsum_ptr,
    dArot_ptr, dV_ptr,
    N, beta, W: tl.constexpr, DH: tl.constexpr, BD: tl.constexpr,
    H: tl.constexpr, N_REP: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid_bkv = tl.program_id(0)
    j = tl.program_id(1)
    H_kv = H // N_REP
    b_idx = pid_bkv // H_kv
    h_kv = pid_bkv % H_kv

    offs_d = tl.arange(0, BD)
    mask_d = offs_d < DH
    stride_n = DH * 4
    off_j = pid_bkv * N * stride_n + j * stride_n + offs_d * 4

    arr = tl.load(Arot_ptr + off_j + 0, mask=mask_d, other=0.0)
    ari = tl.load(Arot_ptr + off_j + 1, mask=mask_d, other=0.0)
    arj = tl.load(Arot_ptr + off_j + 2, mask=mask_d, other=0.0)
    ark = tl.load(Arot_ptr + off_j + 3, mask=mask_d, other=0.0)

    vr = tl.load(V_ptr + off_j + 0, mask=mask_d, other=0.0)
    vi = tl.load(V_ptr + off_j + 1, mask=mask_d, other=0.0)
    vj = tl.load(V_ptr + off_j + 2, mask=mask_d, other=0.0)
    vk = tl.load(V_ptr + off_j + 3, mask=mask_d, other=0.0)

    darr = tl.zeros((BD,), dtype=tl.float32)
    dari = tl.zeros((BD,), dtype=tl.float32)
    darj = tl.zeros((BD,), dtype=tl.float32)
    dark = tl.zeros((BD,), dtype=tl.float32)
    dvr = tl.zeros((BD,), dtype=tl.float32)
    dvi = tl.zeros((BD,), dtype=tl.float32)
    dvj = tl.zeros((BD,), dtype=tl.float32)
    dvk = tl.zeros((BD,), dtype=tl.float32)

    for rep in range(0, N_REP):
        h_idx = h_kv * N_REP + rep
        pid_bh = b_idx * H + h_idx
        for k in range(0, W):
            t = j + k
            if t < N:
                base_q = pid_bh * N * stride_n + t * stride_n + offs_d * 4
                brr = tl.load(Brot_ptr + base_q + 0, mask=mask_d, other=0.0)
                bri = tl.load(Brot_ptr + base_q + 1, mask=mask_d, other=0.0)
                brj = tl.load(Brot_ptr + base_q + 2, mask=mask_d, other=0.0)
                brk = tl.load(Brot_ptr + base_q + 3, mask=mask_d, other=0.0)
                tau_t = tl.load(Tau_ptr + pid_bh * N + t)

                dyr = tl.load(dYnum_ptr + base_q + 0, mask=mask_d, other=0.0)
                dyi = tl.load(dYnum_ptr + base_q + 1, mask=mask_d, other=0.0)
                dyj = tl.load(dYnum_ptr + base_q + 2, mask=mask_d, other=0.0)
                dyk = tl.load(dYnum_ptr + base_q + 3, mask=mask_d, other=0.0)
                desum = tl.load(dEsum_ptr + pid_bh * N + t)

                loc_re = tl.sum(brr * arr + bri * ari + brj * arj + brk * ark, axis=0) * SCALE
                e = _spread_act_triton(loc_re - tau_t, beta)
                de = tl.sum(dyr * vr + dyi * vi + dyj * vj + dyk * vk, axis=0) + desum
                dz = de * _spread_act_bwd_triton(loc_re - tau_t, beta)

                dvr += e * dyr
                dvi += e * dyi
                dvj += e * dyj
                dvk += e * dyk

                coeff = dz * SCALE
                darr += coeff * brr
                dari += coeff * bri
                darj += coeff * brj
                dark += coeff * brk

    tl.store(dArot_ptr + off_j + 0, darr, mask=mask_d)
    tl.store(dArot_ptr + off_j + 1, dari, mask=mask_d)
    tl.store(dArot_ptr + off_j + 2, darj, mask=mask_d)
    tl.store(dArot_ptr + off_j + 3, dark, mask=mask_d)
    tl.store(dV_ptr + off_j + 0, dvr, mask=mask_d)
    tl.store(dV_ptr + off_j + 1, dvi, mask=mask_d)
    tl.store(dV_ptr + off_j + 2, dvj, mask=mask_d)
    tl.store(dV_ptr + off_j + 3, dvk, mask=mask_d)


class _TritonQLocalNoRotFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b_rot, a_rot, v, tau_loc, window_size: int, beta: float):
        bsz, h, n, dh, _ = b_rot.shape
        h_kv = a_rot.shape[1]
        n_rep = h // h_kv
        bd = triton.next_power_of_2(dh)
        scale = 1.0 / math.sqrt(4.0 * dh)

        br_f = b_rot.float().contiguous()
        ar_f = a_rot.float().contiguous()
        v_f = v.float().contiguous()
        tau_f = tau_loc.float().contiguous()

        y_num = torch.empty_like(br_f)
        e_sum = torch.empty((bsz, h, n), device=br_f.device, dtype=torch.float32)

        _qlocal_window_norot_fwd_kernel[(bsz * h, n)](
            br_f, ar_f, v_f, tau_f,
            y_num, e_sum,
            N=n, beta=float(beta), W=window_size, DH=dh, BD=bd, H=h, N_REP=n_rep,
            SCALE=scale,
        )
        ctx.save_for_backward(br_f, ar_f, v_f, tau_f)
        ctx.meta = (bsz, h, h_kv, n, dh, bd, n_rep, window_size, scale, float(beta), b_rot.dtype)
        return y_num.to(b_rot.dtype), e_sum.to(b_rot.dtype)

    @staticmethod
    def backward(ctx, dy_num, de_sum):
        br_f, ar_f, v_f, tau_f = ctx.saved_tensors
        bsz, h, h_kv, n, dh, bd, n_rep, w_size, scale, beta, orig_dtype = ctx.meta
        dy_f = dy_num.float().contiguous()
        de_f = de_sum.float().contiguous()

        dbr = torch.empty_like(br_f)
        dtau = torch.empty_like(tau_f)
        dar = torch.empty_like(ar_f)
        dv = torch.empty_like(v_f)

        _qlocal_window_norot_bwd_q_kernel[(bsz * h, n)](
            br_f, ar_f, v_f, tau_f, dy_f, de_f, dbr, dtau,
            N=n, beta=beta, W=w_size, DH=dh, BD=bd, H=h, N_REP=n_rep, SCALE=scale,
        )
        _qlocal_window_norot_bwd_kv_kernel[(bsz * h_kv, n)](
            br_f, ar_f, v_f, tau_f, dy_f, de_f, dar, dv,
            N=n, beta=beta, W=w_size, DH=dh, BD=bd, H=h, N_REP=n_rep, SCALE=scale,
        )
        return dbr.to(orig_dtype), dar.to(orig_dtype), dv.to(orig_dtype), dtau.to(orig_dtype), None, None


def triton_qlocal_window(
    b: torch.Tensor,
    b_rot: torch.Tensor,
    a: torch.Tensor,
    a_rot: torch.Tensor,
    v: torch.Tensor,
    tau_loc: torch.Tensor,
    window_size: int,
    beta: float,
    use_rotation: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton Tier-2 Local Window entry point (CUDA, dh <= 64)."""
    if not use_rotation:
        return _TritonQLocalNoRotFn.apply(b_rot, a_rot, v, tau_loc, window_size, beta)
    return _TritonQLocalWindowFn.apply(b, b_rot, a, a_rot, v, tau_loc, window_size, beta)
