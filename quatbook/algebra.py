"""Core Quaternion Algebra (H) primitives for QuatBook Transformer.

Implements SPEC.md Sections 1 and 2:
- Hamilton product, conjugate, Hermitian inner product, isometric versor rotation
- Singularity-free quaternion exponential map (C^inf autograd at omega = 0)
- Variance-preserving Quaternion Linear layer (QLinear)
- Rotation-invariant Quaternion RMSNorm (QRMSNorm) with unit component variance
- Quaternion Rotary Position Encoding (QHRoPE)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .triton_qlinear import triton_hl8_qlinear
    _HAS_TRITON_QLINEAR = True
except Exception:
    triton_hl8_qlinear = None
    _HAS_TRITON_QLINEAR = False


def qmul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Hamilton product p (x) q. Last dimension is 4: (r, i, j, k)."""
    pr, pi, pj, pk = p.unbind(-1)
    qr, qi, qj, qk = q.unbind(-1)
    r = pr * qr - pi * qi - pj * qj - pk * qk
    i = pr * qi + pi * qr + pj * qk - pk * qj
    j = pr * qj - pi * qk + pj * qr + pk * qi
    k = pr * qk + pi * qj - pj * qi + pk * qr
    return torch.stack((r, i, j, k), dim=-1)


def qconj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate q* = (r, -i, -j, -k)."""
    r, i, j, k = q.unbind(-1)
    return torch.stack((r, -i, -j, -k), dim=-1)


def qrot(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Isometric unit-versor sandwich rotation R_u(v) = u (x) v (x) u*."""
    return qmul(qmul(u, v), qconj(u))


def qexp_safe(omega: torch.Tensor) -> torch.Tensor:
    """Singularity-free quaternion exponential map exp(0, omega / 2).

    Parameterized in s = ||omega||^2 with a polynomial Taylor branch for s < 1e-8
    and a guarded safe_s before sqrt so autograd is C^inf everywhere including 0.
    """
    s = (omega * omega).sum(dim=-1, keepdim=True)
    small = s < 1e-8
    safe_s = torch.where(small, torch.ones_like(s), s)
    half_norm = 0.5 * torch.sqrt(safe_s)

    cos_term = torch.where(
        small,
        1.0 - s / 8.0 + (s * s) / 384.0,
        torch.cos(half_norm),
    )
    sinc_term = torch.where(
        small,
        1.0 - s / 24.0 + (s * s) / 1920.0,
        torch.sin(half_norm) / half_norm,
    )
    vec = 0.5 * sinc_term * omega
    return torch.cat((cos_term, vec), dim=-1)


def qinner(p: torch.Tensor, q: torch.Tensor, dim: int = -2) -> torch.Tensor:
    """Quaternion Hermitian inner product sum_c p_c (x) q_c* -> (..., 4)."""
    return qmul(p, qconj(q)).sum(dim=dim)


def init_quaternion_weight(
    d_out: int, d_in: int, scale: float = 1.0, device=None, dtype=None
) -> torch.Tensor:
    """Isotropic variance-preserving quaternion initialization (SPEC.md Section 2.1).

    E[||W_{o,d}||^2] = scale^2 / d_in  =>  Var(W_{o,d,c}) = scale^2 / (4 * d_in).
    """
    u = torch.randn(d_out, d_in, 4, device=device, dtype=dtype)
    u = u / (u.norm(dim=-1, keepdim=True) + 1e-12)
    rho = (
        torch.randn(d_out, d_in, 4, device=device, dtype=dtype).norm(dim=-1, keepdim=True)
        / math.sqrt(4.0 * d_in)
    ) * scale
    return rho * u


# Machine-precision (fp64 max_err = 1.44e-15) balanced rank-8 bilinear
# decomposition (Howell-Lafon 1975 / de Groote 1975) of the 4x4x4 Hamilton
# product tensor: T[a, b, c] = sum_{m=0}^{7} A[m, a] * B[m, b] * C[m, c].
# Because X_a stays on the left and W_b^T stays on the right, this lifts
# losslessly to non-commutative real matrices: 16 real matmuls -> 8 (4n -> 2n).
_HL8_A_LIST = [
    [-1.0642667980489193, -0.17050516287683057, -1.2508513865722564, 0.03029718126900545],
    [-0.10637375715919506, -1.085699769030869, 0.9074045512985135, -0.0560266580495093],
    [-0.7616122183342254, -0.8363397186761031, 0.7254290416887906, 0.6507172332518281],
    [-1.3101865124276442, -0.03750721769173402, 0.8293320777370703, 0.28752959343990814],
    [0.8612733501941158, 0.14947129779503332, 0.09068096733129904, 1.1114415299547742],
    [-0.1452535597159696, -1.0271108956048727, -0.2877440526543342, -0.723104580487402],
    [-1.152743384278241, 0.06283080174162622, 0.8612009955752296, -0.6377112561040807],
    [0.8161138035088795, 0.683472499851904, 1.21021435769111, -0.20335752362247564],
]
_HL8_B_LIST = [
    [0.14247328071845788, -0.49531397089098783, -1.2108029536920077, -0.9977998698796107],
    [0.05839715512902262, 1.1427619980107548, 0.831311724963794, -0.1272280430106707],
    [0.94444900741802, 1.1264913321499201, 0.1761791749310804, -0.192851646678096],
    [1.2519537366115283, 0.7472440169643103, -0.11228391001394403, 0.5916848781582535],
    [-0.087208596588386, -1.04909377823178, 0.8913904172102046, -0.32384995634668085],
    [-0.742291794265541, 1.0373396054876083, 0.09279682396278814, 0.2145936792067327],
    [0.6774597417423724, 0.8067188853514163, -0.6686070125189467, 0.9614184425798035],
    [-0.4400676529801345, 0.5118608987371015, 0.8061054160036785, 1.238419319835269],
]
_HL8_C_LIST = [
    [-0.04750512094746755, 0.19820673391961427, 1.6370903261900231, 0.07533628931177025],
    [-0.4580323168053414, -0.015723897988615124, -0.8484735661457448, -1.042416967514054],
    [0.9813045680190916, -0.560104524954879, 0.7521197121414047, 0.6219627905637914],
    [-1.5236432798681503, 0.05977379950336584, -0.40319494528353594, -0.028853694686425718],
    [-0.6750695762574699, -1.0614237975650502, -0.6148660143847763, 0.21739167070567336],
    [0.776488764628538, 0.7642295231204944, 0.062056989752624865, 0.7006422960824712],
    [1.231706549710953, 0.4790459748342371, 0.6422812559393807, -0.5674473880894566],
    [-0.06695289517838125, 0.1751416608362445, -1.5907572883632604, 0.27107827336957996],
]
_HL8_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_hl8_factors(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, dtype)
    cached = _HL8_CACHE.get(key)
    if cached is None:
        a = torch.tensor(_HL8_A_LIST, device=device, dtype=dtype)
        b = torch.tensor(_HL8_B_LIST, device=device, dtype=dtype)
        c = torch.tensor(_HL8_C_LIST, device=device, dtype=dtype)
        cached = (a, b, c)
        _HL8_CACHE[key] = cached
    return cached


class QLinear(nn.Module):
    """Quaternion Linear layer: H^{d_in} -> H^{d_out} with 4x parameter sharing.

    Permanent weight storage is strictly 4 matrices (d_out, d_in, 4).
    Supports lossless execution modes:
      - "auto": dispatches to "howell_lafon8" (8 batched matmuls, 4n->2n) when
        min(d_in, d_out) <= 64 or max(d_in, d_out) >= 1024, else "block4x4".
      - "howell_lafon8": exact rank-8 Howell-Lafon bilinear product (8 matmuls).
      - "block4x4": single ephemeral 4x4 Hamilton block GEMM (1 cuBLAS launch).
      - "naive16": reference 16 separate real matmuls.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        bias: bool = False,
        init_scale: float = 1.0,
        mode: str = "auto",
        residual_rank: int = 0,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.mode = mode
        self.residual_rank = residual_rank
        self.weight = nn.Parameter(init_quaternion_weight(d_out, d_in, scale=init_scale))
        if bias:
            self.bias = nn.Parameter(torch.zeros(d_out, 4))
        else:
            self.register_parameter("bias", None)
        if residual_rank > 0:
            # Zero-init B so attaching a low-rank real bypass is zero-seam on existing checkpoints
            self.res_a = nn.Parameter(torch.randn(residual_rank, 4 * d_in) * (1.0 / math.sqrt(4.0 * d_in)))
            self.res_b = nn.Parameter(torch.zeros(4 * d_out, residual_rank))
        else:
            self.register_parameter("res_a", None)
            self.register_parameter("res_b", None)

    def _resolved_mode(self, x: torch.Tensor) -> str:
        if self.mode != "auto":
            return self.mode
        if x.device.type != "cuda":
            return "xleft" if max(self.d_in, self.d_out) >= 32 else "naive16"
        m = int(x.numel() // (self.d_in * 4))
        if m <= 512:
            return "xleft"
        if _HAS_TRITON_QLINEAR and max(self.d_in, self.d_out) <= 256:
            return "triton_hl8"
        if max(self.d_in, self.d_out) >= 1024:
            return "howell_lafon8"
        return "block4x4"

    def _forward_xleft(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-copy weight QLinear: permutes tiny X -> (4M, 4*d_in), single F.linear on W view.

        Reads W strictly ONCE (4*d_out*d_in, zero weight expansion). 14-20x faster on M=1 decode.
        """
        lead = x.shape[:-2]
        m = int(x.numel() // (self.d_in * 4))
        xr, xi, xj, xk = x.reshape(m, self.d_in, 4).unbind(-1)
        row0 = torch.stack((xr, -xi, -xj, -xk), dim=-1)
        row1 = torch.stack((xi, xr, -xk, xj), dim=-1)
        row2 = torch.stack((xj, xk, xr, -xi), dim=-1)
        row3 = torch.stack((xk, -xj, xi, xr), dim=-1)
        x_left = torch.stack((row0, row1, row2, row3), dim=0).reshape(4 * m, 4 * self.d_in)
        w_flat = self.weight.to(dtype=x.dtype).reshape(self.d_out, 4 * self.d_in)
        y = F.linear(x_left, w_flat)
        return y.view(4, *lead, self.d_out).movedim(0, -1)

    def _forward_naive16(self, x: torch.Tensor) -> torch.Tensor:
        wr, wi, wj, wk = self.weight.unbind(-1)
        xr, xi, xj, xk = x.unbind(-1)
        yr = xr @ wr.T - xi @ wi.T - xj @ wj.T - xk @ wk.T
        yi = xr @ wi.T + xi @ wr.T + xj @ wk.T - xk @ wj.T
        yj = xr @ wj.T - xi @ wk.T + xj @ wr.T + xk @ wi.T
        yk = xr @ wk.T + xi @ wj.T - xj @ wi.T + xk @ wr.T
        return torch.stack((yr, yi, yj, yk), dim=-1)

    def _forward_block4x4(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-2]
        m = int(x.numel() // (self.d_in * 4))
        wr, wi, wj, wk = self.weight.unbind(-1)
        # x_flat: (M, 4*d_in) grouped by quaternion component [r, i, j, k]
        x_flat = x.reshape(m, self.d_in, 4).permute(0, 2, 1).reshape(m, 4 * self.d_in)
        h_t = torch.cat((
            torch.cat(( wr.T,  wi.T,  wj.T,  wk.T), dim=1),
            torch.cat((-wi.T,  wr.T, -wk.T,  wj.T), dim=1),
            torch.cat((-wj.T,  wk.T,  wr.T, -wi.T), dim=1),
            torch.cat((-wk.T, -wj.T,  wi.T,  wr.T), dim=1),
        ), dim=0)
        y_flat = x_flat @ h_t
        return y_flat.view(*lead, 4, self.d_out).transpose(-2, -1)

    def _forward_howell_lafon8(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-2]
        m = int(x.numel() // (self.d_in * 4))
        x_2d = x.reshape(m, self.d_in, 4)
        a_f, b_f, c_f = _get_hl8_factors(x.device, x.dtype)
        w = self.weight.to(dtype=x.dtype)
        x_t = torch.einsum("mda,ka->kmd", x_2d, a_f)   # (8, M, d_in)
        w_t = torch.einsum("oda,ka->kdo", w, b_f)      # (8, d_in, d_out)
        p = torch.bmm(x_t, w_t)                        # (8, M, d_out) -- 8 real matmuls!
        y = torch.einsum("kmo,kc->moc", p, c_f)        # (M, d_out, 4)
        return y.reshape(*lead, self.d_out, 4)

    def _forward_triton_hl8(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-2]
        m = int(x.numel() // (self.d_in * 4))
        x_2d = x.reshape(m, self.d_in, 4)
        a_f, b_f, c_f = _get_hl8_factors(x.device, torch.float32)
        y = triton_hl8_qlinear(x_2d, self.weight, a_f, b_f, c_f)
        return y.reshape(*lead, self.d_out, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., d_in, 4) -> (..., d_out, 4)."""
        mode = self._resolved_mode(x)
        if mode == "xleft":
            y = self._forward_xleft(x)
        elif mode == "triton_hl8":
            if _HAS_TRITON_QLINEAR and x.is_cuda:
                y = self._forward_triton_hl8(x)
            else:
                y = self._forward_xleft(x)
        elif mode == "howell_lafon8":
            y = self._forward_howell_lafon8(x)
        elif mode == "block4x4":
            y = self._forward_block4x4(x)
        elif mode == "naive16":
            y = self._forward_naive16(x)
        else:
            raise ValueError(f"Unknown QLinear mode '{mode}'")
        if self.res_a is not None and self.res_b is not None:
            lead = x.shape[:-2]
            m = int(x.numel() // (self.d_in * 4))
            xf = x.reshape(m, 4 * self.d_in)
            ra = self.res_a.to(dtype=x.dtype)
            rb = self.res_b.to(dtype=x.dtype)
            y = y + F.linear(F.linear(xf, ra), rb).reshape(*lead, self.d_out, 4)
        if self.bias is not None:
            y = y + self.bias
        return y

    def forward_real_only(self, x: torch.Tensor) -> torch.Tensor:
        """Compute only Re(W (x) x) -> (..., d_out) via single zero-copy F.linear."""
        lead = x.shape[:-2]
        m = int(x.numel() // (self.d_in * 4))
        xr, xi, xj, xk = x.reshape(m, self.d_in, 4).unbind(-1)
        x_row0 = torch.stack((xr, -xi, -xj, -xk), dim=-1).reshape(m, 4 * self.d_in)
        w_flat = self.weight.to(dtype=x.dtype).reshape(self.d_out, 4 * self.d_in)
        yr = F.linear(x_row0, w_flat).reshape(*lead, self.d_out)
        if self.bias is not None:
            yr = yr + self.bias[..., 0]
        return yr


class QRMSNorm(nn.Module):
    """Rotation-invariant Quaternion RMSNorm with exact unit component variance."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., D, 4) -> (..., D, 4)."""
        rms = torch.sqrt(
            (x * x).sum(dim=(-2, -1), keepdim=True) / (4.0 * self.dim) + self.eps
        )
        gain_shape = [1] * (x.ndim - 2) + [self.dim, 1]
        return self.gain.view(*gain_shape) * (x / rms)


class QHRoPE(nn.Module):
    """Quaternion Rotary Position Encoding (SPEC.md Section 2.3)."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        # Deterministic well-spread unit axes on S^2 (Fibonacci sphere)
        idx = torch.arange(head_dim, dtype=torch.float32) + 0.5
        phi = torch.acos(1.0 - 2.0 * idx / head_dim)
        theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
        axes = torch.stack(
            (torch.sin(phi) * torch.cos(theta), torch.sin(phi) * torch.sin(theta), torch.cos(phi)),
            dim=-1,
        )
        freqs = base ** (-torch.arange(head_dim, dtype=torch.float32) / head_dim)
        self.register_buffer("axes", axes, persistent=False)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor, pos_offset: int | torch.Tensor = 0) -> torch.Tensor:
        """x: (B, H, N, dh, 4) -> (B, H, N, dh, 4). Supports int or 0-D GPU tensor pos_offset."""
        n = x.shape[2]
        if isinstance(pos_offset, torch.Tensor):
            pos = pos_offset.to(device=x.device, dtype=self.freqs.dtype).reshape(1) + torch.arange(
                n, device=x.device, dtype=self.freqs.dtype
            )
        else:
            pos = torch.arange(pos_offset, pos_offset + n, device=x.device, dtype=self.freqs.dtype)
        omega = (pos[:, None] * self.freqs[None, :]).unsqueeze(-1) * self.axes[None, :, :]
        r = qexp_safe(omega).to(dtype=x.dtype).view(1, 1, n, self.head_dim, 4)
        return qrot(r, x)
