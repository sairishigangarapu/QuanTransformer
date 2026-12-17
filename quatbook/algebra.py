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


class QLinear(nn.Module):
    """Quaternion Linear layer: H^{d_in} -> H^{d_out} with 4x parameter sharing."""

    def __init__(
        self, d_in: int, d_out: int, bias: bool = False, init_scale: float = 1.0
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.weight = nn.Parameter(init_quaternion_weight(d_out, d_in, scale=init_scale))
        if bias:
            self.bias = nn.Parameter(torch.zeros(d_out, 4))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., d_in, 4) -> (..., d_out, 4)."""
        wr, wi, wj, wk = self.weight.unbind(-1)
        xr, xi, xj, xk = x.unbind(-1)
        yr = xr @ wr.T - xi @ wi.T - xj @ wj.T - xk @ wk.T
        yi = xr @ wi.T + xi @ wr.T + xj @ wk.T - xk @ wj.T
        yj = xr @ wj.T - xi @ wk.T + xj @ wr.T + xk @ wi.T
        yk = xr @ wk.T + xi @ wj.T - xj @ wi.T + xk @ wr.T
        y = torch.stack((yr, yi, yj, yk), dim=-1)
        if self.bias is not None:
            y = y + self.bias
        return y

    def forward_real_only(self, x: torch.Tensor) -> torch.Tensor:
        """Compute only Re(W (x) x) -> (..., d_out) at 1/4 FLOPs (used in Q-SwiGLU)."""
        wr, wi, wj, wk = self.weight.unbind(-1)
        xr, xi, xj, xk = x.unbind(-1)
        yr = xr @ wr.T - xi @ wi.T - xj @ wj.T - xk @ wk.T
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

    def forward(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        """x: (B, H, N, dh, 4) -> (B, H, N, dh, 4)."""
        n = x.shape[2]
        pos = torch.arange(pos_offset, pos_offset + n, device=x.device, dtype=self.freqs.dtype)
        omega = (pos[:, None] * self.freqs[None, :]).unsqueeze(-1) * self.axes[None, :, :]
        r = qexp_safe(omega).to(dtype=x.dtype).view(1, 1, n, self.head_dim, 4)
        return qrot(r, x)
