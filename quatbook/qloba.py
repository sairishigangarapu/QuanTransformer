"""Two-Tier Quaternion Delta-Rule Limit-Order-Book Attention (Q-DeltaLOB).

Features:
- Tier 1: Global Quaternion Cancel-and-Replace Order Book (Q-DeltaLOB)
  * Exact Chunkwise WY-Representation parallel algorithm (chunk size C=32):
    intra-chunk operations run via batched matmuls + triangular solve across all
    chunks in parallel; only chunk boundaries propagate sequentially (N/C steps).
  * O(N (d_h^2 + C d_h)) linear time, O(d_h^2) constant decode memory.
- Tier 2: Local Top-of-Book Window (W recent tokens, O(N W d_h) via unfold).
- Grouped-Book Attention (GBA / GQA): n_heads Bid heads share n_kv_heads Order Books.
- Unified Spread-Gated Clearinghouse with No-Fill Cash Reserve (eps0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .algebra import QHRoPE, QLinear, qconj, qexp_safe, qinner, qrot

try:
    from .triton_qloba import triton_qdeltalob
    from .triton_local import triton_qlocal_window
    _HAS_TRITON = True
except Exception:
    triton_qdeltalob = None
    triton_qlocal_window = None
    _HAS_TRITON = False


def _qright_mat(x: torch.Tensor) -> torch.Tensor:
    """Right-Hamilton multiplication matrix R(x) such that p @ R(x) == p (x) x.

    x: (..., 4) -> (..., 4, 4).
    """
    r, i, j, k = x.unbind(-1)
    row0 = torch.stack((r, i, j, k), dim=-1)
    row1 = torch.stack((-i, r, -k, j), dim=-1)
    row2 = torch.stack((-j, k, r, -i), dim=-1)
    row3 = torch.stack((-k, -j, i, r), dim=-1)
    return torch.stack((row0, row1, row2, row3), dim=-2)


def qmatvec(S: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Single-matmul quaternion matrix-vector product (S (x) x)_i = sum_j S_{i,j} (x) x_j.

    S: (..., dh, dh, 4), x: (..., dh, 4) -> (..., dh, 4).
    """
    *lead, dh, _, _ = S.shape
    rx = _qright_mat(x).reshape(*lead, dh * 4, 4)
    return torch.matmul(S.reshape(*lead, dh, dh * 4), rx)


def qouter_conj(v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Single-matmul quaternion outer product (v (x) a*)_{i,j} = v_i (x) a_j*.

    v: (..., dh, 4), a: (..., dh, 4) -> (..., dh, dh, 4).
    """
    *lead, dh, _ = v.shape
    ra_conj = _qright_mat(qconj(a)).transpose(-3, -2).reshape(*lead, 4, dh * 4)
    return torch.matmul(v, ra_conj).reshape(*lead, dh, dh, 4)


def _qchunk_apply_right(X: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Apply quaternion matrix M (..., C, C, 4) on the RIGHT to X (..., C, dh, 4):
    Y_t = sum_j X_j (x) M_{t, j}.
    """
    *lead, c_len, dh, _ = X.shape
    # R(M_{t,j}): (..., C_t, C_j, 4_in, 4_out) -> transpose to (..., C_j*4_in, C_t*4_out)
    # X: (..., dh, C_j*4_in) @ M_mat -> (..., dh, C_t*4_out) -> (..., C_t, dh, 4_out)
    rm = _qright_mat(M).permute(*range(len(lead)), -3, -2, -4, -1).reshape(*lead, c_len * 4, c_len * 4)
    x_flat = X.transpose(-3, -2).reshape(*lead, dh, c_len * 4)
    y_flat = torch.matmul(x_flat, rm)
    return y_flat.reshape(*lead, dh, c_len, 4).transpose(-3, -2)


def _qchunk_state_read(S: torch.Tensor, B_chunk: torch.Tensor) -> torch.Tensor:
    """Batched quaternion matvec for a whole chunk: (S (x) b_t)_i for t=0..C-1.

    S: (B, H, dh, dh, 4), B_chunk: (B, H, C, dh, 4) -> (B, H, C, dh, 4).
    """
    bsz, h, c_len, dh, _ = B_chunk.shape
    # R(B): (B, H, C, dh, 4_in, 4_out) -> (B, H, dh*4_in, C*4_out)
    rb = _qright_mat(B_chunk).permute(0, 1, 3, 4, 2, 5).reshape(bsz, h, dh * 4, c_len * 4)
    out = torch.matmul(S.reshape(bsz, h, dh, dh * 4), rb)
    return out.reshape(bsz, h, dh, c_len, 4).permute(0, 1, 3, 2, 4)


def _qchunk_outer_sum(U: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Batched quaternion outer-product sum over chunk: sum_{j=0}^{C-1} U_j (x) A_j*.

    U: (B, H, C, dh, 4), A: (B, H, C, dh, 4) -> (B, H, dh, dh, 4).
    """
    bsz, h, c_len, dh, _ = U.shape
    # U_flat: (B, H, dh, C*4_in)
    u_flat = U.transpose(-3, -2).reshape(bsz, h, dh, c_len * 4)
    # R(A*): (B, H, C, dh, 4_in, 4_out) -> (B, H, C*4_in, dh*4_out)
    ra = _qright_mat(qconj(A)).permute(0, 1, 2, 4, 3, 5).reshape(bsz, h, c_len * 4, dh * 4)
    return torch.matmul(u_flat, ra).reshape(bsz, h, dh, dh, 4)


def _qchunk_gram(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Pairwise quaternion inner product G_{t, j} = sum_d A_{j, d}* (x) B_{t, d}.

    A: (..., C, dh, 4), B: (..., C, dh, 4) -> (..., C_t, C_j, 4).
    """
    *lead, c_len, dh, _ = A.shape
    # A*: (..., C_j, dh*4_in)
    # R(B): (..., C_t, dh, 4_in, 4_out) -> (..., dh*4_in, C_t*4_out)
    a_conj = qconj(A).reshape(*lead, c_len, dh * 4)
    rb = _qright_mat(B).permute(*range(len(lead)), -3, -2, -4, -1).reshape(*lead, dh * 4, c_len * 4)
    # (..., C_j, C_t*4) -> (..., C_j, C_t, 4) -> transpose -> (..., C_t, C_j, 4)
    return torch.matmul(a_conj, rb).reshape(*lead, c_len, c_len, 4).transpose(-3, -2)


@dataclass
class QLOBAState:
    """Constant-size O(1) streaming state per Q-DeltaLOB layer."""

    S_state: torch.Tensor       # (B, H_kv, dh, dh, 4) float32 quaternion order book
    Z_state: torch.Tensor       # (B, H_kv) float32 scalar cumulative book depth
    local_a_rot: torch.Tensor   # (B, H_kv, W, dh, 4)
    local_a: torch.Tensor       # (B, H_kv, W, dh, 4)
    local_v: torch.Tensor       # (B, H_kv, W, dh, 4)
    prev_xbar: torch.Tensor     # (B, D, 4)
    pos: int                    # Next token position index

    def clone(self) -> "QLOBAState":
        """Snapshot this layer's O(1) state for microsecond thought-branch rollback."""
        return QLOBAState(
            S_state=self.S_state.clone(),
            Z_state=self.Z_state.clone(),
            local_a_rot=self.local_a_rot.clone(),
            local_a=self.local_a.clone(),
            local_v=self.local_v.clone(),
            prev_xbar=self.prev_xbar.clone(),
            pos=self.pos,
        )


class QLOBA(nn.Module):
    """Two-Tier Quaternion Delta-Rule Limit-Order-Book Attention with Chunkwise WY & GBA."""

    def __init__(
        self,
        d_quat: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        n_slots: int = 32,        # Kept for config compatibility
        window_size: int = 32,
        chunk_size: int = 32,
        eps0: float = 1.0,
        rope_base: float = 10000.0,
        out_init_scale: float = 1.0,
        beta: float = 2.0,
        qlinear_mode: str = "auto",
        use_local_rotation: bool = True,
        use_dynamic_spread: bool = True,
        use_global_book: bool = True,
        residual_rank: int = 0,
    ) -> None:
        super().__init__()
        assert d_quat % n_heads == 0, "d_quat must be divisible by n_heads"
        self.d_quat = d_quat
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        assert n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_rep = n_heads // self.n_kv_heads
        self.head_dim = d_quat // n_heads
        self.d_kv = self.n_kv_heads * self.head_dim
        self.window_size = window_size
        self.chunk_size = chunk_size
        self.eps0 = eps0
        self.beta = beta
        self.use_local_rotation = use_local_rotation
        self.use_dynamic_spread = use_dynamic_spread
        self.use_global_book = use_global_book

        # Quaternion projections (Grouped-Book Attention: Ask/Val use n_kv_heads)
        self.w_bid = QLinear(d_quat, d_quat, mode=qlinear_mode, residual_rank=residual_rank)
        self.w_ask = QLinear(d_quat, self.d_kv, mode=qlinear_mode, residual_rank=residual_rank)
        self.w_val = QLinear(d_quat, self.d_kv, mode=qlinear_mode, residual_rank=residual_rank)
        self.w_out = QLinear(d_quat, d_quat, init_scale=out_init_scale, mode=qlinear_mode, residual_rank=residual_rank)

        # Microstructure control heads
        in_real = 4 * d_quat
        self.gamma_proj = nn.Linear(in_real, self.n_kv_heads)
        self.write_proj = nn.Linear(in_real, self.n_kv_heads)
        self.tau_bid_proj = nn.Linear(in_real, n_heads)
        self.tau_loc_proj = nn.Linear(in_real, n_heads)

        nn.init.normal_(self.gamma_proj.weight, std=0.02)
        nn.init.normal_(self.write_proj.weight, std=0.02)
        nn.init.normal_(self.tau_bid_proj.weight, std=0.02)
        nn.init.normal_(self.tau_loc_proj.weight, std=0.02)

        with torch.no_grad():
            self.gamma_proj.bias.copy_(torch.linspace(2.0, 4.5, self.n_kv_heads))
            self.write_proj.bias.fill_(0.5)
            self.tau_bid_proj.bias.fill_(0.0)
            self.tau_loc_proj.bias.fill_(0.0)

        # Avellaneda-Stoikov volatility & depth sensitivity (per Bid head)
        self.kappa_bid = nn.Parameter(torch.full((n_heads,), 0.05))
        self.eta_bid = nn.Parameter(torch.full((n_heads,), 0.02))
        self.glob_gain = nn.Parameter(torch.full((n_heads,), 3.0))

        self.rope = QHRoPE(self.head_dim, base=rope_base)

    def set_beta(self, beta: float) -> None:
        self.beta = beta

    def _spread_act(self, z: torch.Tensor) -> torch.Tensor:
        if self.beta >= 100.0:
            return F.relu(z)
        return F.softplus(z, beta=self.beta)

    def anchor_diversity_loss(self) -> torch.Tensor:
        return self.glob_gain.new_tensor(0.0)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Expand (B, H_kv, ...) -> (B, H, ...) along dim=1."""
        if self.n_rep == 1:
            return x
        bsz, h_kv = x.shape[0], x.shape[1]
        rest = x.shape[2:]
        return x.unsqueeze(2).expand(bsz, h_kv, self.n_rep, *rest).reshape(bsz, self.n_heads, *rest)

    def _chunkwise_wy_deltalob(
        self,
        a_hat: torch.Tensor,    # (B, H_kv, N, dh, 4)
        b_hat: torch.Tensor,    # (B, H, N, dh, 4)
        v: torch.Tensor,        # (B, H_kv, N, dh, 4)
        gamma: torch.Tensor,    # (B, H_kv, N)
        write_b: torch.Tensor,  # (B, H_kv, N)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Chunkwise WY-Representation for Q-DeltaLOB in float32.

        Returns:
            y_glob_raw: (B, H, N, dh, 4) float32
            z_prev:     (B, H_kv, N) float32
            S_final:    (B, H_kv, dh, dh, 4) float32
            Z_final:    (B, H_kv) float32
        """
        bsz, h_kv, n, dh, _ = a_hat.shape
        c_size = min(self.chunk_size, n)
        pad_n = (c_size - (n % c_size)) % c_size
        n_pad = n + pad_n
        n_chunks = n_pad // c_size

        # Cast to float32 and pad sequence to multiple of chunk_size
        a_f = a_hat.float()
        b_f = b_hat.float()
        v_f = v.float()
        g_f = gamma.float()
        w_f = write_b.float()

        if pad_n > 0:
            a_f = F.pad(a_f, (0, 0, 0, 0, 0, pad_n))
            b_f = F.pad(b_f, (0, 0, 0, 0, 0, pad_n))
            v_f = F.pad(v_f, (0, 0, 0, 0, 0, pad_n))
            # Pad gamma with 1.0 and write_b with 0.0 so padded tail is a no-op
            g_f = F.pad(g_f, (0, pad_n), value=1.0)
            w_f = F.pad(w_f, (0, pad_n), value=0.0)

        # Reshape into chunks: (B, H_kv, K, C, ...)
        a_c = a_f.view(bsz, h_kv, n_chunks, c_size, dh, 4)
        v_c = v_f.view(bsz, h_kv, n_chunks, c_size, dh, 4)
        g_c = g_f.view(bsz, h_kv, n_chunks, c_size)
        w_c = w_f.view(bsz, h_kv, n_chunks, c_size)
        # Group b_f by (H_kv, n_rep) so each KV book serves all its grouped Bid heads
        b_c = b_f.view(bsz, h_kv, self.n_rep, n_chunks, c_size, dh, 4)

        # Intra-chunk cumulative decay G_t = prod_{k=0}^t gamma_k via log-cumsum
        log_g = torch.log(g_c.clamp(min=1e-6))
        cum_log_g = torch.cumsum(log_g, dim=-1)                       # (B, H_kv, K, C)
        G_curr = torch.exp(cum_log_g)                                 # G_t
        G_prev = torch.cat((torch.ones_like(G_curr[..., :1]), G_curr[..., :-1]), dim=-1)  # G_{t-1}
        # Ratio matrix R_{t, j} = G_t / G_j for j < t (strictly lower triangular)
        tril_strict = torch.tril(torch.ones(c_size, c_size, device=a_f.device, dtype=torch.bool), diagonal=-1)
        log_ratio = (cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).clamp(max=0.0)
        ratio_strict = torch.exp(log_ratio) * tril_strict             # (B, H_kv, K, C_t, C_j)

        # Pairwise quaternion Gram matrix M_{t,j} = beta_t * (G_t / G_j) * (a_j* (x) a_t) for j < t
        gram_aa = _qchunk_gram(a_c, a_c)                              # (B, H_kv, K, C_t, C_j, 4)
        M_coeff = (w_c.unsqueeze(-1) * ratio_strict).unsqueeze(-1) * gram_aa  # (B, H_kv, K, C_t, C_j, 4)

        # Build (4C x 4C) lower-triangular block system L = I + R(M)^T so L @ vec(U) = vec(RHS)
        # Note: sum_j u_j @ R(M_{t,j}) == (u_j (x) M_{t,j}), so row (t, c_out) dots with (j, c_in) via R(M_{t,j})[c_in, c_out]
        rm_M = _qright_mat(M_coeff)  # (B, H_kv, K, C_t, C_j, 4_in, 4_out)
        L_mat = rm_M.permute(0, 1, 2, 3, 6, 4, 5).reshape(bsz, h_kv, n_chunks, c_size * 4, c_size * 4)
        eye_4c = torch.eye(c_size * 4, device=a_f.device, dtype=torch.float32)
        L_sys = eye_4c + L_mat

        # Solve simultaneously for ALL chunks K in ONE batched triangular solve!
        # rhs_v: (B, H_kv, K, C, dh, 4) -> (B, H_kv, K, C*4, dh)
        rhs_v = (w_c.unsqueeze(-1).unsqueeze(-1) * v_c).permute(0, 1, 2, 3, 5, 4).reshape(bsz, h_kv, n_chunks, c_size * 4, dh)
        rhs_a = ((w_c * G_curr).unsqueeze(-1).unsqueeze(-1) * a_c).permute(0, 1, 2, 3, 5, 4).reshape(bsz, h_kv, n_chunks, c_size * 4, dh)
        rhs_both = torch.cat((rhs_v, rhs_a), dim=-1)                  # (B, H_kv, K, C*4, 2*dh)

        sol_both = torch.linalg.solve_triangular(L_sys, rhs_both, upper=False, unitriangular=True)
        U0 = sol_both[..., :dh].reshape(bsz, h_kv, n_chunks, c_size, 4, dh).permute(0, 1, 2, 3, 5, 4)
        W_wy = sol_both[..., dh:].reshape(bsz, h_kv, n_chunks, c_size, 4, dh).permute(0, 1, 2, 3, 5, 4)

        # Intra-chunk ratio for causal read: G_{t-1} / G_j for j < t
        cum_log_g_prev = torch.cat((torch.zeros_like(cum_log_g[..., :1]), cum_log_g[..., :-1]), dim=-1)
        ratio_read = torch.exp((cum_log_g_prev.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).clamp(max=0.0)) * tril_strict

        # Precompute intra-chunk Z recurrence: Z_t = G_t * Z_prev_chunk + sum_{j<=t} (G_t / G_j) * w_j
        tril_incl = torch.tril(torch.ones(c_size, c_size, device=a_f.device, dtype=torch.bool), diagonal=0)
        ratio_incl = torch.exp(log_ratio) * tril_incl
        z_local_end = (ratio_incl[..., -1, :] * w_c).sum(dim=-1)       # (B, H_kv, K)
        z_local_prev = torch.cat(
            (torch.zeros_like(w_c[..., :1]), (ratio_read * w_c.unsqueeze(-2)).sum(dim=-1)[..., 1:]),
            dim=-1,
        )  # (B, H_kv, K, C)

        # Precompute decay factors to end of chunk: G_{C-1} / G_j
        G_end = G_curr[..., -1]                                        # (B, H_kv, K)
        decay_to_end = torch.exp((cum_log_g[..., -1:] - cum_log_g).clamp(max=0.0))  # (B, H_kv, K, C)

        # Sequential loop ONLY over chunk boundaries (K = N/C steps instead of N!)
        S = torch.zeros(bsz, h_kv, dh, dh, 4, device=a_f.device, dtype=torch.float32)
        Z = torch.zeros(bsz, h_kv, device=a_f.device, dtype=torch.float32)

        y_chunks = []
        z_prev_chunks = []

        for k in range(n_chunks):
            # Exact U for chunk k: U = U0_k - S (x) W_wy_k
            SW = _qchunk_state_read(S, W_wy[:, :, k])                  # (B, H_kv, C, dh, 4)
            U_k = U0[:, :, k] - SW                                     # (B, H_kv, C, dh, 4)

            # Z_prev for every token in chunk k
            z_prev_k = G_prev[:, :, k] * Z.unsqueeze(-1) + z_local_prev[:, :, k]
            z_prev_chunks.append(z_prev_k)

            # Causal read for all grouped Bid heads in parallel
            a_k = a_c[:, :, k]                                         # (B, H_kv, C, dh, 4)
            rr_k = ratio_read[:, :, k]                                 # (B, H_kv, C_t, C_j)
            gp_k = G_prev[:, :, k]                                     # (B, H_kv, C)

            y_rep_list = []
            for r_idx in range(self.n_rep):
                b_kr = b_c[:, :, r_idx, k]                             # (B, H_kv, C, dh, 4)
                # Inter-chunk contribution: G_{t-1} * (S (x) b_t)
                y_inter = gp_k.unsqueeze(-1).unsqueeze(-1) * _qchunk_state_read(S, b_kr)
                # Intra-chunk contribution: sum_{j<t} (G_{t-1}/G_j) * u_j (x) (a_j* (x) b_t)
                gram_ab = _qchunk_gram(a_k, b_kr)                      # (B, H_kv, C_t, C_j, 4)
                M_ab = rr_k.unsqueeze(-1) * gram_ab
                y_intra = _qchunk_apply_right(U_k, M_ab)
                y_rep_list.append(y_inter + y_intra)

            # Stack n_rep -> (B, H_kv, n_rep, C, dh, 4) -> (B, H, C, dh, 4)
            y_k = torch.stack(y_rep_list, dim=2).reshape(bsz, self.n_heads, c_size, dh, 4)
            y_chunks.append(y_k)

            # Update boundary state S and Z in ONE batched matmul
            U_scaled = decay_to_end[:, :, k].unsqueeze(-1).unsqueeze(-1) * U_k
            S = G_end[:, :, k].view(bsz, h_kv, 1, 1, 1) * S + _qchunk_outer_sum(U_scaled, a_k)
            Z = G_end[:, :, k] * Z + z_local_end[:, :, k]

        y_glob_raw = torch.cat(y_chunks, dim=2)[:, :, :n]              # (B, H, N, dh, 4)
        z_prev = torch.cat(z_prev_chunks, dim=2)[:, :, :n]             # (B, H_kv, N)
        return y_glob_raw, z_prev, S, Z

    def forward(
        self, xbar: torch.Tensor, return_state: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[QLOBAState]]:
        """Parallel chunkwise WY prefill / training forward pass in O(N (d_h^2 + W d_h))."""
        bsz, n, d_quat, _ = xbar.shape
        h, h_kv, dh, w_size = self.n_heads, self.n_kv_heads, self.head_dim, self.window_size
        xflat = xbar.reshape(bsz, n, 4 * d_quat)

        # Scale-invariant causal volatility sigma_t^2 in [0, 4]
        dx = xbar[:, 1:] - xbar[:, :-1]
        dx = torch.cat((torch.zeros_like(xbar[:, :1]), dx), dim=1)
        sigma2 = (dx * dx).sum(dim=(-2, -1)) / (4.0 * d_quat)

        # Quaternion projections (Grouped-Book Attention)
        b = self.w_bid(xbar).view(bsz, n, h, dh, 4).transpose(1, 2)       # (B, H, N, dh, 4)
        a = self.w_ask(xbar).view(bsz, n, h_kv, dh, 4).transpose(1, 2)    # (B, H_kv, N, dh, 4)
        v = self.w_val(xbar).view(bsz, n, h_kv, dh, 4).transpose(1, 2)    # (B, H_kv, N, dh, 4)

        a_hat = a / (a.reshape(bsz, h_kv, n, -1).norm(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6)
        b_hat = b / (b.reshape(bsz, h, n, -1).norm(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6)

        gamma = torch.sigmoid(self.gamma_proj(xflat)).transpose(1, 2)     # (B, H_kv, N)
        write_b = torch.sigmoid(self.write_proj(xflat)).transpose(1, 2)   # (B, H_kv, N)
        tau0_bid = self.tau_bid_proj(xflat).transpose(1, 2)               # (B, H, N)
        tau_loc = self.tau_loc_proj(xflat).transpose(1, 2)                # (B, H, N)

        # Tier 1: Fused Triton Q-DeltaLOB on CUDA (dh <= 32), else exact Chunkwise WY
        if not self.use_global_book:
            y_glob_raw = torch.zeros(bsz, h, n, dh, 4, device=xbar.device, dtype=xbar.dtype)
            z_prev = torch.zeros(bsz, h, n, device=xbar.device, dtype=xbar.dtype)
            S_final = torch.zeros(bsz, h_kv, dh, dh, 4, device=xbar.device, dtype=torch.float32)
            Z_final = torch.zeros(bsz, h_kv, device=xbar.device, dtype=torch.float32)
            s_glob = torch.zeros(bsz, h, n, device=xbar.device, dtype=xbar.dtype)
        else:
            if _HAS_TRITON and xbar.is_cuda and dh <= 32:
                y_glob_raw_f, z_prev_kv_f, S_final, Z_final = triton_qdeltalob(
                    a_hat, b_hat, v, gamma, write_b
                )
            else:
                y_glob_raw_f, z_prev_kv_f, S_final, Z_final = self._chunkwise_wy_deltalob(
                    a_hat, b_hat, v, gamma, write_b
                )
            y_glob_raw = y_glob_raw_f.to(dtype=xbar.dtype)
            z_prev = self._repeat_kv(z_prev_kv_f.to(dtype=xbar.dtype))        # (B, H, N)

            liq_depth = y_glob_raw.reshape(bsz, h, n, -1).norm(dim=-1) / math.sqrt(4.0 * dh)
            if self.use_dynamic_spread:
                tau_bid = (
                    tau0_bid
                    + self.kappa_bid.view(1, h, 1) * sigma2.unsqueeze(1)
                    + self.eta_bid.view(1, h, 1) * sigma2.unsqueeze(1) * torch.log1p(z_prev)
                )
            else:
                tau_bid = torch.zeros_like(tau0_bid)
            s_glob = self._spread_act(liq_depth * self.glob_gain.view(1, h, 1) - tau_bid)

        if not self.use_dynamic_spread:
            tau_loc = torch.zeros_like(tau_loc)

        # Tier 2: Local Top-of-Book Window (Fused Triton on CUDA, else O(N W dh) unfold)
        b_rot = self.rope(b, pos_offset=0)
        a_rot = self.rope(a, pos_offset=0)

        if _HAS_TRITON and xbar.is_cuda and dh <= 64:
            y_loc_num, e_loc_sum = triton_qlocal_window(
                b, b_rot, a, a_rot, v, tau_loc, w_size, self.beta,
                use_rotation=self.use_local_rotation,
            )
            sigma_tot = self.eps0 + e_loc_sum + s_glob
            alpha_glob = s_glob / sigma_tot
            mu = self.eps0 / sigma_tot
            mu_glob = self.eps0 / (self.eps0 + s_glob)
            y_loc = y_loc_num / sigma_tot.unsqueeze(-1).unsqueeze(-1)
            y_glob = alpha_glob.unsqueeze(-1).unsqueeze(-1) * y_glob_raw
        else:
            a_rot_rep = self._repeat_kv(a_rot)
            a_rep = self._repeat_kv(a)
            v_rep = self._repeat_kv(v)

            pad_len = w_size - 1
            a_rot_win = (
                F.pad(a_rot_rep, (0, 0, 0, 0, pad_len, 0))
                .unfold(dimension=2, size=w_size, step=1)
                .permute(0, 1, 2, 5, 3, 4)
            )
            v_win = (
                F.pad(v_rep, (0, 0, 0, 0, pad_len, 0))
                .unfold(dimension=2, size=w_size, step=1)
                .permute(0, 1, 2, 5, 3, 4)
            )

            scale_loc = 1.0 / math.sqrt(4.0 * dh)
            loc_re = qinner(b_rot.unsqueeze(3), a_rot_win, dim=-2)[..., 0] * scale_loc

            t_idx = torch.arange(n, device=xbar.device)[:, None]
            k_idx = torch.arange(w_size, device=xbar.device)[None, :]
            valid_mask = (t_idx + k_idx) >= pad_len

            e_loc = self._spread_act(loc_re - tau_loc.unsqueeze(-1)) * valid_mask.view(1, 1, n, w_size)

            sigma_tot = self.eps0 + e_loc.sum(dim=-1) + s_glob
            alpha_loc = e_loc / sigma_tot.unsqueeze(-1)
            alpha_glob = s_glob / sigma_tot
            mu = self.eps0 / sigma_tot
            mu_glob = self.eps0 / (self.eps0 + s_glob)

            if self.use_local_rotation:
                a_win = (
                    F.pad(a_rep, (0, 0, 0, 0, pad_len, 0))
                    .unfold(dimension=2, size=w_size, step=1)
                    .permute(0, 1, 2, 5, 3, 4)
                )
                loc_im = qinner(b.unsqueeze(3), a_win, dim=-2)[..., 1:] * scale_loc
                u_loc = qexp_safe(loc_im)
                y_loc = (
                    alpha_loc.unsqueeze(-1).unsqueeze(-1) * qrot(u_loc.unsqueeze(-2), v_win)
                ).sum(dim=3)
            else:
                y_loc = (alpha_loc.unsqueeze(-1).unsqueeze(-1) * v_win).sum(dim=3)
            y_glob = alpha_glob.unsqueeze(-1).unsqueeze(-1) * y_glob_raw

        y = (y_loc + y_glob).transpose(1, 2).reshape(bsz, n, d_quat, 4)
        out = self.w_out(y)
        z_summary = torch.stack((z_prev.mean(dim=1), mu_glob.mean(dim=1)), dim=-1)

        state: Optional[QLOBAState] = None
        if return_state:
            keep = min(n, w_size)
            local_a_rot = torch.zeros(bsz, h_kv, w_size, dh, 4, device=xbar.device, dtype=xbar.dtype)
            local_a = torch.zeros_like(local_a_rot)
            local_v = torch.zeros_like(local_a_rot)
            local_a_rot[:, :, w_size - keep :] = a_rot[:, :, n - keep :].detach()
            local_a[:, :, w_size - keep :] = a[:, :, n - keep :].detach()
            local_v[:, :, w_size - keep :] = v[:, :, n - keep :].detach()
            state = QLOBAState(
                S_state=S_final.detach().clone(),
                Z_state=Z_final.detach().clone(),
                local_a_rot=local_a_rot,
                local_a=local_a,
                local_v=local_v,
                prev_xbar=xbar[:, -1].detach().clone(),
                pos=n,
            )

        return out, mu, z_summary, state

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> QLOBAState:
        h_kv, w_size, dh, d_quat = self.n_kv_heads, self.window_size, self.head_dim, self.d_quat
        return QLOBAState(
            S_state=torch.zeros(batch_size, h_kv, dh, dh, 4, device=device, dtype=torch.float32),
            Z_state=torch.zeros(batch_size, h_kv, device=device, dtype=torch.float32),
            local_a_rot=torch.zeros(batch_size, h_kv, w_size, dh, 4, device=device, dtype=dtype),
            local_a=torch.zeros(batch_size, h_kv, w_size, dh, 4, device=device, dtype=dtype),
            local_v=torch.zeros(batch_size, h_kv, w_size, dh, 4, device=device, dtype=dtype),
            prev_xbar=torch.zeros(batch_size, d_quat, 4, device=device, dtype=dtype),
            pos=0,
        )

    def step(
        self, xbar_t: torch.Tensor, state: QLOBAState
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, QLOBAState]:
        """Exact O(1) streaming decode step (CUDA-Graph-safe when state.pos is a 0-D GPU tensor)."""
        bsz, d_quat, _ = xbar_t.shape
        h, h_kv, dh, w_size = self.n_heads, self.n_kv_heads, self.head_dim, self.window_size
        xflat = xbar_t.reshape(bsz, 4 * d_quat)
        pos = state.pos

        if isinstance(pos, torch.Tensor):
            dx = xbar_t - state.prev_xbar
            has_prev = (pos > 0).to(dtype=xbar_t.dtype)
            sigma2 = ((dx * dx).sum(dim=(-2, -1)) / (4.0 * d_quat)) * has_prev
        elif pos == 0:
            sigma2 = torch.zeros(bsz, device=xbar_t.device, dtype=xbar_t.dtype)
        else:
            dx = xbar_t - state.prev_xbar
            sigma2 = (dx * dx).sum(dim=(-2, -1)) / (4.0 * d_quat)

        b = self.w_bid(xbar_t).view(bsz, h, 1, dh, 4)
        a = self.w_ask(xbar_t).view(bsz, h_kv, 1, dh, 4)
        v = self.w_val(xbar_t).view(bsz, h_kv, 1, dh, 4)

        b_rot = self.rope(b, pos_offset=pos)
        a_rot = self.rope(a, pos_offset=pos)

        local_a_rot = torch.cat((state.local_a_rot[:, :, 1:], a_rot), dim=2)
        local_a = torch.cat((state.local_a[:, :, 1:], a), dim=2)
        local_v = torch.cat((state.local_v[:, :, 1:], v), dim=2)

        b_s = b.squeeze(2)          # (B, H, dh, 4)
        b_rot_s = b_rot.squeeze(2)
        a_s = a.squeeze(2)          # (B, H_kv, dh, 4)
        v_s = v.squeeze(2)

        a_hat = a_s / (a_s.reshape(bsz, h_kv, -1).norm(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6)
        b_hat = b_s / (b_s.reshape(bsz, h, -1).norm(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6)

        gamma = torch.sigmoid(self.gamma_proj(xflat))    # (B, H_kv)
        write_b = torch.sigmoid(self.write_proj(xflat))  # (B, H_kv)
        tau0_bid = self.tau_bid_proj(xflat)              # (B, H)
        tau_loc = self.tau_loc_proj(xflat) if self.use_dynamic_spread else torch.zeros_like(tau0_bid)

        # Tier 1: Strictly causal read from S_{t-1}
        if not self.use_global_book:
            y_glob_raw = torch.zeros(bsz, h, dh, 4, device=xbar_t.device, dtype=xbar_t.dtype)
            z_prev = torch.zeros(bsz, h, device=xbar_t.device, dtype=xbar_t.dtype)
            s_glob = torch.zeros(bsz, h, device=xbar_t.device, dtype=xbar_t.dtype)
        else:
            S_rep = self._repeat_kv(state.S_state)
            y_glob_raw = qmatvec(S_rep, b_hat.float()).to(dtype=xbar_t.dtype)
            z_prev = self._repeat_kv(state.Z_state.to(dtype=xbar_t.dtype))

            liq_depth = y_glob_raw.reshape(bsz, h, -1).norm(dim=-1) / math.sqrt(4.0 * dh)
            if self.use_dynamic_spread:
                tau_bid = (
                    tau0_bid
                    + self.kappa_bid.unsqueeze(0) * sigma2.unsqueeze(1)
                    + self.eta_bid.unsqueeze(0) * sigma2.unsqueeze(1) * torch.log1p(z_prev)
                )
            else:
                tau_bid = torch.zeros_like(tau0_bid)
            s_glob = self._spread_act(liq_depth * self.glob_gain.unsqueeze(0) - tau_bid)

        # Tier 2: Local window read
        loc_a_rot_rep = self._repeat_kv(local_a_rot)
        loc_v_rep = self._repeat_kv(local_v)

        scale_loc = 1.0 / math.sqrt(4.0 * dh)
        loc_re = qinner(b_rot_s.unsqueeze(2), loc_a_rot_rep, dim=-2)[..., 0] * scale_loc

        k_idx = torch.arange(w_size, device=xbar_t.device)
        valid_mask = (pos + k_idx) >= (w_size - 1)
        e_loc = self._spread_act(loc_re - tau_loc.unsqueeze(-1)) * valid_mask.view(1, 1, w_size)

        # Unified Clearinghouse
        sigma_tot = self.eps0 + e_loc.sum(dim=-1) + s_glob
        alpha_loc = e_loc / sigma_tot.unsqueeze(-1)
        alpha_glob = s_glob / sigma_tot
        mu_t = self.eps0 / sigma_tot
        mu_glob_t = self.eps0 / (self.eps0 + s_glob)

        if self.use_local_rotation:
            loc_a_rep = self._repeat_kv(local_a)
            loc_im = qinner(b_s.unsqueeze(2), loc_a_rep, dim=-2)[..., 1:] * scale_loc
            u_loc = qexp_safe(loc_im)
            y_loc = (
                alpha_loc.unsqueeze(-1).unsqueeze(-1) * qrot(u_loc.unsqueeze(-2), loc_v_rep)
            ).sum(dim=2)
        else:
            y_loc = (alpha_loc.unsqueeze(-1).unsqueeze(-1) * loc_v_rep).sum(dim=2)
        y_glob = alpha_glob.unsqueeze(-1).unsqueeze(-1) * y_glob_raw

        y = (y_loc + y_glob).reshape(bsz, d_quat, 4)
        out_t = self.w_out(y)
        z_summary_t = torch.stack((z_prev.mean(dim=1), mu_glob_t.mean(dim=1)), dim=-1)

        # Cancel-and-Replace update of S_t on n_kv_heads
        gt = gamma.float()
        bt = write_b.float()
        at = a_hat.float()
        v_old = qmatvec(state.S_state, at)
        delta_v = v_s.float() - gt.unsqueeze(-1).unsqueeze(-1) * v_old
        new_S = gt.view(bsz, h_kv, 1, 1, 1) * state.S_state + bt.view(bsz, h_kv, 1, 1, 1) * qouter_conj(delta_v, at)
        new_Z = gt * state.Z_state + bt

        new_state = QLOBAState(
            S_state=new_S,
            Z_state=new_Z,
            local_a_rot=local_a_rot,
            local_a=local_a,
            local_v=local_v,
            prev_xbar=xbar_t,
            pos=pos + 1,
        )
        return out_t, mu_t, z_summary_t, new_state
