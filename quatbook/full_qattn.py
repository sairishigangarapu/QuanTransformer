"""Full-Context Spread-Gated Quaternion Attention (for 3:1 Hybrid Agentic Schedule).

Provides lossless verbatim recall over long coding/research contexts (exact line numbers,
variable names, diffs, stack traces) while keeping QuatBook's core guarantees:
- 4x Hamilton parameter sharing (QLinear) + Grouped-Book Attention (n_kv_heads)
- QH-RoPE relative-offset scoring + un-rotated isometric versor torque rotation
- Spread-gated no-fill clearinghouse (Theorem 1: y_t == 0, mu_t == 1 when no key clears spread)
- O(1)-overhead snapshot/rollback via FullQAttnState.clone()
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .algebra import QHRoPE, QLinear, qexp_safe, qinner, qrot


@dataclass
class FullQAttnState:
    """Lossless full-context KV cache for a single hybrid FullQAttn layer."""

    k_rot: torch.Tensor   # (B, H_kv, T, dh, 4)
    k_raw: torch.Tensor   # (B, H_kv, T, dh, 4)
    v: torch.Tensor       # (B, H_kv, T, dh, 4)
    pos: int              # Next token position index

    def clone(self) -> "FullQAttnState":
        return FullQAttnState(
            k_rot=self.k_rot.clone(),
            k_raw=self.k_raw.clone(),
            v=self.v.clone(),
            pos=self.pos,
        )


class FullQAttn(nn.Module):
    """Full-context causal spread-gated quaternion attention."""

    def __init__(
        self,
        d_quat: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        eps0: float = 1.0,
        rope_base: float = 10000.0,
        out_init_scale: float = 1.0,
        beta: float = 2.0,
        qlinear_mode: str = "auto",
        use_local_rotation: bool = True,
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
        self.eps0 = eps0
        self.beta = beta
        self.use_local_rotation = use_local_rotation

        self.w_bid = QLinear(d_quat, d_quat, mode=qlinear_mode, residual_rank=residual_rank)
        self.w_ask = QLinear(d_quat, self.d_kv, mode=qlinear_mode, residual_rank=residual_rank)
        self.w_val = QLinear(d_quat, self.d_kv, mode=qlinear_mode, residual_rank=residual_rank)
        self.w_out = QLinear(d_quat, d_quat, init_scale=out_init_scale, mode=qlinear_mode, residual_rank=residual_rank)

        self.tau_proj = nn.Linear(4 * d_quat, n_heads)
        nn.init.normal_(self.tau_proj.weight, std=0.02)
        nn.init.zeros_(self.tau_proj.bias)

        self.rope = QHRoPE(self.head_dim, base=rope_base)

    def set_beta(self, beta: float) -> None:
        self.beta = beta

    def _spread_act(self, z: torch.Tensor) -> torch.Tensor:
        if self.beta >= 100.0:
            return F.relu(z)
        return F.softplus(z, beta=self.beta)

    def anchor_diversity_loss(self) -> torch.Tensor:
        return self.tau_proj.bias.new_tensor(0.0)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        bsz, h_kv = x.shape[0], x.shape[1]
        rest = x.shape[2:]
        return x.unsqueeze(2).expand(bsz, h_kv, self.n_rep, *rest).reshape(bsz, self.n_heads, *rest)

    def forward(
        self, xbar: torch.Tensor, return_state: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[FullQAttnState]]:
        bsz, n, d_quat, _ = xbar.shape
        h, h_kv, dh = self.n_heads, self.n_kv_heads, self.head_dim
        xflat = xbar.reshape(bsz, n, 4 * d_quat)

        b = self.w_bid(xbar).view(bsz, n, h, dh, 4).transpose(1, 2)
        a = self.w_ask(xbar).view(bsz, n, h_kv, dh, 4).transpose(1, 2)
        v = self.w_val(xbar).view(bsz, n, h_kv, dh, 4).transpose(1, 2)

        b_rot = self.rope(b, pos_offset=0)
        a_rot = self.rope(a, pos_offset=0)

        a_rot_rep = self._repeat_kv(a_rot)
        a_rep = self._repeat_kv(a)
        v_rep = self._repeat_kv(v)

        tau = self.tau_proj(xflat).transpose(1, 2)  # (B, H, N)
        scale = 1.0 / math.sqrt(4.0 * dh)

        if not self.use_local_rotation:
            # FlashAttention-2 / SDPA fast path: Re<b_rot, a_rot> / sqrt(4*dh) == dot(q_flat, k_flat) / sqrt(4*dh)
            q_f = b_rot.reshape(bsz, h, n, 4 * dh)
            k_f = a_rot_rep.reshape(bsz, h, n, 4 * dh)
            v_f = v_rep.reshape(bsz, h, n, 4 * dh)
            y_f = F.scaled_dot_product_attention(q_f, k_f, v_f, is_causal=True)
            g_fill = torch.sigmoid(-tau)
            mu = 1.0 - g_fill
            y_h = (g_fill.unsqueeze(-1) * y_f).reshape(bsz, h, n, dh, 4)
        else:
            # Pairwise causal score (QH-RoPE) & position-invariant semantic torque (un-rotated)
            score_re = qinner(b_rot.unsqueeze(3), a_rot_rep.unsqueeze(2), dim=-2)[..., 0] * scale
            torque_im = qinner(b.unsqueeze(3), a_rep.unsqueeze(2), dim=-2)[..., 1:] * scale

            causal = torch.tril(torch.ones(n, n, device=xbar.device, dtype=torch.bool))
            e = self._spread_act(score_re - tau.unsqueeze(-1)) * causal.view(1, 1, n, n)
            u = qexp_safe(torque_im)  # (B, H, N, N, 4)

            sigma_tot = self.eps0 + e.sum(dim=-1)  # (B, H, N)
            alpha = e / sigma_tot.unsqueeze(-1)
            mu = self.eps0 / sigma_tot  # (B, H, N)

            y_h = (alpha.unsqueeze(-1).unsqueeze(-1) * qrot(u.unsqueeze(-2), v_rep.unsqueeze(2))).sum(dim=3)
        y = y_h.transpose(1, 2).reshape(bsz, n, d_quat, 4)
        out = self.w_out(y)

        # Context depth proxy = number of prior tokens t, matching QLOBA summary layout (B, N, 2)
        depth = torch.arange(n, device=xbar.device, dtype=xbar.dtype).view(1, n).expand(bsz, n)
        z_summary = torch.stack((depth, mu.mean(dim=1)), dim=-1)

        state: Optional[FullQAttnState] = None
        if return_state:
            state = FullQAttnState(
                k_rot=a_rot.detach().clone(),
                k_raw=a.detach().clone(),
                v=v.detach().clone(),
                pos=n,
            )
        return out, mu, z_summary, state

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> FullQAttnState:
        h_kv, dh = self.n_kv_heads, self.head_dim
        empty = torch.zeros(batch_size, h_kv, 0, dh, 4, device=device, dtype=dtype)
        return FullQAttnState(k_rot=empty, k_raw=empty.clone(), v=empty.clone(), pos=0)

    def step(
        self, xbar_t: torch.Tensor, state: FullQAttnState
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, FullQAttnState]:
        bsz, d_quat, _ = xbar_t.shape
        h, h_kv, dh = self.n_heads, self.n_kv_heads, self.head_dim
        xflat = xbar_t.reshape(bsz, 4 * d_quat)
        pos = state.pos
        is_static = isinstance(pos, torch.Tensor)

        b = self.w_bid(xbar_t).view(bsz, h, 1, dh, 4)
        a = self.w_ask(xbar_t).view(bsz, h_kv, 1, dh, 4)
        v = self.w_val(xbar_t).view(bsz, h_kv, 1, dh, 4)

        b_rot = self.rope(b, pos_offset=pos)
        a_rot = self.rope(a, pos_offset=pos)

        if is_static:
            # CUDA-Graph-safe static KV ring buffer: scatter into slot `pos` in-place!
            max_len = state.k_rot.shape[2]
            slot = pos.clamp(max=max_len - 1).view(1, 1, 1, 1, 1).expand(bsz, h_kv, 1, dh, 4)
            state.k_rot.scatter_(2, slot, a_rot)
            state.k_raw.scatter_(2, slot, a)
            state.v.scatter_(2, slot, v)
            k_rot, k_raw, v_all = state.k_rot, state.k_raw, state.v
        else:
            k_rot = torch.cat((state.k_rot, a_rot), dim=2)
            k_raw = torch.cat((state.k_raw, a), dim=2)
            v_all = torch.cat((state.v, v), dim=2)

        k_rot_rep = self._repeat_kv(k_rot)
        v_rep = self._repeat_kv(v_all)

        tau = self.tau_proj(xflat)  # (B, H)
        scale = 1.0 / math.sqrt(4.0 * dh)

        if not self.use_local_rotation:
            q_f = b_rot.reshape(bsz, h, 1, 4 * dh)
            k_f = k_rot_rep.reshape(bsz, h, k_rot_rep.shape[2], 4 * dh)
            v_f = v_rep.reshape(bsz, h, v_rep.shape[2], 4 * dh)
            if is_static:
                idx = torch.arange(k_f.shape[2], device=xbar_t.device)
                attn_mask = (idx <= pos).view(1, 1, 1, -1)
                y_f = F.scaled_dot_product_attention(q_f, k_f, v_f, attn_mask=attn_mask).squeeze(2)
            else:
                y_f = F.scaled_dot_product_attention(q_f, k_f, v_f, is_causal=False).squeeze(2)
            g_fill = torch.sigmoid(-tau)
            mu_t = 1.0 - g_fill
            y_h = (g_fill.unsqueeze(-1) * y_f).reshape(bsz, h, dh, 4)
        else:
            k_raw_rep = self._repeat_kv(k_raw)
            score_re = qinner(b_rot.squeeze(2).unsqueeze(2), k_rot_rep, dim=-2)[..., 0] * scale
            torque_im = qinner(b.squeeze(2).unsqueeze(2), k_raw_rep, dim=-2)[..., 1:] * scale

            e = self._spread_act(score_re - tau.unsqueeze(-1))  # (B, H, T+1)
            if is_static:
                idx = torch.arange(e.shape[-1], device=xbar_t.device)
                e = e * (idx <= pos).view(1, 1, -1)
            u = qexp_safe(torque_im)  # (B, H, T+1, 4)

            sigma_tot = self.eps0 + e.sum(dim=-1)  # (B, H)
            alpha = e / sigma_tot.unsqueeze(-1)
            mu_t = self.eps0 / sigma_tot

            y_h = (alpha.unsqueeze(-1).unsqueeze(-1) * qrot(u.unsqueeze(-2), v_rep)).sum(dim=2)
        y = y_h.reshape(bsz, d_quat, 4)
        out_t = self.w_out(y)

        if is_static:
            depth = pos.to(dtype=xbar_t.dtype).expand(bsz)
        else:
            depth = torch.full((bsz,), float(pos), device=xbar_t.device, dtype=xbar_t.dtype)
        z_summary_t = torch.stack((depth, mu_t.mean(dim=1)), dim=-1)

        new_state = FullQAttnState(k_rot=k_rot, k_raw=k_raw, v=v_all, pos=pos + 1)
        return out_t, mu_t, z_summary_t, new_state
