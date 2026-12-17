"""Matched-size Standard Transformer LM baseline (RoPE + Softmax MHA + SwiGLU)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BaselineConfig:
    vocab_size: int = 1024
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ffn_mult: float = 2.5
    rope_base: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Standard 2D complex RoPE. x: (B, H, N, dh)."""
    _, _, n, dh = x.shape
    half = dh // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    pos = torch.arange(n, device=x.device, dtype=torch.float32)
    angles = pos[:, None] * freqs[None, :]
    cos = angles.cos().to(x.dtype).view(1, 1, n, half)
    sin = angles.sin().to(x.dtype).view(1, 1, n, half)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class StandardMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rope_base: float = 10000.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n, d = x.shape
        q = apply_rope(self.wq(x).view(bsz, n, self.n_heads, self.head_dim).transpose(1, 2), self.rope_base)
        k = apply_rope(self.wk(x).view(bsz, n, self.n_heads, self.head_dim).transpose(1, 2), self.rope_base)
        v = self.wv(x).view(bsz, n, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).reshape(bsz, n, d))


class StandardBlock(nn.Module):
    def __init__(self, cfg: BaselineConfig) -> None:
        super().__init__()
        d_ffn = int(round(cfg.d_model * cfg.ffn_mult))
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = StandardMHA(cfg.d_model, cfg.n_heads, cfg.rope_base)
        self.norm2 = RMSNorm(cfg.d_model)
        self.wg = nn.Linear(cfg.d_model, d_ffn, bias=False)
        self.wu = nn.Linear(cfg.d_model, d_ffn, bias=False)
        self.wd = nn.Linear(d_ffn, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.attn(self.norm1(x))
        hbar = self.norm2(h)
        return h + self.wd(F.silu(self.wg(hbar)) * self.wu(hbar))


class StandardTransformerLM(nn.Module):
    def __init__(self, cfg: BaselineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([StandardBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))
