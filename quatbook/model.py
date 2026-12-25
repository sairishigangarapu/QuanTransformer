"""QuatBook Transformer Language Model & Entropy-Augmented Risk Engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .algebra import QLinear, QRMSNorm
from .full_qattn import FullQAttn, FullQAttnState
from .qloba import QLOBA, QLOBAState

LayerState = Union[QLOBAState, FullQAttnState]


@dataclass
class QuatBookConfig:
    vocab_size: int = 1024
    d_quat: int = 32                              # Real equivalent dim = 4 * d_quat
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: Optional[int] = None              # GBA / GQA (None -> n_heads)
    n_slots: int = 32                             # Legacy config field
    window_size: int = 32                         # Default local window W
    window_sizes: Optional[Tuple[int, ...]] = None  # Optional progressive per-layer W
    chunk_size: int = 32                          # Chunkwise WY parallel block size C
    ffn_mult: float = 2.5                         # Quaternion FFN expansion
    eps0: float = 1.0                             # No-Fill cash reserve
    beta: float = 2.0                             # Softplus sharpness (annealed -> hard ReLU)
    rope_base: float = 10000.0
    full_attn_every: int = 0                      # 0 = pure Q-DeltaLOB; 4 = 3:1 hybrid (lossless recall every 4th layer)
    tie_embeddings: bool = True                   # Weight-tied embed / lm_head with logit_scale
    risk_odds: float = 4.0                        # Deep Gambler odds o
    alpha_ce: float = 0.5                         # Anti-collapse CE floor weight
    lambda_cal: float = 0.5                       # BCE calibration loss against 1[argmax == y]
    lambda_div: float = 0.0                       # Legacy diversity weight (0 for DeltaLOB)
    qlinear_mode: str = "auto"                    # QLinear backend: auto | howell_lafon8 | block4x4 | naive16
    use_local_rotation: bool = True               # Ablation switch: Tier-2 isometric versor torque R_u
    use_dynamic_spread: bool = True               # Ablation switch: Avellaneda-Stoikov dynamic spread tau_t
    use_global_book: bool = True                  # Ablation switch: Tier-1 Q-DeltaLOB global order book
    residual_rank: int = 0                        # Optional low-rank real residual bypass on QLinear (0=pure H)

    def layer_window(self, layer_idx: int) -> int:
        if self.window_sizes is not None:
            return self.window_sizes[layer_idx]
        return self.window_size

    @classmethod
    def preset(cls, name: str, vocab_size: int = 50257) -> "QuatBookConfig":
        """Named scaling presets following the dh in [16, 32] rule."""
        name = name.lower()
        if name == "small":
            return cls(
                vocab_size=vocab_size, d_quat=48, n_layers=4, n_heads=4, n_kv_heads=2,
                window_sizes=(16, 16, 32, 32), chunk_size=32, tie_embeddings=True,
            )
        if name == "15m":
            return cls(
                vocab_size=vocab_size, d_quat=128, n_layers=8, n_heads=8, n_kv_heads=4,
                window_sizes=(32, 32, 64, 64, 64, 64, 128, 128), chunk_size=32, tie_embeddings=True,
            )
        if name == "125m":
            return cls(
                vocab_size=vocab_size, d_quat=256, n_layers=16, n_heads=16, n_kv_heads=4,
                window_sizes=tuple([32]*4 + [64]*6 + [128]*6), chunk_size=64, tie_embeddings=True,
            )
        if name == "1b":
            return cls(
                vocab_size=vocab_size, d_quat=512, n_layers=24, n_heads=16, n_kv_heads=4,
                window_sizes=tuple([64]*8 + [128]*16), chunk_size=64, tie_embeddings=True,
            )
        if name == "hybrid_15m":
            return cls(
                vocab_size=vocab_size, d_quat=128, n_layers=8, n_heads=8, n_kv_heads=4,
                window_sizes=(32, 32, 64, 64, 64, 64, 128, 128), chunk_size=32,
                full_attn_every=4, tie_embeddings=True,
            )
        raise ValueError(f"Unknown preset '{name}'. Choose from: small, 15m, hybrid_15m, 125m, 1b.")


class QuatSwiGLU(nn.Module):
    """Quaternion SwiGLU FFN using real-only gate projection."""

    def __init__(
        self,
        d_quat: int,
        d_ffn: int,
        out_init_scale: float = 1.0,
        qlinear_mode: str = "auto",
        residual_rank: int = 0,
    ) -> None:
        super().__init__()
        self.w_gate = QLinear(d_quat, d_ffn, mode=qlinear_mode)
        self.w_up = QLinear(d_quat, d_ffn, mode=qlinear_mode, residual_rank=residual_rank)
        self.w_down = QLinear(d_ffn, d_quat, init_scale=out_init_scale, mode=qlinear_mode, residual_rank=residual_rank)

    def forward(self, xbar: torch.Tensor) -> torch.Tensor:
        g_r = self.w_gate.forward_real_only(xbar)
        u = self.w_up(xbar)
        return self.w_down(F.silu(g_r).unsqueeze(-1) * u)


class QuatBookBlock(nn.Module):
    """Single Pre-Norm QuatBook Transformer Block."""

    def __init__(self, cfg: QuatBookConfig, layer_idx: int) -> None:
        super().__init__()
        depth_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
        d_ffn = int(round(cfg.d_quat * cfg.ffn_mult))
        self.is_full_attn = (
            cfg.full_attn_every > 0 and (layer_idx + 1) % cfg.full_attn_every == 0
        )

        self.norm1 = QRMSNorm(cfg.d_quat)
        if self.is_full_attn:
            self.attn = FullQAttn(
                d_quat=cfg.d_quat,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                eps0=cfg.eps0,
                rope_base=cfg.rope_base,
                out_init_scale=depth_scale,
                beta=cfg.beta,
                qlinear_mode=cfg.qlinear_mode,
                use_local_rotation=cfg.use_local_rotation,
                residual_rank=cfg.residual_rank,
            )
        else:
            self.attn = QLOBA(
                d_quat=cfg.d_quat,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                n_slots=cfg.n_slots,
                window_size=cfg.layer_window(layer_idx),
                chunk_size=cfg.chunk_size,
                eps0=cfg.eps0,
                rope_base=cfg.rope_base,
                out_init_scale=depth_scale,
                beta=cfg.beta,
                qlinear_mode=cfg.qlinear_mode,
                use_local_rotation=cfg.use_local_rotation,
                use_dynamic_spread=cfg.use_dynamic_spread,
                use_global_book=cfg.use_global_book,
                residual_rank=cfg.residual_rank,
            )
        self.norm2 = QRMSNorm(cfg.d_quat)
        self.ffn = QuatSwiGLU(
            cfg.d_quat,
            d_ffn,
            out_init_scale=depth_scale,
            qlinear_mode=cfg.qlinear_mode,
            residual_rank=cfg.residual_rank,
        )

    def forward(
        self, x: torch.Tensor, return_state: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[QLOBAState]]:
        xbar = self.norm1(x)
        attn_out, mu, z_summary, state = self.attn(xbar, return_state=return_state)
        h = x + attn_out
        out = h + self.ffn(self.norm2(h))
        return out, mu, z_summary, state

    def step(
        self, x_t: torch.Tensor, state: QLOBAState
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, QLOBAState]:
        xbar_t = self.norm1(x_t)
        attn_out, mu_t, z_summary_t, new_state = self.attn.step(xbar_t, state)
        h_t = x_t + attn_out
        out_t = h_t + self.ffn(self.norm2(h_t))
        return out_t, mu_t, z_summary_t, new_state


class QuatBookLM(nn.Module):
    """Full QuatBook Language Model with Entropy-Augmented HFT Risk Engine."""

    def __init__(self, cfg: QuatBookConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.log_vocab = math.log(max(2, cfg.vocab_size))

        # Quaternion token embedding (neutral real baseline + isotropic 3D imaginary part)
        self.embed = nn.Embedding(cfg.vocab_size, 4 * cfg.d_quat)
        with torch.no_grad():
            w = self.embed.weight.view(cfg.vocab_size, cfg.d_quat, 4)
            w[..., 0].normal_(mean=0.25, std=0.05)
            w[..., 1:].normal_(mean=0.0, std=0.25)

        self.blocks = nn.ModuleList([QuatBookBlock(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = QRMSNorm(cfg.d_quat)

        self.lm_head = nn.Linear(4 * cfg.d_quat, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
            self.logit_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(4.0 * cfg.d_quat)))
        else:
            self.register_parameter("logit_scale", None)

        # Entropy-Augmented Risk Engine:
        # [mu_tot^(1..L), mu_glob^(1..L), log(1+Z_bar), r_bar, H(p)/log|V|, max_p, sem_16] -> c_t
        self.risk_state_proj = nn.Linear(4 * cfg.d_quat, 16)
        self.risk_head = nn.Sequential(
            nn.Linear(2 * cfg.n_layers + 4 + 16, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def set_beta(self, beta: float) -> None:
        self.cfg.beta = beta
        for blk in self.blocks:
            blk.attn.set_beta(beta)

    def _embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embed(tokens).view(*tokens.shape, self.cfg.d_quat, 4)

    def _compute_logits(self, x_flat: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(x_flat)
        if self.logit_scale is not None:
            logits = logits * self.logit_scale
        return logits

    def _compute_risk_confidence(
        self,
        logits: torch.Tensor,
        x_final: torch.Tensor,
        x_flat: torch.Tensor,
        mu_list: List[torch.Tensor],
        z_list: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Combine epistemic book signals (mu, Z, r_bar) with detached aleatoric entropy H(p)."""
        mu_stack = torch.stack(mu_list, dim=-1)                       # (..., L)
        z_all = torch.stack(z_list, dim=-2)                           # (..., L, 2)
        log_z = torch.log1p(z_all[..., 0].mean(dim=-1, keepdim=True)) # (..., 1)
        mu_glob_stack = z_all[..., 1]                                 # (..., L)
        r_bar = x_final[..., 0].mean(dim=-1, keepdim=True)            # (..., 1)
        sem_feat = self.risk_state_proj(x_flat)                       # (..., 16)

        with torch.no_grad():
            log_p = F.log_softmax(logits.float(), dim=-1)
            p = torch.exp(log_p)
            ent = (-(p * log_p).sum(dim=-1, keepdim=True) / self.log_vocab).to(dtype=x_flat.dtype)
            max_p = p.max(dim=-1, keepdim=True).values.to(dtype=x_flat.dtype)

        risk_in = torch.cat((mu_stack, mu_glob_stack, log_z, r_bar, ent, max_p, sem_feat), dim=-1)
        confidence = 0.01 + 0.98 * torch.sigmoid(self.risk_head(risk_in)).squeeze(-1)
        return confidence, mu_stack

    def forward(
        self, tokens: torch.Tensor, return_state: bool = False
    ) -> Dict[str, object]:
        x = self._embed_tokens(tokens)
        mu_list: List[torch.Tensor] = []
        z_list: List[torch.Tensor] = []
        states: List[QLOBAState] = []

        for blk in self.blocks:
            x, mu, z_sum, st = blk(x, return_state=return_state)
            mu_list.append(mu.mean(dim=1))
            z_list.append(z_sum)
            if return_state and st is not None:
                states.append(st)

        x_final = self.final_norm(x)
        x_flat = x_final.reshape(tokens.shape[0], tokens.shape[1], -1)
        logits = self._compute_logits(x_flat)
        confidence, mu_stack = self._compute_risk_confidence(logits, x_final, x_flat, mu_list, z_list)

        return {
            "logits": logits,
            "confidence": confidence,
            "mu": mu_stack.transpose(1, 2),
            "states": states if return_state else None,
        }

    def init_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> List[LayerState]:
        return [blk.attn.init_state(batch_size, device, dtype) for blk in self.blocks]

    @staticmethod
    def clone_states(states: List[LayerState]) -> List[LayerState]:
        """Snapshot all layer states for instant agentic rollback / branching."""
        return [st.clone() for st in states]

    def decode_step(
        self, token_t: torch.Tensor, states: List[QLOBAState]
    ) -> Dict[str, object]:
        x_t = self._embed_tokens(token_t)
        mu_list: List[torch.Tensor] = []
        z_list: List[torch.Tensor] = []
        new_states: List[QLOBAState] = []

        for blk, st in zip(self.blocks, states):
            x_t, mu_t, z_t, new_st = blk.step(x_t, st)
            mu_list.append(mu_t.mean(dim=1))
            z_list.append(z_t)
            new_states.append(new_st)

        x_final = self.final_norm(x_t)
        x_flat = x_final.reshape(token_t.shape[0], -1)
        logits_t = self._compute_logits(x_flat)
        confidence_t, mu_stack = self._compute_risk_confidence(logits_t, x_final, x_flat, mu_list, z_list)

        return {
            "logits": logits_t,
            "confidence": confidence_t,
            "mu": mu_stack,
            "states": new_states,
        }

    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        confidence: torch.Tensor,
        ignore_index: int = -100,
    ) -> Dict[str, torch.Tensor]:
        bsz, n, vocab = logits.shape
        flat_logits = logits.reshape(bsz * n, vocab)
        flat_targets = targets.reshape(bsz * n)
        flat_c = confidence.reshape(bsz * n)

        valid = flat_targets != ignore_index
        v_logits = flat_logits[valid]
        v_targets = flat_targets[valid]
        v_c = flat_c[valid]

        ce_per_tok = F.cross_entropy(v_logits, v_targets, reduction="none")
        ce_loss = ce_per_tok.mean()

        p_true = torch.exp(-ce_per_tok.clamp(max=30.0))
        risk_arg = v_c * p_true + (1.0 - v_c) / self.cfg.risk_odds
        risk_loss = -torch.log(risk_arg.clamp(min=1e-7)).mean()

        # Calibration loss (fp32, autocast-safe): teaches c_t to be a calibrated P(argmax == target)
        # (fixes high ECE / binary step behavior of pure Deep Gambler on open-ended text)
        with torch.no_grad():
            is_correct = (v_logits.argmax(dim=-1) == v_targets).float()
        with torch.autocast(device_type=v_c.device.type, enabled=False):
            cal_loss = F.binary_cross_entropy(v_c.float().clamp(1e-5, 1.0 - 1e-5), is_correct)

        div_loss = sum(blk.attn.anchor_diversity_loss() for blk in self.blocks)

        total = (
            self.cfg.alpha_ce * ce_loss
            + (1.0 - self.cfg.alpha_ce) * risk_loss
            + self.cfg.lambda_cal * cal_loss
            + self.cfg.lambda_div * div_loss
        )
        return {
            "loss": total,
            "ce_loss": ce_loss.detach(),
            "risk_loss": risk_loss.detach(),
            "cal_loss": cal_loss.detach(),
            "div_loss": div_loss.detach(),
        }


class QuatBookCUDAGraphDecoder:
    """Zero-overhead CUDA Graph streaming decoder for O(1)-state QuatBookLM.

    Because QLOBAState has strictly constant tensor shapes for any sequence
    length N, the entire L-layer decode_step captures into ONE static CUDA
    Graph replay per generated token (eliminating ~450 Python kernel launches).
    """

    def __init__(self, model: QuatBookLM, batch_size: int = 1, max_seq_len: int = 2048) -> None:
        self.model = model.eval()
        p = next(model.parameters())
        self.device = p.device
        self.dtype = p.dtype
        self.max_seq_len = max_seq_len
        assert self.device.type == "cuda", "QuatBookCUDAGraphDecoder requires a CUDA model"

        self.token_buf = torch.zeros((batch_size,), device=self.device, dtype=torch.long)
        self.pos_buf = torch.zeros((), device=self.device, dtype=torch.long)
        raw_states = model.init_states(batch_size, self.device, self.dtype)
        self.states: List[LayerState] = []
        for blk, st in zip(model.blocks, raw_states):
            if isinstance(st, FullQAttnState):
                h_kv, dh = blk.attn.n_kv_heads, blk.attn.head_dim
                buf = torch.zeros(batch_size, h_kv, max_seq_len, dh, 4, device=self.device, dtype=self.dtype)
                self.states.append(
                    FullQAttnState(k_rot=buf, k_raw=buf.clone(), v=buf.clone(), pos=self.pos_buf)
                )
            else:
                self.states.append(
                    QLOBAState(
                        S_state=st.S_state,
                        Z_state=st.Z_state,
                        local_a_rot=st.local_a_rot,
                        local_a=st.local_a,
                        local_v=st.local_v,
                        prev_xbar=st.prev_xbar,
                        pos=self.pos_buf,
                    )
                )

        def _run_once() -> Tuple[torch.Tensor, torch.Tensor]:
            out = self.model.decode_step(self.token_buf, self.states)
            for dst, src in zip(self.states, out["states"]):
                if isinstance(dst, QLOBAState):
                    dst.S_state.copy_(src.S_state)
                    dst.Z_state.copy_(src.Z_state)
                    dst.local_a_rot.copy_(src.local_a_rot)
                    dst.local_a.copy_(src.local_a)
                    dst.local_v.copy_(src.local_v)
                    dst.prev_xbar.copy_(src.prev_xbar)
                # FullQAttnState static buffers are updated in-place via scatter_ inside step()
            self.pos_buf.add_(1)
            return out["logits"], out["confidence"]

        # Warmup on capture stream so cuBLAS/Triton allocations settle
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                _run_once()
        torch.cuda.current_stream().wait_stream(s)

        # Capture entire L-layer decode step (pure OR 3:1 Hybrid!) into ONE static CUDA Graph
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.logits_buf, self.conf_buf = _run_once()

    @torch.no_grad()
    def load_states(self, states: List[LayerState]) -> None:
        """Load prefill states (pure or 3:1 hybrid) into static GPU buffers in < 0.2 ms."""
        pos_val = int(states[0].pos) if not isinstance(states[0].pos, torch.Tensor) else int(states[0].pos.item())
        self.pos_buf.fill_(pos_val)
        for dst, src in zip(self.states, states):
            if isinstance(dst, FullQAttnState):
                t_len = min(src.k_rot.shape[2], self.max_seq_len)
                dst.k_rot.zero_()
                dst.k_raw.zero_()
                dst.v.zero_()
                dst.k_rot[:, :, :t_len].copy_(src.k_rot[:, :, :t_len])
                dst.k_raw[:, :, :t_len].copy_(src.k_raw[:, :, :t_len])
                dst.v[:, :, :t_len].copy_(src.v[:, :, :t_len])
            else:
                dst.S_state.copy_(src.S_state)
                dst.Z_state.copy_(src.Z_state)
                dst.local_a_rot.copy_(src.local_a_rot)
                dst.local_a.copy_(src.local_a)
                dst.local_v.copy_(src.local_v)
                dst.prev_xbar.copy_(src.prev_xbar)

    @torch.no_grad()
    def step(self, token_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute all L layers in ONE single CUDA Graph replay."""
        self.token_buf.copy_(token_t)
        self.graph.replay()
        return self.logits_buf, self.conf_buf
