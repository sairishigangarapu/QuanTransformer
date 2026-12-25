"""Teacher-Agnostic Distillation Pipeline: Pretrained HF LLM -> QuatBookLM.

Works with any local HuggingFace Llama/Qwen2/Qwen3 .safetensors teacher
(default: HuggingFaceTB/SmolLM2-1.7B-Instruct, 1.7B, d=2048, V=49,152).

Pipeline:
  Stage 1 (Zero-Step Warm Start):
    - Transplants the teacher's exact tokenizer & weight-tied embed/lm_head
      (frozen during distillation to save ~1.2 GB AdamW state on 8 GB GPUs).
    - Initializes QLinear weights via exact closed-form Frobenius projection
      of the teacher's real linear matrices onto the Hamilton subspace H.
  Stage 2 (Top-K KL Logit Distillation + Hard CE + Risk Calibration):
    - Trains the QuatBookLM backbone (Q-DeltaLOB + fast-T2 + QLinear) to match
      the frozen teacher's soft next-token distribution (Top-64 KL, T=2.0)
      plus hard cross-entropy and BCE Risk Engine calibration.
  Stage 3 (Evaluation & Generation):
    - Measures held-out WikiText-2 Val PPL, Risk AUROC / ECE / Sel@0.5,
      CUDA-Graph streaming decode speed, and live text/code generation.
    - Saves a self-contained .safetensors bundle + tokenizer.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as grad_ckpt
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import QuatBookConfig, QuatBookCUDAGraphDecoder, QuatBookLM
from quatbook.algebra import QLinear
from quatbook.checkpoint import load_safetensors_bundle, save_safetensors_bundle


def project_real_to_qlinear(m_real: torch.Tensor, d_out: int, d_in: int) -> torch.Tensor:
    """Exact Frobenius-optimal projection of M in R^{(4*d_out) x (4*d_in)} onto QLinear(d_in, d_out).

    Matches QLinear sign convention:
      yr = xr wr^T - xi wi^T - xj wj^T - xk wk^T
      yi = xr wi^T + xi wr^T + xj wk^T - xk wj^T
      yj = xr wj^T - xi wk^T + xj wr^T + xk wi^T
      yk = xr wk^T + xi wj^T - xj wi^T + xk wr^T
    """
    # Slice or pad if teacher dim differs from 4*d_out / 4*d_in
    r_out, r_in = 4 * d_out, 4 * d_in
    m = m_real.float()
    if m.shape[0] >= r_out:
        m = m[:r_out]
    else:
        m = F.pad(m, (0, 0, 0, r_out - m.shape[0]))
    if m.shape[1] >= r_in:
        m = m[:, :r_in]
    else:
        m = F.pad(m, (0, r_in - m.shape[1]))

    # Reshape into (d_out, 4_out, d_in, 4_in) matching interleaved quaternion layout (..., d, 4)
    # Wait: QLinear takes x of shape (..., d_in, 4) -> contiguous real layout is [d0_r, d0_i, d0_j, d0_k, ...]
    b = m.reshape(d_out, 4, d_in, 4).permute(1, 3, 0, 2)  # (4_out, 4_in, d_out, d_in)
    wr = 0.25 * (b[0, 0] + b[1, 1] + b[2, 2] + b[3, 3])
    wi = 0.25 * (-b[0, 1] + b[1, 0] + b[2, 3] - b[3, 2])
    wj = 0.25 * (-b[0, 2] - b[1, 3] + b[2, 0] + b[3, 1])
    wk = 0.25 * (-b[0, 3] + b[1, 2] - b[2, 1] + b[3, 0])
    return torch.stack((wr, wi, wj, wk), dim=-1).contiguous()


def verify_hamilton_projection() -> None:
    """Self-test: projecting an exact Hamilton block matrix recovers W to < 1e-6."""
    torch.manual_seed(0)
    ql = QLinear(16, 24)
    w = ql.weight.detach().float()  # (24, 16, 4)
    # Construct exact real matrix M such that y_flat = x_flat @ M^T
    eye = torch.eye(16 * 4)
    with torch.no_grad():
        y = ql(eye.view(64, 16, 4)).reshape(64, 24 * 4)
    m_real = y.T  # (24*4, 16*4)
    w_rec = project_real_to_qlinear(m_real, 24, 16)
    err = (w_rec - w).abs().max().item()
    assert err < 1e-5, f"Hamilton projection roundtrip error {err}"
    print(f"[PASS] Exact Frobenius Hamilton projection verified (roundtrip err={err:.2e})")


@torch.no_grad()
def transplant_teacher_weights(teacher: nn.Module, student: QuatBookLM) -> None:
    """Transplant teacher embeddings, RMSNorm gains, and Hamilton-projected linears."""
    t_model = teacher.model
    d_q = student.cfg.d_quat
    d_real = 4 * d_q

    # 1. Exact embedding + tied lm_head transplant
    t_emb = t_model.embed_tokens.weight.detach()
    assert t_emb.shape == student.embed.weight.shape, (
        f"Embed shape mismatch: teacher {t_emb.shape} vs student {student.embed.weight.shape}"
    )
    student.embed.weight.copy_(t_emb.to(device=student.embed.weight.device, dtype=student.embed.weight.dtype))
    if student.logit_scale is not None:
        student.logit_scale.fill_(1.0)  # Exact match to teacher's unscaled tied lm_head for hidden-state alignment

    # 2. Final RMSNorm gain (mean over each 4-tuple of teacher norm gains)
    if hasattr(t_model, "norm") and hasattr(t_model.norm, "weight"):
        g = t_model.norm.weight.detach().float().view(d_q, 4).mean(dim=-1)
        student.final_norm.gain.copy_(g.to(device=student.final_norm.gain.device, dtype=student.final_norm.gain.dtype))

    # 3. Strided layer-to-layer Hamilton projection
    t_layers = t_model.layers
    n_t = len(t_layers)
    n_s = len(student.blocks)
    stride_idx = [min(n_t - 1, int(round((i + 1) * n_t / n_s)) - 1) for i in range(n_s)]
    print(f"Transplanting strided teacher layers {stride_idx} -> student layers 0..{n_s - 1}")

    for s_idx, t_idx in enumerate(stride_idx):
        tl = t_layers[t_idx]
        sb = student.blocks[s_idx]

        # Norms
        g1 = tl.input_layernorm.weight.detach().float().view(d_q, 4).mean(dim=-1)
        g2 = tl.post_attention_layernorm.weight.detach().float().view(d_q, 4).mean(dim=-1)
        sb.norm1.gain.copy_(g1.to(device=sb.norm1.gain.device, dtype=sb.norm1.gain.dtype))
        sb.norm2.gain.copy_(g2.to(device=sb.norm2.gain.device, dtype=sb.norm2.gain.dtype))

        # Attention projections (Bid / Ask / Val / Out)
        sa = tl.self_attn
        sb.attn.w_bid.weight.copy_(
            project_real_to_qlinear(sa.q_proj.weight.detach(), d_q, d_q).to(
                device=sb.attn.w_bid.weight.device, dtype=sb.attn.w_bid.weight.dtype
            )
        )
        sb.attn.w_ask.weight.copy_(
            project_real_to_qlinear(sa.k_proj.weight.detach(), sb.attn.d_kv, d_q).to(
                device=sb.attn.w_ask.weight.device, dtype=sb.attn.w_ask.weight.dtype
            )
        )
        sb.attn.w_val.weight.copy_(
            project_real_to_qlinear(sa.v_proj.weight.detach(), sb.attn.d_kv, d_q).to(
                device=sb.attn.w_val.weight.device, dtype=sb.attn.w_val.weight.dtype
            )
        )
        sb.attn.w_out.weight.copy_(
            project_real_to_qlinear(sa.o_proj.weight.detach(), d_q, d_q).to(
                device=sb.attn.w_out.weight.device, dtype=sb.attn.w_out.weight.dtype
            )
        )

        # FFN projections (SwiGLU gate / up / down)
        mlp = tl.mlp
        d_ffn = sb.ffn.w_up.d_out
        sb.ffn.w_gate.weight.copy_(
            project_real_to_qlinear(mlp.gate_proj.weight.detach(), d_ffn, d_q).to(
                device=sb.ffn.w_gate.weight.device, dtype=sb.ffn.w_gate.weight.dtype
            )
        )
        sb.ffn.w_up.weight.copy_(
            project_real_to_qlinear(mlp.up_proj.weight.detach(), d_ffn, d_q).to(
                device=sb.ffn.w_up.weight.device, dtype=sb.ffn.w_up.weight.dtype
            )
        )
        sb.ffn.w_down.weight.copy_(
            project_real_to_qlinear(mlp.down_proj.weight.detach(), d_q, d_ffn).to(
                device=sb.ffn.w_down.weight.device, dtype=sb.ffn.w_down.weight.dtype
            )
        )


def _clean_wikitext(txt: str) -> str:
    """Strip raw WikiText-2 placeholder artifacts (<unk>, @-@, @.@, @,@)."""
    txt = txt.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
    lines = [ln for ln in txt.splitlines() if "<unk>" not in ln and not ln.strip().startswith("=")]
    return "\n".join(lines)


def build_token_stream(tokenizer, files: List[Path], max_chars_per_file: int = 8_000_000) -> torch.Tensor:
    chunks: List[int] = []
    for p in files:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")[:max_chars_per_file]
        if "wikitext" in str(p).lower():
            txt = _clean_wikitext(txt)
        ids = tokenizer.encode(txt, add_special_tokens=False)
        chunks.extend(ids)
        if tokenizer.eos_token_id is not None:
            chunks.append(tokenizer.eos_token_id)
    return torch.tensor(chunks, dtype=torch.long)


def compute_auroc(scores: torch.Tensor, labels: torch.Tensor, max_pts: int = 8192) -> float:
    if scores.numel() > max_pts:
        idx = torch.randperm(scores.numel(), device=scores.device)[:max_pts]
        scores, labels = scores[idx], labels[idx]
    pos = scores[labels].float()
    neg = scores[~labels].float()
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item()


@torch.no_grad()
def evaluate_model(
    model: QuatBookLM, val_ids: torch.Tensor, seq_len: int, dev: torch.device, n_batches: int = 24
) -> Dict[str, float]:
    model.eval()
    ce_sum = 0.0
    toks = 0
    confs, corrs = [], []
    step_sz = seq_len + 1
    max_start = len(val_ids) - step_sz
    for i in range(n_batches):
        s = (i * step_sz) % max(1, max_start)
        seg = val_ids[s : s + step_sz].unsqueeze(0).to(dev)
        x, y = seg[:, :-1], seg[:, 1:]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x)
            logits = out["logits"].float()
        ce_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").item()
        toks += y.numel()
        preds = logits.argmax(dim=-1)
        corrs.append((preds == y).reshape(-1))
        confs.append(out["confidence"].float().reshape(-1))
    val_ce = ce_sum / max(1, toks)
    val_ppl = math.exp(min(20.0, val_ce))
    c_all = torch.cat(confs)
    y_all = torch.cat(corrs)
    acc = y_all.float().mean().item()
    auroc = compute_auroc(c_all, y_all)
    sel_m = c_all > 0.5
    sel_acc = y_all[sel_m].float().mean().item() if sel_m.any() else 0.0
    return {
        "val_ce": round(val_ce, 4),
        "val_ppl": round(val_ppl, 2),
        "acc": round(acc, 4),
        "auroc": round(auroc, 4),
        "sel_acc_05": round(sel_acc, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--n-kv-heads", type=int, default=8)
    parser.add_argument("--full-attn-every", type=int, default=0)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--ffn-mult", type=float, default=2.5)
    parser.add_argument("--residual-rank", type=int, default=0)
    parser.add_argument("--add-residual-rank", type=int, default=0,
                        help="Zero-seam upgrade: inject low-rank real residual into a resumed residual_rank=0 ckpt.")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--temp", type=float, default=1.5)
    parser.add_argument("--anneal-hid", action="store_true")
    parser.add_argument("--use-jsd", action="store_true",
                        help="Use symmetric Jensen-Shannon Divergence instead of forward-only Top-K KL.")
    parser.add_argument("--layer-align", action="store_true",
                        help="MOHAWK-style strided intermediate layer-wise cosine alignment during warmup.")
    parser.add_argument("--mtp-weight", type=float, default=0.0,
                        help="Weight for auxiliary Multi-Token Prediction (t+2) head (discarded at inference).")
    parser.add_argument("--polish-embed-steps", type=int, default=0,
                        help="Final low-VRAM SGD+momentum polish steps with unfrozen embed/lm_head.")
    parser.add_argument("--polish-lr", type=float, default=5e-4)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--train-bin", type=str, default="")
    parser.add_argument("--val-bin", type=str, default="")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--results-json", type=str, default="benchmarks/results_distill_smollm2.json")
    parser.add_argument("--out-dir", type=str, default="checkpoints/quatbook_distilled_smollm2_1.7b")
    args = parser.parse_args()

    verify_hamilton_projection()
    dev = torch.device("cuda")

    print(f"\n=== Loading Teacher: {args.teacher} (bf16, local_files_only=True) ===")
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, local_files_only=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    t_cfg = teacher.config
    d_real = int(t_cfg.hidden_size)
    assert d_real % 4 == 0, f"Teacher hidden_size={d_real} must be divisible by 4"
    d_quat = d_real // 4
    n_heads = int(t_cfg.num_attention_heads)
    if d_quat % n_heads != 0:
        n_heads = 16
    vocab_size = int(t_cfg.vocab_size)
    rope_base = float(getattr(t_cfg, "rope_theta", 10000.0))

    print(
        f"Teacher loaded | d_real={d_real} (d_quat={d_quat}), L={t_cfg.num_hidden_layers}, "
        f"V={vocab_size}, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    if args.train_bin and Path(args.train_bin).exists():
        print(f"\n=== Loading Zero-Copy Memmap Corpus: {args.train_bin} ===")
        train_mm = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
        val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
        train_ids = train_mm
        val_ids = torch.from_numpy(np.array(val_mm[:131072], dtype=np.int64))
        print(f"Memmap Train tokens: {len(train_ids):,} | Val tokens: {len(val_ids):,}")
    else:
        # Tokenize local multi-domain training & validation corpora with teacher's exact tokenizer
        print("\n=== Tokenizing Multi-Domain Corpus (WikiText-2 + Python-Stdlib + TinyShakespeare) ===")
        train_ids = build_token_stream(
            tokenizer,
            [Path("data/wikitext2/train.txt"), Path("data/pycode_stdlib.txt"), Path("data/tinyshakespeare.txt")],
        )
        val_ids = build_token_stream(tokenizer, [Path("data/wikitext2/valid.txt")])
        print(f"Train tokens: {len(train_ids):,} | Val (WikiText-2) tokens: {len(val_ids):,}")

    # Build or resume QuatBook student matching teacher's exact width & vocab
    if args.resume and Path(args.resume).exists():
        print(f"Resuming student from {args.resume} ...")
        student, s_cfg = load_safetensors_bundle(args.resume, device=str(dev))
        if args.add_residual_rank > 0 and s_cfg.residual_rank == 0:
            print(f"Zero-seam upgrading resumed student: residual_rank 0 -> {args.add_residual_rank} (res_b=0)")
            cfg_dict = dict(s_cfg.__dict__)
            cfg_dict["residual_rank"] = args.add_residual_rank
            new_cfg = QuatBookConfig(**cfg_dict)
            upgraded = QuatBookLM(new_cfg).to(device=dev, dtype=torch.bfloat16)
            missing, unexpected = upgraded.load_state_dict(student.state_dict(), strict=False)
            assert not unexpected, f"Unexpected keys during residual_rank upgrade: {unexpected}"
            print(f"  Injected {len(missing)} low-rank residual tensors (res_a/res_b), 0 unexpected keys.")
            student, s_cfg = upgraded, new_cfg
        student = student.to(device=dev, dtype=torch.bfloat16)
    else:
        s_cfg = QuatBookConfig(
            vocab_size=vocab_size,
            d_quat=d_quat,
            n_layers=args.n_layers,
            n_heads=n_heads,
            n_kv_heads=args.n_kv_heads,
            window_size=args.window_size,
            chunk_size=32,
            ffn_mult=args.ffn_mult,
            rope_base=rope_base,
            full_attn_every=args.full_attn_every,
            residual_rank=args.residual_rank,
            tie_embeddings=True,
            alpha_ce=0.5,
            lambda_cal=0.5,
            qlinear_mode="auto",
            use_local_rotation=False,  # fast-T2 Triton kernel + FlashAttention-2 on hybrid layers
        )
        student = QuatBookLM(s_cfg).to(device=dev, dtype=torch.bfloat16)
        transplant_teacher_weights(teacher, student)

    # Optional auxiliary Multi-Token Prediction (t+2) bottleneck head (training-only, 0 inference cost)
    mtp_head: nn.Module | None = None
    if args.mtp_weight > 0.0:
        mtp_r = 256
        mtp_head = nn.Sequential(
            nn.Linear(d_real, mtp_r, bias=False),
            nn.SiLU(),
            nn.Linear(mtp_r, d_real, bias=False),
        ).to(device=dev, dtype=torch.float32)
        nn.init.zeros_(mtp_head[2].weight)
        print(f"Enabled Multi-Token Prediction (t+2) head: +{sum(p.numel() for p in mtp_head.parameters())/1e6:.2f}M train-only params (w={args.mtp_weight})")

    # Precompute strided teacher layer indices for MOHAWK intermediate layer alignment
    n_t_layers = len(teacher.model.layers)
    n_s_layers = len(student.blocks)
    align_pairs: List[Tuple[int, int]] = []
    if args.layer_align:
        # Align every 2nd student block (including the last) to strided teacher hidden_states[t_idx+1]
        for s_i in range(1, n_s_layers, 2):
            t_i = min(n_t_layers - 1, int(round((s_i + 1) * n_t_layers / n_s_layers)) - 1)
            align_pairs.append((s_i, t_i + 1))
        print(f"Enabled MOHAWK intermediate layer alignment pairs (student_blk -> teacher_hid): {align_pairs}")

    # Freeze transplanted embeddings/lm_head to save ~1.2 GB AdamW state & preserve teacher vocab geometry
    student.embed.weight.requires_grad_(False)
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    if mtp_head is not None:
        trainable_params.extend(list(mtp_head.parameters()))
    total_p = sum(p.numel() for p in student.parameters())
    train_p = sum(p.numel() for p in trainable_params)
    print(
        f"Student QuatBook | total={total_p/1e6:.2f}M, trainable_backbone={train_p/1e6:.2f}M | "
        f"VRAM after init={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    # Measure Teacher baseline Val PPL on WikiText-2
    with torch.no_grad():
        t_ce, t_toks = 0.0, 0
        step_sz = args.seq_len + 1
        for i in range(24):
            s = (i * step_sz) % (len(val_ids) - step_sz)
            seg = val_ids[s : s + step_sz].unsqueeze(0).to(dev)
            t_out = teacher(seg[:, :-1]).logits.float()
            t_ce += F.cross_entropy(t_out.reshape(-1, vocab_size), seg[:, 1:].reshape(-1), reduction="sum").item()
            t_toks += seg[:, 1:].numel()
        teacher_ppl = math.exp(min(20.0, t_ce / max(1, t_toks)))
    print(f"Teacher ({args.teacher}) WikiText-2 Val PPL: {teacher_ppl:.2f}")

    pre_eval = evaluate_model(student, val_ids, args.seq_len, dev)
    print(f"Student BEFORE distillation (Hamilton-projected): {pre_eval}")

    # Optimizer: cast trainable params to fp32? No — keep bf16 weights + SGD/AdamW or fp32 master for 84M (~1.0 GB)
    # 84M params in fp32 + AdamW (m, v) = 84M * 12 B = 1.01 GB -> fits cleanly in 8 GB!
    for p in trainable_params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, foreach=False)

    def lr_fn(step: int) -> float:
        warm = max(20, args.steps // 10)
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, args.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    print(
        f"\n=== Stage 2: Hidden-State Alignment + Top-{args.topk} KL + CE + Risk Cal "
        f"({args.steps} steps, eff_bs={args.batch_size * args.grad_accum}, N={args.seq_len}) ==="
    )
    t_start = time.perf_counter()
    toks_seen = 0
    max_pos = len(train_ids) - (args.seq_len + 1)
    T = args.temp
    best_val_ppl = 1e9
    out_dir = Path(args.out_dir)

    student.train()
    for step in range(1, args.steps + 1):
        if not args.resume:
            student.set_beta(2.0 + 8.0 * (step / args.steps))
        opt.zero_grad(set_to_none=True)
        kl_acc = 0.0
        hid_acc = 0.0
        ce_acc = 0.0
        cal_acc = 0.0
        la_acc = 0.0
        mtp_acc = 0.0
        align_w = max(0.0, 0.25 * (1.0 - step / max(1.0, 0.40 * args.steps))) if args.layer_align else 0.0

        for _ in range(args.grad_accum):
            starts = torch.randint(0, max_pos, (args.batch_size,)).tolist()
            if isinstance(train_ids, np.memmap):
                batch = torch.from_numpy(
                    np.stack([train_ids[s : s + args.seq_len + 1] for s in starts]).astype(np.int64)
                ).to(dev, non_blocking=True)
            else:
                batch = torch.stack([train_ids[s : s + args.seq_len + 1] for s in starts]).to(dev, non_blocking=True)
            x, y = batch[:, :-1], batch[:, 1:]

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                need_hids = (align_w > 0.0)
                t_out = teacher.model(x, use_cache=False, output_hidden_states=need_hids)
                t_hid = t_out.last_hidden_state  # (B, N, d_real) post-RMSNorm!
                t_mid = {s_i: t_out.hidden_states[t_hi].detach() for s_i, t_hi in align_pairs} if need_hids else {}
                t_logits = teacher.lm_head(t_hid)
                top_vals, top_idx = torch.topk(t_logits, k=args.topk, dim=-1)
                t_probs_top = F.softmax(top_vals.float() / T, dim=-1)
                del t_out, t_logits, top_vals

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                # Manual student forward to expose post-final_norm & intermediate hidden states
                h = student._embed_tokens(x)
                mu_list, z_list = [], []
                la_loss = torch.zeros((), device=dev, dtype=torch.float32)
                for b_idx, blk in enumerate(student.blocks):
                    if args.grad_checkpoint:
                        h, mu, z_sum, _ = grad_ckpt(blk, h, False, use_reentrant=False)
                    else:
                        h, mu, z_sum, _ = blk(h, return_state=False)
                    mu_list.append(mu.mean(dim=1))
                    z_list.append(z_sum)
                    if b_idx in t_mid:
                        s_mid = h.reshape(x.shape[0], x.shape[1], -1).float()
                        la_loss = la_loss + (1.0 - F.cosine_similarity(s_mid, t_mid[b_idx].float(), dim=-1)).mean()
                if t_mid:
                    la_loss = la_loss / len(t_mid)
                    del t_mid
                x_final = student.final_norm(h)
                s_hid = x_final.reshape(x.shape[0], x.shape[1], -1)
                s_logits = student._compute_logits(s_hid)
                s_conf, _ = student._compute_risk_confidence(s_logits, x_final, s_hid, mu_list, z_list)

                # 1. Dense 2048-dim Hidden-State Alignment (MSE + Cosine -> aligns directly to frozen lm_head!)
                s_hf = s_hid.float()
                t_hf = t_hid.float()
                mse_hid = F.mse_loss(s_hf, t_hf)
                cos_hid = (1.0 - F.cosine_similarity(s_hf, t_hf, dim=-1)).mean()
                hid_loss = mse_hid + 2.0 * cos_hid

                # 2. Top-K KL or Symmetric JSD divergence
                s_top = torch.gather(s_logits.float(), dim=-1, index=top_idx)
                if args.use_jsd:
                    q_top = F.softmax(s_top / T, dim=-1)
                    m_top = 0.5 * (t_probs_top + q_top)
                    log_m = torch.log(m_top.clamp(min=1e-9))
                    kl_pm = (t_probs_top * (torch.log(t_probs_top.clamp(min=1e-9)) - log_m)).sum(dim=-1).mean()
                    kl_qm = (q_top * (torch.log(q_top.clamp(min=1e-9)) - log_m)).sum(dim=-1).mean()
                    kl_loss = 0.5 * (kl_pm + kl_qm) * (T * T)
                else:
                    s_log_probs_top = F.log_softmax(s_top / T, dim=-1)
                    kl_loss = (t_probs_top * (torch.log(t_probs_top.clamp(min=1e-9)) - s_log_probs_top)).sum(dim=-1).mean() * (T * T)

                # 3. Hard CE + BCE Risk Calibration
                ce_loss = F.cross_entropy(s_logits.float().reshape(-1, vocab_size), y.reshape(-1))
                with torch.no_grad():
                    is_corr = (s_logits.argmax(dim=-1) == y).float().reshape(-1)
                with torch.autocast(device_type="cuda", enabled=False):
                    cal_loss = F.binary_cross_entropy(s_conf.float().reshape(-1).clamp(1e-5, 1.0 - 1e-5), is_corr)

                # 4. Optional Multi-Token Prediction (t+2 auxiliary lookahead)
                if mtp_head is not None and x.shape[1] > 2:
                    h_t2 = s_hid[:, :-1] + mtp_head(s_hid[:, :-1].float()).to(s_hid.dtype)
                    mtp_logits = student._compute_logits(h_t2)
                    mtp_loss = F.cross_entropy(mtp_logits.reshape(-1, vocab_size), y[:, 1:].reshape(-1))
                    del mtp_logits
                else:
                    mtp_loss = torch.zeros((), device=dev, dtype=torch.float32)

                # Anneal hid_loss -> 0 when --anneal-hid is set so sharp JSD/KL + CE dominate Top-1 accuracy!
                if args.anneal_hid:
                    hid_w = max(0.0, 0.3 * (1.0 - step / max(1.0, 0.25 * args.steps)))
                    loss = (
                        hid_w * hid_loss
                        + align_w * la_loss
                        + 0.65 * kl_loss
                        + 0.45 * ce_loss
                        + 0.15 * cal_loss
                        + args.mtp_weight * mtp_loss
                    ) / args.grad_accum
                else:
                    loss = (
                        0.5 * hid_loss
                        + align_w * la_loss
                        + 0.6 * kl_loss
                        + 0.4 * ce_loss
                        + 0.3 * cal_loss
                        + args.mtp_weight * mtp_loss
                    ) / args.grad_accum

            loss.backward()
            hid_acc += hid_loss.item() / args.grad_accum
            kl_acc += kl_loss.item() / args.grad_accum
            ce_acc += ce_loss.item() / args.grad_accum
            cal_acc += cal_loss.item() / args.grad_accum
            la_acc += la_loss.item() / args.grad_accum
            mtp_acc += mtp_loss.item() / args.grad_accum
            toks_seen += x.numel()

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        sched.step()

        log_every = max(100, args.eval_every)
        if step in (1, 50, 200) or step % log_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - t_start
            vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            val_msg = ""
            if step >= log_every and (step % log_every == 0 or step == args.steps):
                ev = evaluate_model(student, val_ids, args.seq_len, dev, n_batches=24)
                student.train()
                val_msg = f" | val_PPL={ev['val_ppl']:6.2f} (acc={ev['acc']*100:4.1f}%, auroc={ev['auroc']:.3f})"
                if ev["val_ppl"] < best_val_ppl:
                    best_val_ppl = ev["val_ppl"]
                    save_safetensors_bundle(
                        student,
                        out_dir,
                        metadata={"teacher": args.teacher, "step": str(step), "val_ppl": str(best_val_ppl)},
                    )
                    tokenizer.save_pretrained(str(out_dir))
            extra = ""
            if args.layer_align:
                extra += f" | la={la_acc:.3f}"
            if args.mtp_weight > 0.0:
                extra += f" | mtp={mtp_acc:.3f}"
            print(
                f"  step {step:5d}/{args.steps} | hid={hid_acc:5.3f} | {'JSD' if args.use_jsd else 'KL'}={kl_acc:5.3f} | "
                f"CE={ce_acc:5.3f} | cal={cal_acc:4.3f}{extra} | {toks_seen/elapsed:6.0f} tok/s | VRAM={vram_gb:.2f}GB{val_msg}"
            )

    # Optional Stage 2.5: Unfrozen Embedding + Backbone Low-VRAM SGD+Momentum Polish
    if args.polish_embed_steps > 0:
        print(f"\n=== Stage 2.5: Unfrozen Embedding Polish ({args.polish_embed_steps} steps, SGD lr={args.polish_lr}) ===")
        del opt
        if mtp_head is not None:
            del mtp_head
            mtp_head = None
        gc.collect()
        torch.cuda.empty_cache()

        # Keep all weights in bf16 for SGD+momentum so 100.7M embed + 128M backbone fits cleanly in 8 GB!
        student = student.to(dtype=torch.bfloat16)
        student.embed.weight.requires_grad_(True)
        all_params = [p for p in student.parameters() if p.requires_grad]
        polish_opt = torch.optim.SGD(all_params, lr=args.polish_lr, momentum=0.9, weight_decay=0.01)
        polish_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            polish_opt, T_max=args.polish_embed_steps, eta_min=args.polish_lr * 0.1
        )
        student.train()
        for p_step in range(1, args.polish_embed_steps + 1):
            polish_opt.zero_grad(set_to_none=True)
            p_kl, p_ce = 0.0, 0.0
            for _ in range(args.grad_accum):
                starts = torch.randint(0, max_pos, (args.batch_size,)).tolist()
                if isinstance(train_ids, np.memmap):
                    batch = torch.from_numpy(
                        np.stack([train_ids[s : s + args.seq_len + 1] for s in starts]).astype(np.int64)
                    ).to(dev, non_blocking=True)
                else:
                    batch = torch.stack([train_ids[s : s + args.seq_len + 1] for s in starts]).to(dev, non_blocking=True)
                x, y = batch[:, :-1], batch[:, 1:]
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    t_logits = teacher(x, use_cache=False).logits
                    top_vals, top_idx = torch.topk(t_logits, k=args.topk, dim=-1)
                    t_probs_top = F.softmax(top_vals.float() / T, dim=-1)
                    del t_logits, top_vals
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    h = student._embed_tokens(x)
                    mu_list, z_list = [], []
                    for blk in student.blocks:
                        if args.grad_checkpoint:
                            h, mu, z_sum, _ = grad_ckpt(blk, h, False, use_reentrant=False)
                        else:
                            h, mu, z_sum, _ = blk(h, return_state=False)
                        mu_list.append(mu.mean(dim=1))
                        z_list.append(z_sum)
                    x_final = student.final_norm(h)
                    s_hid = x_final.reshape(x.shape[0], x.shape[1], -1)
                    s_logits = student._compute_logits(s_hid)
                    s_conf, _ = student._compute_risk_confidence(s_logits, x_final, s_hid, mu_list, z_list)
                    s_top = torch.gather(s_logits.float(), dim=-1, index=top_idx)
                    if args.use_jsd:
                        q_top = F.softmax(s_top / T, dim=-1)
                        m_top = 0.5 * (t_probs_top + q_top)
                        log_m = torch.log(m_top.clamp(min=1e-9))
                        kl_loss = 0.5 * (
                            (t_probs_top * (torch.log(t_probs_top.clamp(min=1e-9)) - log_m)).sum(dim=-1).mean()
                            + (q_top * (torch.log(q_top.clamp(min=1e-9)) - log_m)).sum(dim=-1).mean()
                        ) * (T * T)
                    else:
                        s_lp = F.log_softmax(s_top / T, dim=-1)
                        kl_loss = (t_probs_top * (torch.log(t_probs_top.clamp(min=1e-9)) - s_lp)).sum(dim=-1).mean() * (T * T)
                    ce_loss = F.cross_entropy(s_logits.float().reshape(-1, vocab_size), y.reshape(-1))
                    with torch.no_grad():
                        is_corr = (s_logits.argmax(dim=-1) == y).float().reshape(-1)
                    with torch.autocast(device_type="cuda", enabled=False):
                        cal_loss = F.binary_cross_entropy(s_conf.float().reshape(-1).clamp(1e-5, 1.0 - 1e-5), is_corr)
                    loss = (0.6 * kl_loss + 0.45 * ce_loss + 0.15 * cal_loss) / args.grad_accum
                loss.backward()
                p_kl += kl_loss.item() / args.grad_accum
                p_ce += ce_loss.item() / args.grad_accum
                toks_seen += x.numel()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            polish_opt.step()
            polish_sched.step()
            if p_step in (1, 100, args.polish_embed_steps) or p_step % 100 == 0:
                ev = evaluate_model(student, val_ids, args.seq_len, dev, n_batches=24)
                student.train()
                print(
                    f"  polish {p_step:4d}/{args.polish_embed_steps} | JSD/KL={p_kl:.3f} | CE={p_ce:.3f} | "
                    f"val_PPL={ev['val_ppl']:6.2f} (acc={ev['acc']*100:4.1f}%, auroc={ev['auroc']:.3f}) | "
                    f"VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}GB"
                )
                if ev["val_ppl"] < best_val_ppl:
                    best_val_ppl = ev["val_ppl"]
                    save_safetensors_bundle(
                        student,
                        out_dir,
                        metadata={"teacher": args.teacher, "stage": "polish", "val_ppl": str(best_val_ppl)},
                    )
                    tokenizer.save_pretrained(str(out_dir))
        del polish_opt
    else:
        del opt

    # Final evaluation
    del teacher
    if mtp_head is not None:
        del mtp_head
    gc.collect()
    torch.cuda.empty_cache()

    student = student.to(dtype=torch.bfloat16).eval()
    post_eval = evaluate_model(student, val_ids, args.seq_len, dev)
    print(f"\n=== Student AFTER Distillation ({toks_seen:,} tokens) ===")
    print(f"  Teacher ({args.teacher}) Val PPL: {teacher_ppl:.2f}")
    print(f"  Student BEFORE: {pre_eval}")
    print(f"  Student AFTER:  {post_eval}")

    # Save self-contained .safetensors bundle + teacher tokenizer.json (preserve best checkpoint)
    out_dir = Path(args.out_dir)
    if post_eval["val_ppl"] <= best_val_ppl or not (out_dir / "model.safetensors").exists():
        save_safetensors_bundle(
            student,
            out_dir,
            metadata={"teacher": args.teacher, "distill_tokens": str(toks_seen), "val_ppl": str(post_eval["val_ppl"])},
        )
        tokenizer.save_pretrained(str(out_dir))
        print(f"Saved distilled bundle to {out_dir}")
    else:
        print(f"Kept better checkpoint in {out_dir} (best_val_ppl={best_val_ppl:.2f} vs final={post_eval['val_ppl']:.2f})")

    # Benchmark decode speed + live generation samples!
    print("\n=== Live Generation Samples & Decode Speed (CUDA Graph) ===")
    cg = QuatBookCUDAGraphDecoder(student, batch_size=1, max_seq_len=max(512, args.seq_len + 128))
    prompts = [
        "The theory of general relativity describes gravity as",
        "def binary_search(arr, target):\n",
        "The Ship of Theseus is a famous thought experiment about",
    ]
    with torch.no_grad():
        for pr in prompts:
            ids = tokenizer.encode(pr, return_tensors="pt").to(dev)
            pre = student(ids, return_state=True)
            cg.load_states(pre["states"])
            tok = pre["logits"][:, -1].argmax(dim=-1)
            gen = [int(tok.item())]
            t0 = time.perf_counter()
            for _ in range(47):
                lg, cf = cg.step(tok)
                tok = lg.argmax(dim=-1)
                gen.append(int(tok.item()))
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            txt = tokenizer.decode(gen, skip_special_tokens=True)
            print(f"\nPrompt: {pr!r} ({len(gen)/sec:.1f} tok/s)")
            print(f"Output: {txt}")

    summary = {
        "teacher": args.teacher,
        "teacher_wt2_ppl": round(teacher_ppl, 2),
        "student_total_params": total_p,
        "student_trainable_params": train_p,
        "distill_tokens": toks_seen,
        "pre_eval": pre_eval,
        "post_eval": post_eval,
    }
    Path(args.results_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
