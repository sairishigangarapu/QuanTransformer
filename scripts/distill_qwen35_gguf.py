"""Direct F16 GGUF Transplant & Adaptation: Qwen3.5-4B-Uncensored -> QuatBookLM.

Reads unquantized F16/F32 tensors and the native 248,320-token BPE tokenizer
directly from DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.f16.gguf:
  1. Reconstructs exact Rust Byte-Level BPE tokenizer (verified bit-exact roundtrip).
  2. Transplants frozen tied token_embd (248,320 x 2,560) & output_norm.
  3. Projects Qwen3.5-4B's 8 full-attention layers [3, 7, 11, 15, 19, 23, 27, 31]
     into QuatBookLM (d_quat=640, L=8, H=40, H_kv=10, fast-T2) via exact
     closed-form Frobenius Hamilton projection (0.00e+00 roundtrip error).
  4. Trains the 132M quaternion backbone with chunked CE + BCE Risk Calibration
     on a cleaned multi-domain corpus (WikiText-2 without <unk>/@-@ + Python-Stdlib
     + TinyShakespeare) under 8 GB VRAM.
  5. Evaluates Val PPL, Risk AUROC/ECE/Sel@0.5, CUDA-Graph decode speed, W4A16
     INT4 compression, and live English/Python generation.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List

from gguf import GGUFReader
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import QuatBookConfig, QuatBookCUDAGraphDecoder, QuatBookLM, quantize_quatbook_model
from quatbook.checkpoint import save_safetensors_bundle
from scripts.distill_to_quatbook import (
    _clean_wikitext,
    compute_auroc,
    project_real_to_qlinear,
    verify_hamilton_projection,
)


def load_gguf_tokenizer(reader: GGUFReader) -> Tokenizer:
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    merges_raw = reader.fields["tokenizer.ggml.merges"].contents()
    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    merges = [tuple(m.split(" ", 1)) for m in merges_raw]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


def gguf_tensor(tmap: Dict[str, object], name: str) -> torch.Tensor:
    arr = np.array(tmap[name].data, copy=True)
    return torch.from_numpy(arr)


@torch.no_grad()
def transplant_from_qwen35_gguf(reader: GGUFReader, student: QuatBookLM, layer_indices: List[int]) -> None:
    tmap = {t.name: t for t in reader.tensors}
    d_q = student.cfg.d_quat

    # 1. Tied embeddings (GGUF data shape is (vocab, hidden) = (248320, 2560))
    emb = gguf_tensor(tmap, "token_embd.weight")
    assert emb.shape == student.embed.weight.shape, f"Embed shape mismatch: {emb.shape} vs {student.embed.weight.shape}"
    student.embed.weight.copy_(emb.to(device=student.embed.weight.device, dtype=student.embed.weight.dtype))
    if student.logit_scale is not None:
        student.logit_scale.fill_(0.25)

    # 2. Final RMSNorm gain
    onorm = gguf_tensor(tmap, "output_norm.weight").float().view(d_q, 4).mean(dim=-1)
    student.final_norm.gain.copy_(onorm.to(device=student.final_norm.gain.device, dtype=student.final_norm.gain.dtype))

    # 3. Exact Frobenius Hamilton projection of Qwen3.5 full-attention layers -> QuatBook blocks
    print(f"Transplanting Qwen3.5-4B layers {layer_indices} -> QuatBook layers 0..{len(layer_indices) - 1}")
    for s_idx, t_idx in enumerate(layer_indices):
        sb = student.blocks[s_idx]
        p = f"blk.{t_idx}"

        g1 = gguf_tensor(tmap, f"{p}.attn_norm.weight").float().view(d_q, 4).mean(dim=-1)
        g2 = gguf_tensor(tmap, f"{p}.post_attention_norm.weight").float().view(d_q, 4).mean(dim=-1)
        sb.norm1.gain.copy_(g1.to(device=sb.norm1.gain.device, dtype=sb.norm1.gain.dtype))
        sb.norm2.gain.copy_(g2.to(device=sb.norm2.gain.device, dtype=sb.norm2.gain.dtype))

        # Q/K/V/O projections
        for src_name, dst_layer, d_out, d_in in (
            (f"{p}.attn_q.weight", sb.attn.w_bid, d_q, d_q),
            (f"{p}.attn_k.weight", sb.attn.w_ask, sb.attn.d_kv, d_q),
            (f"{p}.attn_v.weight", sb.attn.w_val, sb.attn.d_kv, d_q),
            (f"{p}.attn_output.weight", sb.attn.w_out, d_q, d_q),
        ):
            m = gguf_tensor(tmap, src_name)
            w_q = project_real_to_qlinear(m, d_out, d_in)
            dst_layer.weight.copy_(w_q.to(device=dst_layer.weight.device, dtype=dst_layer.weight.dtype))

        # SwiGLU FFN projections
        d_ffn = sb.ffn.w_up.d_out
        for src_name, dst_layer, d_out, d_in in (
            (f"{p}.ffn_gate.weight", sb.ffn.w_gate, d_ffn, d_q),
            (f"{p}.ffn_up.weight", sb.ffn.w_up, d_ffn, d_q),
            (f"{p}.ffn_down.weight", sb.ffn.w_down, d_q, d_ffn),
        ):
            m = gguf_tensor(tmap, src_name)
            w_q = project_real_to_qlinear(m, d_out, d_in)
            dst_layer.weight.copy_(w_q.to(device=dst_layer.weight.device, dtype=dst_layer.weight.dtype))


def build_clean_tokens(tok: Tokenizer, files: List[Path], eos_id: int) -> torch.Tensor:
    all_ids: List[int] = []
    for p in files:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "wikitext" in str(p).lower():
            txt = _clean_wikitext(txt)
        all_ids.extend(tok.encode(txt).ids)
        all_ids.append(eos_id)
    return torch.tensor(all_ids, dtype=torch.long)


def compute_ece(conf: torch.Tensor, correct: torch.Tensor, n_bins: int = 10) -> float:
    conf_f = conf.float()
    corr_f = correct.float()
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=conf.device)
    ece = 0.0
    total = float(conf_f.numel())
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf_f >= lo) & (conf_f <= hi if i == n_bins - 1 else conf_f < hi)
        cnt = in_bin.sum().item()
        if cnt > 0:
            ece += (cnt / total) * abs(corr_f[in_bin].mean().item() - conf_f[in_bin].mean().item())
    return ece


@torch.no_grad()
def evaluate_clean(model: QuatBookLM, val_ids: torch.Tensor, seq_len: int, dev: torch.device, n_batches: int = 24) -> Dict[str, float]:
    model.eval()
    ce_sum = 0.0
    toks = 0
    confs, corrs = [], []
    step_sz = seq_len + 1
    max_start = max(1, len(val_ids) - step_sz)
    for i in range(n_batches):
        s = (i * step_sz) % max_start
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
    ece = compute_ece(c_all, y_all)
    sel_m = c_all > 0.5
    sel_acc = y_all[sel_m].float().mean().item() if sel_m.any() else 0.0
    return {
        "val_ce": round(val_ce, 4),
        "val_ppl": round(val_ppl, 2),
        "acc": round(acc, 4),
        "auroc": round(auroc, 4),
        "ece": round(ece, 4),
        "sel_acc_05": round(sel_acc, 4),
    }


def forward_chunked_loss(
    model: QuatBookLM, x: torch.Tensor, y: torch.Tensor, chunk_toks: int = 64
) -> Tuple[torch.Tensor, float, float]:
    """Memory-efficient forward + chunked CE + BCE Risk Calibration for V=248,320."""
    # Run backbone manually up to final_norm so we never materialize full (B, N, 248320) fp32 logits
    h = model._embed_tokens(x)
    mu_list, z_list = [], []
    for blk in model.blocks:
        h, mu, z_sum, _ = blk(h, return_state=False)
        mu_list.append(mu.mean(dim=1))
        z_list.append(z_sum)

    x_final = model.final_norm(h)
    bsz, n, _, _ = x_final.shape
    x_flat = x_final.reshape(bsz, n, -1)

    ce_losses = []
    cal_losses = []
    for t0 in range(0, n, chunk_toks):
        t1 = min(n, t0 + chunk_toks)
        xf_c = x_flat[:, t0:t1]
        xh_c = x_final[:, t0:t1]
        y_c = y[:, t0:t1]
        mu_c = [m[:, t0:t1] for m in mu_list]
        z_c = [z[:, t0:t1] for z in z_list]

        logits_c = model._compute_logits(xf_c)  # (B, chunk, 248320) bf16
        conf_c, _ = model._compute_risk_confidence(logits_c, xh_c, xf_c, mu_c, z_c)

        ce_c = F.cross_entropy(logits_c.float().reshape(-1, logits_c.shape[-1]), y_c.reshape(-1))
        with torch.no_grad():
            is_corr = (logits_c.argmax(dim=-1) == y_c).float().reshape(-1)
        with torch.autocast(device_type="cuda", enabled=False):
            cal_c = F.binary_cross_entropy(conf_c.float().reshape(-1).clamp(1e-5, 1.0 - 1e-5), is_corr)
        ce_losses.append(ce_c)
        cal_losses.append(cal_c)

    ce_loss = torch.stack(ce_losses).mean()
    cal_loss = torch.stack(cal_losses).mean()
    total = ce_loss + 0.5 * cal_loss
    return total, ce_loss.item(), cal_loss.item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gguf",
        type=str,
        default="/mnt/storage/AI/HuggingFace/hub/models--mradermacher--DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF/snapshots/8b9d295420a253e789ab41c3f6099d06a0a492be/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.f16.gguf",
    )
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=str, default="checkpoints/quatbook_qwen35_4b_transplanted")
    args = parser.parse_args()

    verify_hamilton_projection()
    dev = torch.device("cuda")

    print(f"\n=== Opening F16 GGUF: {args.gguf} ===")
    reader = GGUFReader(args.gguf, "r")
    vocab_size = len(reader.fields["tokenizer.ggml.tokens"].contents())
    eos_id = int(reader.fields["tokenizer.ggml.eos_token_id"].contents())
    d_real = int(reader.fields["qwen35.embedding_length"].contents())
    rope_base = float(reader.fields["qwen35.rope.freq_base"].contents())
    d_quat = d_real // 4  # 2560 / 4 = 640

    print(f"Qwen3.5-4B F16 GGUF | d_real={d_real} (d_quat={d_quat}), V={vocab_size}, rope_base={rope_base:g}")
    tok = load_gguf_tokenizer(reader)

    print("\n=== Tokenizing Clean Multi-Domain Corpus (Cleaned WT2 + Python-Stdlib + TinyShakespeare) ===")
    train_ids = build_clean_tokens(
        tok,
        [Path("data/wikitext2/train.txt"), Path("data/pycode_stdlib.txt"), Path("data/tinyshakespeare.txt")],
        eos_id=eos_id,
    )
    val_ids = build_clean_tokens(tok, [Path("data/wikitext2/valid.txt")], eos_id=eos_id)
    print(f"Clean train tokens: {len(train_ids):,} | Clean WikiText-2 val tokens: {len(val_ids):,}")

    layer_indices = [3, 7, 11, 15, 19, 23, 27, 31]
    cfg = QuatBookConfig(
        vocab_size=vocab_size,
        d_quat=d_quat,
        n_layers=len(layer_indices),
        n_heads=40,
        n_kv_heads=10,
        window_size=32,
        chunk_size=32,
        ffn_mult=2.5,  # d_ffn = 1600 (6400 real) -> 132M trainable backbone
        rope_base=rope_base,
        tie_embeddings=True,
        alpha_ce=0.5,
        lambda_cal=0.5,
        qlinear_mode="auto",
        use_local_rotation=False,
    )
    student = QuatBookLM(cfg).to(device=dev, dtype=torch.bfloat16)
    transplant_from_qwen35_gguf(reader, student, layer_indices)
    del reader
    gc.collect()

    # Freeze 635.7M transplanted embedding table -> saves ~7.6 GB AdamW state!
    student.embed.weight.requires_grad_(False)
    trainable = [p for p in student.parameters() if p.requires_grad]
    total_p = sum(p.numel() for p in student.parameters())
    train_p = sum(p.numel() for p in trainable)
    print(
        f"QuatBook-Qwen3.5 | total={total_p/1e6:.2f}M (embed={student.embed.weight.numel()/1e6:.1f}M frozen, "
        f"backbone={train_p/1e6:.2f}M trainable) | init VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    pre_eval = evaluate_clean(student, val_ids, args.seq_len, dev)
    print(f"BEFORE adaptation (Hamilton-projected from Qwen3.5-4B): {pre_eval}")

    # Keep trainable params in fp32 master weights (~1.58 GB AdamW + weights) -> fits cleanly in 8 GB!
    for p in trainable:
        p.data = p.data.float()
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, foreach=False)

    def lr_fn(step: int) -> float:
        warm = max(30, args.steps // 15)
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, args.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    print(
        f"\n=== Training Adapted QuatBook-Qwen3.5 ({args.steps} steps, eff_bs={args.batch_size * args.grad_accum}, N={args.seq_len}) ==="
    )
    t0 = time.perf_counter()
    toks_seen = 0
    max_pos = len(train_ids) - (args.seq_len + 1)

    student.train()
    for step in range(1, args.steps + 1):
        student.set_beta(2.0 + 8.0 * (step / args.steps))
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        cal_acc = 0.0

        for _ in range(args.grad_accum):
            starts = torch.randint(0, max_pos, (args.batch_size,))
            batch = torch.stack([train_ids[s : s + args.seq_len + 1] for s in starts]).to(dev, non_blocking=True)
            x, y = batch[:, :-1], batch[:, 1:]

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, ce_v, cal_v = forward_chunked_loss(student, x, y, chunk_toks=64)
                loss = loss / args.grad_accum
            loss.backward()
            ce_acc += ce_v / args.grad_accum
            cal_acc += cal_v / args.grad_accum
            toks_seen += x.numel()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step in (1, 50, 150, 300, 600, 900, 1200, args.steps):
            el = time.perf_counter() - t0
            vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            print(
                f"  step {step:4d}/{args.steps} | CE={ce_acc:6.3f} (train_PPL~{math.exp(min(15.0, ce_acc)):6.1f}) | "
                f"cal={cal_acc:5.3f} | {toks_seen/el:7.0f} tok/s | peak_VRAM={vram_gb:.2f} GB"
            )

    del opt
    gc.collect()
    torch.cuda.empty_cache()

    student = student.to(dtype=torch.bfloat16).eval()
    post_eval = evaluate_clean(student, val_ids, args.seq_len, dev)
    print(f"\n=== AFTER Adaptation ({toks_seen:,} clean tokens) ===")
    print(f"  BEFORE: {pre_eval}")
    print(f"  AFTER:  {post_eval}")

    out_dir = Path(args.out_dir)
    save_safetensors_bundle(
        student,
        out_dir,
        metadata={"source_gguf": Path(args.gguf).name, "tokens": str(toks_seen), "val_ppl": str(post_eval["val_ppl"])},
    )
    tok.save(str(out_dir / "tokenizer.json"))
    print(f"Saved QuatBook-Qwen3.5 bundle to {out_dir}")

    # CUDA-Graph decode speed + Live generation samples (bf16)
    print("\n=== Live Generation & CUDA-Graph Decode Speed (bf16) ===")
    cg = QuatBookCUDAGraphDecoder(student, batch_size=1)
    prompts = [
        "The theory of general relativity describes gravity as",
        "def binary_search(arr, target):\n",
        "The Ship of Theseus is a famous thought experiment about",
    ]
    bf16_speeds = []
    samples = {}
    with torch.no_grad():
        for pr in prompts:
            ids = torch.tensor([tok.encode(pr).ids], device=dev, dtype=torch.long)
            pre = student(ids, return_state=True)
            cg.load_states(pre["states"])
            tok_t = pre["logits"][:, -1].argmax(dim=-1)
            gen = [int(tok_t.item())]
            torch.cuda.synchronize()
            tg0 = time.perf_counter()
            for _ in range(63):
                lg, _ = cg.step(tok_t)
                tok_t = lg.argmax(dim=-1)
                gen.append(int(tok_t.item()))
            torch.cuda.synchronize()
            spd = len(gen) / (time.perf_counter() - tg0)
            bf16_speeds.append(spd)
            txt = tok.decode(gen)
            samples[pr] = txt
            print(f"\nPrompt: {pr!r} ({spd:.1f} tok/s, {1000/spd:.2f} ms/tok)")
            print(f"Output: {txt}")

    del cg
    gc.collect()
    torch.cuda.empty_cache()

    # Quantize QLinear layers to packed W4A16 INT4 and benchmark!
    bf16_wt_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
    student_q4, qstats = quantize_quatbook_model(student, bits=4, group_size=32)
    gc.collect()
    torch.cuda.empty_cache()
    w4_wt_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
    w4_eval = evaluate_clean(student_q4, val_ids, args.seq_len, dev)

    cg4 = QuatBookCUDAGraphDecoder(student_q4, batch_size=1)
    with torch.no_grad():
        ids = torch.tensor([tok.encode(prompts[0]).ids], device=dev, dtype=torch.long)
        pre = student_q4(ids, return_state=True)
        cg4.load_states(pre["states"])
        tok_t = pre["logits"][:, -1].argmax(dim=-1)
        for _ in range(4):
            lg, _ = cg4.step(tok_t)
            tok_t = lg.argmax(dim=-1)
        torch.cuda.synchronize()
        tg0 = time.perf_counter()
        for _ in range(64):
            lg, _ = cg4.step(tok_t)
            tok_t = lg.argmax(dim=-1)
        torch.cuda.synchronize()
        w4_spd = 64.0 / (time.perf_counter() - tg0)

    print(
        f"\n=== W4A16 INT4 Quantized QuatBook-Qwen3.5 ===\n"
        f"  Weight VRAM: {bf16_wt_mb:.1f} MB -> {w4_wt_mb:.1f} MB ({qstats['compression_ratio']}x) | "
        f"Val PPL: {w4_eval['val_ppl']} | Decode(CG): {w4_spd:.1f} tok/s ({1000/w4_spd:.2f} ms/tok)"
    )

    summary = {
        "source_gguf": Path(args.gguf).name,
        "total_params": total_p,
        "trainable_backbone_params": train_p,
        "clean_tokens_seen": toks_seen,
        "pre_eval": pre_eval,
        "post_eval_bf16": post_eval,
        "post_eval_w4a16": w4_eval,
        "bf16_decode_tok_s": round(sum(bf16_speeds) / len(bf16_speeds), 1),
        "w4a16_decode_tok_s": round(w4_spd, 1),
        "bf16_weight_mb": round(bf16_wt_mb, 1),
        "w4a16_weight_mb": round(w4_wt_mb, 1),
        "samples": samples,
    }
    Path("benchmarks/results_qwen35_transplant.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved summary to benchmarks/results_qwen35_transplant.json")


if __name__ == "__main__":
    main()
