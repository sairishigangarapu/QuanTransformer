"""Benchmark 4: Real-Corpus Iso-Parameter Scaling Study on WikiText-2 (BPE-8k).

Compares three models under identical bf16 AMP training, batches, LR schedule & seed:
1. QuatBook-Pure    (Q-DeltaLOB + GBA 4:2, O(1) constant decode state)
2. QuatBook-Hybrid  (2:1 Q-DeltaLOB + FullQAttn lossless verbatim layers)
3. Standard-TF      (RoPE + Flash/SDPA Softmax MHA + SwiGLU, weight-tied)

Metrics:
- Total & backbone parameter count
- Training throughput (tok/s)
- Held-out Validation Cross-Entropy, Perplexity (PPL), and Bits-Per-Byte (BPB)
- Top-1 Next-Token Accuracy
- Error-Detection AUROC (c_t vs max-p), ECE (10-bin), and Selective Acc at c_t > 0.5
- Decode KV state footprint (KB) at N = seq_len and projected at N = 8192
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import BaselineConfig, QuatBookConfig, QuatBookLM, StandardTransformerLM
from quatbook.data import create_dataloader


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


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


def count_params(model: nn.Module, tied: bool = True) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    emb = model.embed.weight.numel() + (0 if tied else model.lm_head.weight.numel())
    return total, total - emb


def state_bytes_from_model(model: QuatBookLM, seq_len: int, dev: torch.device) -> float:
    x = torch.zeros(1, seq_len, dtype=torch.long, device=dev)
    with torch.no_grad():
        st = model(x, return_state=True)["states"]
    total = 0
    for s in st:
        if hasattr(s, "S_state"):
            for t in (s.S_state, s.Z_state, s.local_a_rot, s.local_a, s.local_v, s.prev_xbar):
                total += t.numel() * t.element_size()
        else:
            for t in (s.k_rot, s.k_raw, s.v):
                total += t.numel() * t.element_size()
    return total / 1024.0


def run_model(
    name: str,
    model: nn.Module,
    is_quatbook: bool,
    train_dl,
    val_dl,
    vocab_size: int,
    bytes_per_token: float,
    steps: int,
    grad_accum: int,
    lr: float,
    dev: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    seq_len: int,
) -> Dict[str, object]:
    total_p, back_p = count_params(model, tied=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, max(20, steps // 10), steps))

    train_iter = iter(train_dl)
    toks_seen = 0
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        if is_quatbook:
            model.set_beta(2.0 + 8.0 * (step / steps))
        opt.zero_grad(set_to_none=True)
        ce_val = 0.0
        for _ in range(grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_dl)
                x, y = next(train_iter)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            toks_seen += x.numel()

            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                if is_quatbook:
                    out = model(x)
                    losses = model.compute_loss(out["logits"], y, out["confidence"])
                    loss = losses["loss"] / grad_accum
                    ce_val += losses["ce_loss"].item() / grad_accum
                else:
                    logits = model(x)
                    l_raw = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
                    loss = l_raw / grad_accum
                    ce_val += l_raw.item() / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % max(1, steps // 4) == 0 or step == steps:
            dt = time.perf_counter() - t0
            print(f"[{name:15s}] step {step:4d}/{steps} | train CE={ce_val:.3f} | {toks_seen / dt:,.0f} tok/s", flush=True)

    train_tok_s = toks_seen / (time.perf_counter() - t0)

    # Full held-out validation pass (capped at 40 batches for consistency & speed)
    model.eval()
    val_ce_sum = 0.0
    n_val = 0
    confs_all, corr_all = [], []
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                if is_quatbook:
                    out = model(x)
                    logits = out["logits"]
                    conf = out["confidence"].reshape(-1)
                else:
                    logits = model(x)
                    conf = F.softmax(logits.float(), dim=-1).max(dim=-1).values.reshape(-1)
                val_ce_sum += F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1)).item()
            confs_all.append(conf)
            corr_all.append((logits.argmax(-1) == y).reshape(-1))
            n_val += 1
            if n_val >= 40:
                break

    val_ce = val_ce_sum / n_val
    val_ppl = math.exp(min(20.0, val_ce))
    val_bpb = (val_ce / math.log(2.0)) / bytes_per_token

    confs_t = torch.cat(confs_all)
    corr_t = torch.cat(corr_all)
    top1 = corr_t.float().mean().item() * 100.0
    auroc = compute_auroc(confs_t, corr_t)
    ece = compute_ece(confs_t, corr_t)

    hi = confs_t > 0.5
    sel_cov = hi.float().mean().item() * 100.0
    sel_acc = corr_t[hi].float().mean().item() * 100.0 if hi.any() else 0.0

    if is_quatbook:
        kv_kb = state_bytes_from_model(model, seq_len, dev)
    else:
        # 2 * n_layers * seq_len * d_model * 4 bytes (fp32 KV cache baseline comparison)
        kv_kb = (2 * model.cfg.n_layers * seq_len * model.cfg.d_model * 4) / 1024.0

    return {
        "model": name,
        "total_params": total_p,
        "backbone_params": back_p,
        "train_tok_s": round(train_tok_s, 0),
        "val_ce": round(val_ce, 4),
        "val_ppl": round(val_ppl, 2),
        "val_bpb": round(val_bpb, 4),
        "top1_acc": round(top1, 2),
        "auroc": round(auroc, 4),
        "ece": round(ece, 4),
        "sel_cov_05": round(sel_cov, 1),
        "sel_acc_05": round(sel_acc, 2),
        "kv_state_kb": round(kv_kb, 1),
    }


def main() -> None:
    shard_dir = Path("/mnt/storage/Projects/Transformer/data/shards_wt2_bpe8k")
    manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    vocab_size = int(manifest["vocab_size"])
    val_bpt = float(manifest["splits"]["val"]["bytes_per_token"])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    seq_len = 256
    batch_size = 8
    grad_accum = 2
    steps = 400
    lr = 2.0e-3

    print(f"WikiText-2 BPE-8k Iso-Parameter Study | Device: {dev} | AMP: {amp_dtype}")
    print(f"Vocab: {vocab_size} | SeqLen: {seq_len} | EffBatch: {batch_size*grad_accum} ({batch_size}x{grad_accum}) | Steps: {steps} ({steps*batch_size*grad_accum*seq_len:,} tokens)\n")

    results = []
    specs = [
        (
            "QuatBook-Pure",
            True,
            lambda: QuatBookLM(
                QuatBookConfig(
                    vocab_size=vocab_size, d_quat=64, n_layers=6, n_heads=4, n_kv_heads=2,
                    window_sizes=(16, 16, 32, 32, 32, 32), chunk_size=32,
                    full_attn_every=0, tie_embeddings=True, alpha_ce=0.7, risk_odds=2.5,
                )
            ),
        ),
        (
            "QuatBook-Hybrid",
            True,
            lambda: QuatBookLM(
                QuatBookConfig(
                    vocab_size=vocab_size, d_quat=64, n_layers=6, n_heads=4, n_kv_heads=2,
                    window_sizes=(16, 16, 32, 32, 32, 32), chunk_size=32,
                    full_attn_every=3, tie_embeddings=True, alpha_ce=0.7, risk_odds=2.5,
                )
            ),
        ),
        (
            "Standard-TF",
            False,
            lambda: (
                lambda m: (setattr(m.lm_head, "weight", m.embed.weight), m)[1]
            )(
                StandardTransformerLM(
                    BaselineConfig(vocab_size=vocab_size, d_model=192, n_layers=6, n_heads=6)
                )
            ),
        ),
    ]

    for name, is_qb, builder in specs:
        torch.manual_seed(42)
        train_dl = create_dataloader(shard_dir, "train", seq_len, batch_size, shuffle=True, num_workers=2)
        val_dl = create_dataloader(shard_dir, "val", seq_len, batch_size, shuffle=False, num_workers=0)
        model = builder().to(dev)
        res = run_model(
            name=name,
            model=model,
            is_quatbook=is_qb,
            train_dl=train_dl,
            val_dl=val_dl,
            vocab_size=vocab_size,
            bytes_per_token=val_bpt,
            steps=steps,
            grad_accum=grad_accum,
            lr=lr,
            dev=dev,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            seq_len=seq_len,
        )
        results.append(res)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n================ WIKITEXT-2 BPE-8K ISO-PARAMETER RESULTS ================")
    header = (
        f"{'Model':15s} | {'Total P':>9} | {'Back P':>9} | {'tok/s':>7} | "
        f"{'Val CE':>6} | {'PPL':>6} | {'BPB':>6} | {'Top1%':>5} | {'AUROC':>6} | "
        f"{'ECE':>6} | {'Sel@0.5':>7} | {'KV KB':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['model']:15s} | {r['total_params']:>9,} | {r['backbone_params']:>9,} | "
            f"{r['train_tok_s']:>7,.0f} | {r['val_ce']:>6.3f} | {r['val_ppl']:>6.1f} | "
            f"{r['val_bpb']:>6.3f} | {r['top1_acc']:>5.1f} | {r['auroc']:>6.4f} | "
            f"{r['ece']:>6.4f} | {r['sel_acc_05']:>6.1f}% | {r['kv_state_kb']:>7.1f}"
        )

    out_json = Path("/mnt/storage/Projects/Transformer/benchmarks/results_wikitext2_iso.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON results -> {out_json}")


if __name__ == "__main__":
    main()
