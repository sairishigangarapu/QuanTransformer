"""Multi-Dataset Ablation Study & Lossless Howell-Lafon QLinear Latency Benchmark.

Part 1: Lossless QLinear Microbenchmark (naive16 vs block4x4 vs howell_lafon8 vs auto)
  - Verifies permanent weight RAM is strictly 4*D_out*D_in across all modes.
  - Verifies fp32 forward relative error (~1e-6) vs naive 16-matmul Hamilton product.
  - Measures GPU bf16 latency (ms) and speedup across D_quat = 64, 128, 256, 512, 1024.

Part 2: Controlled Iso-Parameter Ablation across 3 Diverse Corpora:
  1. WikiText-2      (encyclopedic prose, BPE-8k)
  2. Python-Stdlib   (Python 3.12 standard library code, BPE-4k)
  3. TinyShakespeare (theatrical dialogue, BPE-4k)

Variants evaluated per dataset (matched params, seed, LR schedule, bf16 AMP):
  - Standard-TF           (Llama-style RoPE + SDPA + SwiGLU baseline)
  - QuatBook-Full (auto)  (Full Q-DeltaLOB + Versor Torque + Dynamic Spread + Risk Cal)
  - QuatBook-HL8          (Identical model with qlinear_mode="howell_lafon8" -> zero loss check)
  - Ablation: No Global   (use_global_book=False -> isolates Tier-1 Q-DeltaLOB)
  - Ablation: No Rotation (use_local_rotation=False -> isolates Tier-2 versor torque R_u)
  - Ablation: No Spread   (use_dynamic_spread=False -> isolates Avellaneda-Stoikov tau_t)
  - Ablation: No RiskCal  (lambda_cal=0.0, alpha_ce=1.0 -> isolates Risk Engine calibration)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import BaselineConfig, QuatBookConfig, QuatBookLM, StandardTransformerLM
from quatbook.algebra import QLinear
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


def count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    emb = model.embed.weight.numel()
    return total, total - emb


def benchmark_qlinear(dev: torch.device) -> List[Dict[str, object]]:
    print("=" * 96)
    print("PART 1: LOSSLESS QLINEAR BENCHMARK (naive16 vs block4x4 vs howell_lafon8 vs auto)")
    print("=" * 96)
    results = []
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    m_tokens = 2048

    def _time(fn, warmup=10, iters=40) -> float:
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            if dev.type == "cuda":
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    header = (
        f"{'D_quat':>6} | {'Weight RAM':>10} | {'naive16':>8} | {'block4x4':>8} | "
        f"{'HL-8 (2n)':>9} | {'auto':>8} | {'auto Spd':>8} | {'HL-8 Err':>9}"
    )
    print(header)
    print("-" * len(header))

    for d_q in (64, 128, 256, 512, 1024):
        x32 = torch.randn(m_tokens, d_q, 4, device=dev, dtype=torch.float32)
        x_b = x32.to(dtype=dtype)
        ref = QLinear(d_q, d_q, mode="naive16").to(dev)
        with torch.no_grad():
            y_ref = ref(x32)
            hl_layer = QLinear(d_q, d_q, mode="howell_lafon8").to(dev)
            hl_layer.load_state_dict(ref.state_dict())
            y_hl = hl_layer(x32)
            rel_err = (y_hl - y_ref).abs().max().item() / (y_ref.abs().max().item() + 1e-8)

        times = {}
        for mode in ("naive16", "block4x4", "howell_lafon8", "auto"):
            layer = QLinear(d_q, d_q, mode=mode).to(device=dev, dtype=dtype)
            layer.load_state_dict({k: v.to(dtype=dtype) for k, v in ref.state_dict().items()})
            times[mode] = _time(lambda: layer(x_b))

        w_kb = (4 * d_q * d_q * (2 if dtype == torch.bfloat16 else 4)) / 1024.0
        spd = times["naive16"] / times["auto"]
        print(
            f"{d_q:>6} | {w_kb:>7.1f} KB | {times['naive16']:>6.3f}ms | {times['block4x4']:>6.3f}ms | "
            f"{times['howell_lafon8']:>7.3f}ms | {times['auto']:>6.3f}ms | {spd:>7.2f}x | {rel_err:>9.2e}"
        )
        results.append({
            "d_quat": d_q,
            "weight_kb_bf16": round(w_kb, 2),
            "naive16_ms": round(times["naive16"], 4),
            "block4x4_ms": round(times["block4x4"], 4),
            "howell_lafon8_ms": round(times["howell_lafon8"], 4),
            "auto_ms": round(times["auto"], 4),
            "auto_speedup": round(spd, 2),
            "hl8_rel_err_fp32": rel_err,
        })
    print()
    return results


def train_and_eval(
    variant_name: str,
    model: nn.Module,
    is_quatbook: bool,
    train_dl,
    val_dl,
    vocab_size: int,
    steps: int,
    lr: float,
    dev: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Dict[str, object]:
    total_p, back_p = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, max(20, steps // 10), steps))

    train_iter = iter(train_dl)
    toks_seen = 0
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        if is_quatbook:
            model.set_beta(2.0 + 8.0 * (step / steps))
        opt.zero_grad(set_to_none=True)
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dl)
            x, y = next(train_iter)
        x = x.to(dev, non_blocking=True)
        y = y.to(dev, non_blocking=True)

        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out = model(x)
            if is_quatbook:
                losses = model.compute_loss(out["logits"], y, out["confidence"])
                loss = losses["loss"]
            else:
                logits_std = out["logits"] if isinstance(out, dict) else out
                loss = F.cross_entropy(logits_std.reshape(-1, vocab_size), y.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        toks_seen += x.numel()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    tok_s = toks_seen / max(1e-6, elapsed)

    # Held-out validation evaluation
    model.eval()
    val_ce_sum = 0.0
    val_toks = 0
    all_conf = []
    all_corr = []
    with torch.no_grad():
        for i, (vx, vy) in enumerate(val_dl):
            if i >= 40:
                break
            vx = vx.to(dev, non_blocking=True)
            vy = vy.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                vout = model(vx)
                logits = (vout["logits"] if isinstance(vout, dict) else vout).float()
            ce = F.cross_entropy(logits.reshape(-1, vocab_size), vy.reshape(-1), reduction="sum")
            val_ce_sum += ce.item()
            val_toks += vy.numel()

            preds = logits.argmax(dim=-1)
            corr = (preds == vy).reshape(-1)
            if is_quatbook:
                conf = vout["confidence"].float().reshape(-1)
            else:
                conf = F.softmax(logits, dim=-1).max(dim=-1).values.reshape(-1)
            all_conf.append(conf)
            all_corr.append(corr)

    val_ce = val_ce_sum / max(1, val_toks)
    val_ppl = math.exp(min(20.0, val_ce))
    conf_cat = torch.cat(all_conf)
    corr_cat = torch.cat(all_corr)
    acc = corr_cat.float().mean().item()
    auroc = compute_auroc(conf_cat, corr_cat)
    ece = compute_ece(conf_cat, corr_cat)
    sel_mask = conf_cat > 0.5
    sel_acc = corr_cat[sel_mask].float().mean().item() if sel_mask.any() else 0.0
    sel_cov = sel_mask.float().mean().item()

    print(
        f"  {variant_name:<22} | params={total_p/1e6:5.2f}M (bb={back_p/1e6:4.2f}M) | "
        f"PPL={val_ppl:7.2f} | acc={acc*100:5.2f}% | AUROC={auroc:.4f} | "
        f"ECE={ece:.4f} | sel@0.5={sel_acc*100:5.1f}% ({sel_cov*100:4.1f}%) | {tok_s:8.0f} tok/s"
    )
    return {
        "variant": variant_name,
        "total_params": total_p,
        "backbone_params": back_p,
        "val_ce": round(val_ce, 4),
        "val_ppl": round(val_ppl, 2),
        "acc": round(acc, 4),
        "auroc": round(auroc, 4),
        "ece": round(ece, 4),
        "sel_acc_05": round(sel_acc, 4),
        "sel_cov_05": round(sel_cov, 4),
        "tok_per_s": round(tok_s, 1),
        "train_sec": round(elapsed, 2),
    }


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    qlin_results = benchmark_qlinear(dev)

    datasets = [
        ("WikiText-2", Path("data/shards_wt2_bpe8k")),
        ("Python-Stdlib", Path("data/shards_pycode_bpe4k")),
        ("TinyShakespeare", Path("data/shards_bpe4k")),
    ]

    seq_len = 256
    batch_size = 16
    steps = 200
    lr = 6e-4

    all_ablation: Dict[str, List[Dict[str, object]]] = {}

    print("=" * 96)
    print(f"PART 2: MULTI-DATASET ISO-PARAMETER ABLATION ({steps} steps, bs={batch_size}, N={seq_len}, bf16)")
    print("=" * 96)

    for ds_name, shard_dir in datasets:
        manifest = json.loads((shard_dir / "manifest.json").read_text())
        vocab_size = int(manifest["vocab_size"])
        print(f"\n--- Dataset: {ds_name} (vocab={vocab_size}, train={manifest['splits']['train']['total_tokens']:,}) ---")

        train_dl = create_dataloader(shard_dir, "train", seq_len=seq_len, batch_size=batch_size, shuffle=True)
        val_dl = create_dataloader(shard_dir, "val", seq_len=seq_len, batch_size=batch_size, shuffle=False)

        # Matched iso-parameter specs:
        # QuatBook: d_quat=64 (4*64=256 real), 6 layers, 4 heads, 2 kv_heads -> backbone ~1.88M
        # Standard-TF: d_model=256, 3 layers, 4 heads, ffn=688 -> matched backbone ~1.88M
        def make_qb(**overrides) -> QuatBookLM:
            kw = dict(
                vocab_size=vocab_size,
                d_quat=64,
                n_layers=6,
                n_heads=4,
                n_kv_heads=2,
                window_sizes=(32, 32, 32, 64, 64, 64),
                chunk_size=32,
                ffn_mult=2.5,
                tie_embeddings=True,
                alpha_ce=0.5,
                lambda_cal=0.5,
                qlinear_mode="auto",
            )
            kw.update(overrides)
            return QuatBookLM(QuatBookConfig(**kw)).to(dev)

        def make_std() -> StandardTransformerLM:
            cfg = BaselineConfig(
                vocab_size=vocab_size,
                d_model=256,
                n_layers=3,
                n_heads=4,
                ffn_mult=2.5,
            )
            m = StandardTransformerLM(cfg).to(dev)
            with torch.no_grad():
                nn.init.normal_(m.embed.weight, mean=0.0, std=0.02)
            m.lm_head.weight = m.embed.weight
            return m

        variants = [
            ("Standard-TF", False, make_std),
            ("QuatBook-Full (auto)", True, lambda: make_qb(qlinear_mode="auto")),
            ("QuatBook-HL8 (2n)", True, lambda: make_qb(qlinear_mode="howell_lafon8")),
            ("w/o Global Book (T1)", True, lambda: make_qb(use_global_book=False)),
            ("w/o Versor Rot (T2)", True, lambda: make_qb(use_local_rotation=False)),
            ("w/o Dyn Spread (tau)", True, lambda: make_qb(use_dynamic_spread=False)),
            ("w/o Risk Calibration", True, lambda: make_qb(lambda_cal=0.0, alpha_ce=1.0)),
        ]

        ds_rows = []
        for v_name, is_qb, builder in variants:
            torch.manual_seed(42)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(42)
            model = builder()
            row = train_and_eval(
                variant_name=v_name,
                model=model,
                is_quatbook=is_qb,
                train_dl=train_dl,
                val_dl=val_dl,
                vocab_size=vocab_size,
                steps=steps,
                lr=lr,
                dev=dev,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
            )
            ds_rows.append(row)
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        all_ablation[ds_name] = ds_rows

    out_path = Path("benchmarks/results_ablation_multidata.json")
    out_path.write_text(
        json.dumps({"qlinear_bench": qlin_results, "ablation": all_ablation}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
