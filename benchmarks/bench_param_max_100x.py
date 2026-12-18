"""Benchmark 7: 100x Horizontal Parameter-Max Stitch Ladder on a Single 8GB RTX 4060.

Continuously grows ONE QuatBook model horizontally from ~1.5M -> ~134M params
(d_quat: 32 -> 64 -> 128 -> 256 -> 512, d_real: 128 -> 2048, fixed dh=16 for Triton)
while running real bf16 AMP + AdamW training steps & measuring Val PPL, seam delta,
throughput, and peak GPU VRAM at every stage.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import QuatBookConfig, QuatBookLM, stitch_grow_width
from quatbook.data import create_dataloader


@torch.no_grad()
def eval_val(model: QuatBookLM, val_dl, vocab_size: int, dev: torch.device, amp_dtype, use_amp: bool, n_batches: int = 8):
    model.eval()
    ce_sum, n = 0.0, 0
    for x, y in val_dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out = model(x)
            ce_sum += F.cross_entropy(out["logits"].reshape(-1, vocab_size), y.reshape(-1)).item()
        n += 1
        if n >= n_batches:
            break
    ce = ce_sum / n
    return ce, math.exp(min(20.0, ce))


def main() -> None:
    shard_dir = Path("/mnt/storage/Projects/Transformer/data/shards_wt2_bpe8k")
    manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    vocab_size = int(manifest["vocab_size"])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    seq_len = 128
    # Growth ladder keeping exact head_dim dh = 16 (optimal for Triton SRAM registers!)
    # (label, d_quat, n_heads, n_kv_heads, batch_size, steps, lr)
    stages = [
        ("S1 d=32  (1x)",    32,  2,  1, 8, 25, 2.5e-3),
        ("S2 d=64  (2.6x)",  64,  4,  2, 8, 15, 1.5e-3),
        ("S3 d=128 (7.8x)", 128,  8,  4, 8, 10, 1.0e-3),
        ("S4 d=256 (25x)",  256, 16,  4, 4,  8, 6.0e-4),
        ("S5 d=512 (87x)",  512, 32,  8, 2,  5, 3.0e-4),
        ("S6 d=768 (190x)", 768, 48, 12, 1,  3, 2.0e-4),
        ("S7 d=896 (256x)", 896, 56, 14, 1,  2, 1.5e-4),
    ]

    n_layers = 11  # d_quat=512 -> ~134M params (~100x over S1 d_quat=32!)
    torch.manual_seed(42)
    model = QuatBookLM(
        QuatBookConfig(
            vocab_size=vocab_size,
            d_quat=32,
            n_layers=n_layers,
            n_heads=2,
            n_kv_heads=1,
            window_size=32,
            chunk_size=32,
            tie_embeddings=True,
            alpha_ce=0.7,
            risk_odds=2.5,
            lambda_cal=0.5,
        )
    ).to(dev)

    base_params = sum(p.numel() for p in model.parameters())
    print(f"=== QUATBOOK 100x HORIZONTAL PARAM-MAX LADDER (L={n_layers}, dh=16, {dev}) ===")
    print(f"Base params (d_quat=32, d_real=128): {base_params:,}\n")

    val_dl = create_dataloader(shard_dir, "val", seq_len, 4, shuffle=False, num_workers=0)
    results = []
    t_all = time.perf_counter()

    for idx, (label, dq, h, hkv, bs, steps, lr) in enumerate(stages):
        try:
            if idx > 0:
                _, ppl_pre = eval_val(model, val_dl, vocab_size, dev, amp_dtype, use_amp)
                p_old = sum(p.numel() for p in model.parameters())
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                model = stitch_grow_width(model, new_d_quat=dq, new_n_heads=h, new_n_kv_heads=hkv)
                p_new = sum(p.numel() for p in model.parameters())
                _, ppl_post = eval_val(model, val_dl, vocab_size, dev, amp_dtype, use_amp)
                seam_delta = ppl_post - ppl_pre
                print(f">>> STITCH {p_old:,} -> {p_new:,} params ({p_new/base_params:.1f}x) | seam delta={seam_delta:+.2f} PPL", flush=True)
            else:
                seam_delta = 0.0

            n_params = sum(p.numel() for p in model.parameters())
            train_dl = create_dataloader(shard_dir, "train", seq_len, bs, shuffle=True, num_workers=0)
            train_iter = iter(train_dl)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

            model.train()
            toks = 0
            t0 = time.perf_counter()
            for step in range(1, steps + 1):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_dl)
                    x, y = next(train_iter)
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                toks += x.numel()

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(x)
                    losses = model.compute_loss(out["logits"], y, out["confidence"])
                    loss = losses["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev.type == "cuda" else 0.0
            val_ce, val_ppl = eval_val(model, val_dl, vocab_size, dev, amp_dtype, use_amp)

            print(
                f"[{label:16s}] params={n_params:>11,} ({n_params/base_params:5.1f}x) | "
                f"d_real={4*dq:>4} | {toks/dt:>7,.0f} tok/s | peak={peak_gb:.2f} GB | "
                f"Val PPL={val_ppl:6.1f} (CE={val_ce:.3f})",
                flush=True,
            )
            results.append({
                "stage": label,
                "d_quat": dq,
                "d_real": 4 * dq,
                "params": n_params,
                "multiplier": round(n_params / base_params, 2),
                "tok_s": round(toks / dt, 0),
                "peak_vram_gb": round(peak_gb, 2),
                "seam_delta_ppl": round(seam_delta, 3),
                "val_ce": round(val_ce, 4),
                "val_ppl": round(val_ppl, 2),
            })
            del opt
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except torch.OutOfMemoryError as oom:
            print(f"\n[OOM CEILING HIT at {label}] {str(oom).splitlines()[0]}", flush=True)
            break

    total_s = time.perf_counter() - t_all
    final_mult = results[-1]["params"] / base_params
    print(f"\nDONE in {total_s:.1f}s | Scaled {base_params:,} -> {results[-1]['params']:,} params ({final_mult:.1f}x) on a single 8GB GPU!")
    out_json = Path("/mnt/storage/Projects/Transformer/benchmarks/results_param_max_100x.json")
    out_json.write_text(json.dumps({"base_params": base_params, "final_multiplier": round(final_mult, 2), "total_s": round(total_s, 1), "stages": results}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
