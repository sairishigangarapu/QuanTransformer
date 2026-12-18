"""Benchmark 6: Continuous Zero-Seam Horizontal Network Stitching on WikiText-2 (BPE-8k).

Grows a single QuatBook model horizontally during training:
    Stage 1: d_quat=32 (H=2, H_kv=1)  -> 150 steps
    Stitch1: 32 -> 48  (H=3, H_kv=1)  -> exact Val PPL delta logged -> 150 steps
    Stitch2: 48 -> 64  (H=4, H_kv=2)  -> exact Val PPL delta logged -> 150 steps
    (Total: 450 steps, strictly less total FLOPs than 400 full-width d_quat=64 steps!)
"""

from __future__ import annotations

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
def eval_val(model: QuatBookLM, val_dl, vocab_size: int, bpt: float, dev: torch.device, amp_dtype, use_amp: bool):
    model.eval()
    ce_sum, n = 0.0, 0
    for x, y in val_dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out = model(x)
            ce_sum += F.cross_entropy(out["logits"].reshape(-1, vocab_size), y.reshape(-1)).item()
        n += 1
        if n >= 25:
            break
    ce = ce_sum / n
    return ce, math.exp(min(20.0, ce)), (ce / math.log(2.0)) / bpt


def main() -> None:
    shard_dir = Path("/mnt/storage/Projects/Transformer/data/shards_wt2_bpe8k")
    manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    vocab_size = int(manifest["vocab_size"])
    val_bpt = float(manifest["splits"]["val"]["bytes_per_token"])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    seq_len, batch_size, grad_accum = 256, 8, 2
    train_dl = create_dataloader(shard_dir, "train", seq_len, batch_size, shuffle=True, num_workers=2)
    val_dl = create_dataloader(shard_dir, "val", seq_len, batch_size, shuffle=False, num_workers=0)
    train_iter = iter(train_dl)

    stages = [
        ("Stage1 (d=32)", 32, 2, 1, 150, 2.5e-3),
        ("Stage2 (d=48)", 48, 3, 1, 150, 1.5e-3),
        ("Stage3 (d=64)", 64, 4, 2, 150, 1.0e-3),
    ]

    torch.manual_seed(42)
    model = QuatBookLM(
        QuatBookConfig(
            vocab_size=vocab_size, d_quat=32, n_layers=6, n_heads=2, n_kv_heads=1,
            window_sizes=(16, 16, 32, 32, 32, 32), chunk_size=32,
            tie_embeddings=True, alpha_ce=0.7, risk_odds=2.5, lambda_cal=0.5,
        )
    ).to(dev)

    print(f"Continuous Horizontal Stitching on WikiText-2 BPE-8k | Device: {dev} | AMP: {amp_dtype}")
    t_total = time.perf_counter()
    report = []

    for idx, (label, dq, h, hkv, steps, lr) in enumerate(stages):
        if idx > 0:
            ce_pre, ppl_pre, _ = eval_val(model, val_dl, vocab_size, val_bpt, dev, amp_dtype, use_amp)
            p_old = sum(p.numel() for p in model.parameters())
            model = stitch_grow_width(model, new_d_quat=dq, new_n_heads=h, new_n_kv_heads=hkv)
            p_new = sum(p.numel() for p in model.parameters())
            ce_post, ppl_post, _ = eval_val(model, val_dl, vocab_size, val_bpt, dev, amp_dtype, use_amp)
            print(
                f"\n>>> STITCH {p_old:,} -> {p_new:,} params | "
                f"Val PPL pre={ppl_pre:.2f} -> post={ppl_post:.2f} (seam delta={ppl_post - ppl_pre:+.4f})"
            )

        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
        t0 = time.perf_counter()
        model.train()
        toks = 0

        for step in range(1, steps + 1):
            model.set_beta(2.0 + 6.0 * ((idx * 150 + step) / 450.0))
            opt.zero_grad(set_to_none=True)
            ce_val = 0.0
            for _ in range(grad_accum):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_dl)
                    x, y = next(train_iter)
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                toks += x.numel()
                with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(x)
                    losses = model.compute_loss(out["logits"], y, out["confidence"])
                    loss = losses["loss"] / grad_accum
                    ce_val += losses["ce_loss"].item() / grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        dt = time.perf_counter() - t0
        val_ce, val_ppl, val_bpb = eval_val(model, val_dl, vocab_size, val_bpt, dev, amp_dtype, use_amp)
        print(
            f"[{label}] params={n_params:,} | {toks/dt:,.0f} tok/s ({dt:.1f}s) | "
            f"Val CE={val_ce:.3f} | PPL={val_ppl:.1f} | BPB={val_bpb:.3f}"
        )
        report.append({
            "stage": label,
            "d_quat": dq,
            "params": n_params,
            "time_s": round(dt, 1),
            "tok_s": round(toks / dt, 0),
            "val_ce": round(val_ce, 4),
            "val_ppl": round(val_ppl, 2),
            "val_bpb": round(val_bpb, 4),
        })

    total_s = time.perf_counter() - t_total
    print(f"\nTotal stitched training wall-clock: {total_s:.1f}s | Final PPL: {report[-1]['val_ppl']} (BPB {report[-1]['val_bpb']})")
    out_json = Path("/mnt/storage/Projects/Transformer/benchmarks/results_stitching.json")
    out_json.write_text(json.dumps({"total_s": round(total_s, 1), "stages": report}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
