"""Production-grade trainer for QuatBookLM using zero-copy memmap shards & Fused Triton Q-DeltaLOB.

Usage:
    python3 train.py --shard-dir data/shards_bpe4k --preset small --seq-len 128 --steps 100
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import torch

from quatbook import QuatBookConfig, QuatBookLM, save_safetensors_bundle
from quatbook.data import QuatBookTokenizer, create_dataloader


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard-dir", type=str, required=True)
    p.add_argument("--preset", type=str, default="small", choices=["small", "15m", "125m", "1b"])
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--save-ckpt", type=str, default="checkpoints/quatbook.pt")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    train_dl = create_dataloader(args.shard_dir, "train", args.seq_len, args.batch_size, shuffle=True, num_workers=2)
    val_dl = create_dataloader(args.shard_dir, "val", args.seq_len, args.batch_size, shuffle=False, num_workers=0)
    vocab_size = train_dl.dataset.vocab_size

    cfg = QuatBookConfig.preset(args.preset, vocab_size=vocab_size)
    model = QuatBookLM(cfg).to(dev)
    n_params = sum(param.numel() for param in model.parameters())
    print(f"Device: {dev} | AMP: {amp_dtype} | Preset: {args.preset} | Vocab: {vocab_size} | Params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, min(20, args.steps // 5), args.steps))

    train_iter = iter(train_dl)
    t0 = time.perf_counter()
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum

    model.train()
    for step in range(1, args.steps + 1):
        model.set_beta(2.0 + 8.0 * (step / args.steps))
        opt.zero_grad(set_to_none=True)
        ce_acc, risk_acc = 0.0, 0.0

        for _ in range(args.grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_dl)
                x, y = next(train_iter)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)

            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                out = model(x)
                losses = model.compute_loss(out["logits"], y, out["confidence"])
                loss = losses["loss"] / args.grad_accum

            loss.backward()
            ce_acc += losses["ce_loss"].item() / args.grad_accum
            risk_acc += losses["risk_loss"].item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % max(1, args.steps // 4) == 0 or step == args.steps:
            elapsed = time.perf_counter() - t0
            tok_s = (step * toks_per_step) / elapsed
            print(f"Step {step:4d}/{args.steps} | CE={ce_acc:.3f} | Risk={risk_acc:.3f} | {tok_s:,.0f} tok/s")

    # Quick validation pass
    model.eval()
    val_ce, n_val = 0.0, 0
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                out = model(x)
                val_ce += torch.nn.functional.cross_entropy(out["logits"].reshape(-1, vocab_size), y.reshape(-1)).item()
            n_val += 1
            if n_val >= 10:
                break
    if n_val > 0:
        avg_val = val_ce / n_val
        print(f"Val CE: {avg_val:.3f} (PPL {math.exp(avg_val):.2f})")

    # Save production .safetensors bundle (model.safetensors + config.json + tokenizer.json)
    bundle_dir = Path(args.save_ckpt).with_suffix("")
    tok_src = Path(args.shard_dir) / "tokenizer.json"
    weights_path = save_safetensors_bundle(
        model,
        out_dir=bundle_dir,
        tokenizer_path=tok_src if tok_src.exists() else None,
        metadata={"step": args.steps, "preset": args.preset, "seq_len": args.seq_len},
    )
    print(f"Saved safetensors bundle -> {weights_path} ({weights_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
