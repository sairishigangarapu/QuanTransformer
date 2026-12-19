"""Train the 388.2M-param QuatBook Instruct model on a single 8GB RTX 4060 Laptop GPU.

Uses Zero-Seam Horizontal Network Stitching (L=11, dh=16) so early fluency and
instruction-following are learned cheaply at small widths, then preserved across
each horizontal expansion straight to 388,201,294 params (d_quat=896, d_real=3584):

    S1: d_quat= 32 (  1.53M params) -> WikiText-2 Pretrain + Refusal/Tool SFT
    S2: d_quat=128 ( 11.91M params) -> WikiText-2 Heal     + Refusal/Tool SFT
    S3: d_quat=512 (133.97M params) -> Healing             + Refusal/Tool SFT
    S4: d_quat=896 (388.20M params) -> Final Healing       + Refusal/Tool SFT (bs=1)

Saves a compact bf16 .safetensors bundle (~776 MB) to checkpoints/quatbook_388m_instruct/.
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

from quatbook import QuatBookConfig, QuatBookLM, save_safetensors_bundle, stitch_grow_width
from quatbook.data import QuatBookTokenizer, create_dataloader
from scripts.train_instruct_scaled import SFT_EXAMPLES, encode_sft_batch


def sft_step(model, x_sft, y_sft, is_ref_mask, opt, dev, amp_dtype, use_amp, sft_bs: int):
    opt.zero_grad(set_to_none=True)
    n_ex = x_sft.shape[0]
    n_mb = (n_ex + sft_bs - 1) // sft_bs
    ce_acc, cal_acc = 0.0, 0.0

    for mb in range(n_mb):
        xs = x_sft[mb * sft_bs : (mb + 1) * sft_bs]
        ys = y_sft[mb * sft_bs : (mb + 1) * sft_bs]
        ms = is_ref_mask[mb * sft_bs : (mb + 1) * sft_bs]
        if sft_bs == 1:
            # Trim trailing pad tokens on single-example micro-batch (cuts 388M VRAM & time!)
            valid_pos = (ys[0] != -100).nonzero(as_tuple=False)
            if valid_pos.numel() == 0:
                continue
            last_t = int(valid_pos[-1].item()) + 1
            xs, ys, ms = xs[:, :last_t], ys[:, :last_t], ms[:, :last_t]
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out = model(xs)
            valid = ys != -100
            v_logits = out["logits"][valid]
            v_targets = ys[valid]
            v_conf = out["confidence"][valid]
            v_is_ref = ms[valid]

            ce_loss = F.cross_entropy(v_logits, v_targets)
            with torch.no_grad():
                correct = (v_logits.argmax(dim=-1) == v_targets).float()
                epistemic_target = torch.where(v_is_ref, torch.zeros_like(correct), correct)
            with torch.autocast(device_type=dev.type, enabled=False):
                cal_loss = F.binary_cross_entropy(
                    v_conf.float().clamp(1e-5, 1.0 - 1e-5), epistemic_target
                )
            loss = (ce_loss + 1.0 * cal_loss) / n_mb
        loss.backward()
        ce_acc += ce_loss.item() / n_mb
        cal_acc += cal_loss.item() / n_mb

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return ce_acc, cal_acc


def main() -> None:
    shard_dir = Path("/mnt/storage/Projects/Transformer/data/shards_wt2_bpe8k")
    tok = QuatBookTokenizer.load(shard_dir / "tokenizer.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    x_sft, y_sft, is_ref_mask = encode_sft_batch(SFT_EXAMPLES, tok, max_len=192, device=dev)

    # (label, d_quat, n_heads, n_kv_heads, pre_steps, pre_bs, sft_steps, sft_bs, lr)
    stages = [
        ("S1 d=32  (1.5M)",   32,  2,  1, 80, 8, 60, 14, 2.5e-3),
        ("S2 d=128 (11.9M)", 128,  8,  4, 40, 8, 60,  8, 1.0e-3),
        ("S3 d=512 (134M)",  512, 32,  8,  6, 2, 16,  1, 2.5e-4),
        ("S4 d=896 (388M)",  896, 56, 14,  2, 1,  4,  1, 1.0e-4),
    ]

    torch.manual_seed(42)
    model = QuatBookLM(
        QuatBookConfig(
            vocab_size=tok.vocab_size,
            d_quat=32,
            n_layers=11,
            n_heads=2,
            n_kv_heads=1,
            window_size=32,
            chunk_size=32,
            tie_embeddings=True,
            alpha_ce=0.75,
            risk_odds=2.5,
            lambda_cal=0.5,
        )
    ).to(dev)

    print(f"=== QUATBOOK 388.2M STITCHED LAPTOP TRAINING (L=11, dh=16, {dev}) ===", flush=True)
    t_all = time.perf_counter()

    for idx, (label, dq, h, hkv, pre_steps, pre_bs, sft_steps, sft_bs, lr) in enumerate(stages):
        if idx > 0:
            p_old = sum(p.numel() for p in model.parameters())
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            model = stitch_grow_width(model, new_d_quat=dq, new_n_heads=h, new_n_kv_heads=hkv)
            p_new = sum(p.numel() for p in model.parameters())
            print(f"\n>>> STITCHED {p_old:,} -> {p_new:,} params", flush=True)

        n_params = sum(p.numel() for p in model.parameters())
        train_dl = create_dataloader(shard_dir, "train", seq_len=128, batch_size=pre_bs, shuffle=True, num_workers=0)
        train_iter = iter(train_dl)
        if dq >= 896:
            # Cast master weights to bf16 at 388.2M (~2.34 GB total for weights+grads+momentum
            # vs ~6.2 GB fp32 AdamW) — cuts VRAM by >3.5 GB so S4 fits comfortably in 8 GB!
            model = model.to(dtype=torch.bfloat16)
            opt = torch.optim.SGD(model.parameters(), lr=lr * 5.0, momentum=0.9, weight_decay=0.01)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, foreach=False)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        model.train()
        model.set_beta(2.0 + 2.0 * idx)

        # Short WikiText-2 pretrain/heal
        pre_ce = 0.0
        for _ in range(pre_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_dl)
                x, y = next(train_iter)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model(x)
                losses = model.compute_loss(out["logits"], y, out["confidence"])
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            pre_ce = losses["ce_loss"].item()
            del x, y, out, losses
        opt.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Refusal + Tool + Multi-domain Chat SFT
        sft_ce, sft_cal = 0.0, 0.0
        for _ in range(sft_steps):
            sft_ce, sft_cal = sft_step(model, x_sft, y_sft, is_ref_mask, opt, dev, amp_dtype, use_amp, sft_bs)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev.type == "cuda" else 0.0
        print(
            f"[{label}] params={n_params:,} | {time.perf_counter()-t0:.1f}s | "
            f"peak={peak_gb:.2f} GB | pre_CE={pre_ce:.3f} | SFT_CE={sft_ce:.3f} | EpCal={sft_cal:.3f}",
            flush=True,
        )

        # Free AdamW states before next stitch (or before saving)
        del opt
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Save bf16 .safetensors bundle (~776 MB instead of 1.55 GB fp32)
    bundle_dir = Path("/mnt/storage/Projects/Transformer/checkpoints/quatbook_388m_instruct")
    model_bf16 = model.to(dtype=torch.bfloat16) if dev.type == "cuda" else model
    w_path = save_safetensors_bundle(
        model_bf16,
        out_dir=bundle_dir,
        tokenizer_path=shard_dir / "tokenizer.json",
        metadata={
            "stage": "stitched_pretrain+sft+refusal+tools",
            "params": sum(p.numel() for p in model.parameters()),
            "dtype": "bfloat16",
        },
    )
    print(
        f"\nDONE in {time.perf_counter()-t_all:.1f}s | Saved 388.2M bf16 bundle -> "
        f"{w_path} ({w_path.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
