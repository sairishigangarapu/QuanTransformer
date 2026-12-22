"""Benchmark: Quaternion-Group W8A16 & Packed W4A16 Quantization on QuatBook-388M.

Compares QuatBook-388M (bf16) vs W8A16 (INT8) vs W4A16 (Packed INT4, group_size=32 quats)
on the RTX 4060:
  1. Weight VRAM footprint (MB) & compression ratio
  2. Logit cosine similarity & held-out WikiText-2 Val PPL drift (zero retrain)
  3. Peak Prefill VRAM (MB) at N = 1024 and N = 4096
  4. CUDA-Graph streaming decode throughput (tok/s & ms/tok) @ N = 1024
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

from quatbook import QuatBookCUDAGraphDecoder, quantize_quatbook_model
from quatbook.checkpoint import load_safetensors_bundle
from quatbook.data import create_dataloader


def eval_wt2_ppl(model, val_dl, dev, n_batches=16) -> Tuple[float, torch.Tensor]:
    ce_sum = 0.0
    toks = 0
    sample_logits = None
    with torch.no_grad():
        for i, (vx, vy) in enumerate(val_dl):
            if i >= n_batches:
                break
            vx = vx.to(dev)
            vy = vy.to(dev)
            out = model(vx)
            logits = out["logits"].float()
            if sample_logits is None:
                sample_logits = logits[:1, :64].cpu()
            ce_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), vy.reshape(-1), reduction="sum").item()
            toks += vy.numel()
    return math.exp(min(20.0, ce_sum / max(1, toks))), sample_logits


def main() -> None:
    dev = torch.device("cuda")
    val_dl = create_dataloader(Path("data/shards_wt2_bpe8k"), "val", seq_len=256, batch_size=4, shuffle=False)

    results = []
    ref_logits = None

    for label, bits, use_rot in (
        ("QuatBook-388M (bf16 exact)", None, True),
        ("QuatBook-388M (W8A16 INT8)", 8, True),
        ("QuatBook-388M (W4A16 INT4)", 4, True),
        ("QuatBook-388M (W4A16 + fast-T2)", 4, False),
    ):
        gc.collect()
        torch.cuda.empty_cache()
        model, _ = load_safetensors_bundle("checkpoints/quatbook_388m_instruct", device=str(dev))
        model = model.to(device=dev, dtype=torch.bfloat16).eval()
        for blk in model.blocks:
            blk.attn.use_local_rotation = use_rot

        qstats = None
        if bits is not None:
            model, qstats = quantize_quatbook_model(model, bits=bits, group_size=32)
            gc.collect()
            torch.cuda.empty_cache()

        weight_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)

        # Val PPL & logit cosine similarity vs bf16 reference
        ppl, samp = eval_wt2_ppl(model, val_dl, dev, n_batches=12)
        if ref_logits is None:
            ref_logits = samp
            cos_sim = 1.0
        else:
            cos_sim = F.cosine_similarity(ref_logits.reshape(-1), samp.reshape(-1), dim=0).item()

        # Prefill N=1024 & N=4096
        prefill = {}
        with torch.no_grad():
            for n in (1024, 4096):
                x = torch.randint(10, 4000, (1, n), device=dev)
                _ = model(x, return_state=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                iters = 3
                t0 = time.perf_counter()
                out = None
                for _ in range(iters):
                    out = model(x, return_state=True)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                prefill[n] = {"ms": round(ms, 2), "tok_s": round(n / (ms / 1000.0), 1), "peak_mb": round(peak_mb, 1)}
                del out, x
                torch.cuda.empty_cache()

            # CUDA-Graph streaming decode (64 tok @ N=1024)
            prompt = torch.randint(10, 4000, (1, 1024), device=dev)
            pre = model(prompt, return_state=True)
            cg = QuatBookCUDAGraphDecoder(model, batch_size=1)
            cg.load_states(pre["states"])
            tok = pre["logits"][:, -1].argmax(dim=-1)
            for _ in range(4):
                lg, _ = cg.step(tok)
                tok = lg.argmax(dim=-1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_gen = 64
            for _ in range(n_gen):
                lg, _ = cg.step(tok)
                tok = lg.argmax(dim=-1)
            torch.cuda.synchronize()
            dec_sec = time.perf_counter() - t0
            dec_tok_s = round(n_gen / dec_sec, 1)
            dec_ms = round(dec_sec * 1000.0 / n_gen, 2)

        row = {
            "label": label,
            "bits": bits if bits is not None else 16,
            "weight_vram_mb": round(weight_mb, 1),
            "compression": qstats["compression_ratio"] if qstats else 1.0,
            "wt2_ppl": round(ppl, 2),
            "logit_cos_sim": round(cos_sim, 5),
            "prefill_1024": prefill[1024],
            "prefill_4096": prefill[4096],
            "decode_cg_tok_s": dec_tok_s,
            "decode_cg_ms": dec_ms,
        }
        results.append(row)
        print(
            f"{label:<33} | Wt={weight_mb:5.1f}MB ({row['compression']:4.2f}x) | "
            f"PPL={ppl:6.2f} (cos={cos_sim:.4f}) | "
            f"P4096={prefill[4096]['ms']:6.1f}ms/{prefill[4096]['peak_mb']:6.1f}MB | "
            f"Dec(CG)={dec_tok_s:5.1f} tok/s ({dec_ms:4.2f}ms)"
        )
        del cg, pre, model
        gc.collect()
        torch.cuda.empty_cache()

    out_path = Path("benchmarks/results_quant_388m.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved quantization results to {out_path}")


if __name__ == "__main__":
    main()
