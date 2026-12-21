"""Head-to-Head Local Systems Benchmark: QuatBook-388M vs SmolLM2-360M-Instruct.

Both models run locally in bf16 on the same GPU (no quantization, offline cache):
  - HuggingFaceTB/SmolLM2-360M-Instruct (~362M params, Llama-style GQA + SDPA)
  - checkpoints/quatbook_388m_instruct  (~388M params, Q-DeltaLOB + QLinear)

Measures across N = 256, 512, 1024, 2048, 4096:
  1. Prefill latency (ms) & throughput (tok/s)
  2. Peak VRAM during prefill (MB)
  3. Decode KV-cache / recurrent state footprint (MB) at N and projected to N=32,768
  4. Streaming decode speed (tok/s) for 64 tokens after N=1024 prompt
  5. Direct speedup of QuatBook QLinear modes: naive16 vs auto vs fused triton_hl8
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import QuatBookCUDAGraphDecoder
from quatbook.algebra import QLinear
from quatbook.checkpoint import load_safetensors_bundle


def set_qlinear_mode(model: torch.nn.Module, mode: str) -> None:
    for m in model.modules():
        if isinstance(m, QLinear):
            m.mode = mode


def qb_state_mb(states) -> float:
    total = 0
    for s in states:
        for t in (s.S_state, s.Z_state, s.local_a_rot, s.local_a, s.local_v, s.prev_xbar):
            total += t.numel() * t.element_size()
    return total / (1024.0 ** 2)


def hf_kv_mb(past_kv) -> float:
    total = 0
    if hasattr(past_kv, "key_cache"):
        for k, v in zip(past_kv.key_cache, past_kv.value_cache):
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
    elif hasattr(past_kv, "layers"):
        for layer in past_kv.layers:
            if layer.keys is not None:
                total += layer.keys.numel() * layer.keys.element_size()
            if layer.values is not None:
                total += layer.values.numel() * layer.values.element_size()
    else:
        for k, v in past_kv:
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total / (1024.0 ** 2)


def bench_smollm2(dev: torch.device, seq_lens: List[int]) -> Dict[str, object]:
    print("\n=== Loading local HuggingFaceTB/SmolLM2-360M-Instruct (bf16, SDPA) ===")
    model = AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(dev).eval()
    n_params = sum(p.numel() for p in model.parameters())
    weight_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
    print(f"Params: {n_params/1e6:.2f}M | Weight VRAM: {weight_mb:.1f} MB")

    prefill = {}
    with torch.no_grad():
        for n in seq_lens:
            x = torch.randint(10, 4000, (1, n), device=dev)
            # Warmup
            _ = model(x, use_cache=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            iters = 5 if n <= 1024 else 3
            t0 = time.perf_counter()
            out = None
            for _ in range(iters):
                out = model(x, use_cache=True)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            kv_mb = hf_kv_mb(out.past_key_values)
            prefill[n] = {
                "ms": round(ms, 2),
                "tok_s": round(n / (ms / 1000.0), 1),
                "peak_vram_mb": round(peak_mb, 1),
                "kv_mb": round(kv_mb, 3),
            }
            print(
                f"  SmolLM2 N={n:4d} | prefill={ms:7.2f}ms ({n/(ms/1000):8.0f} tok/s) | "
                f"peak={peak_mb:6.1f} MB | KV={kv_mb:6.3f} MB"
            )
            del out, x
            torch.cuda.empty_cache()

        # Streaming decode: 64 tokens after N=1024 prompt
        prompt = torch.randint(10, 4000, (1, 1024), device=dev)
        out = model(prompt, use_cache=True)
        past = out.past_key_values
        tok = out.logits[:, -1:].argmax(dim=-1)
        # 4 warmup decode steps
        for _ in range(4):
            out = model(tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            tok = out.logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_gen = 64
        for _ in range(n_gen):
            out = model(tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            tok = out.logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        dec_sec = time.perf_counter() - t0
        dec_tok_s = n_gen / dec_sec
        print(f"  SmolLM2 Decode (64 tok @ N=1024): {dec_tok_s:.1f} tok/s ({dec_sec*1000/n_gen:.2f} ms/tok)")

    del model, past, out
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": "SmolLM2-360M-Instruct",
        "params": n_params,
        "weight_mb": round(weight_mb, 1),
        "prefill": prefill,
        "decode_tok_s": round(dec_tok_s, 1),
        "decode_ms_per_tok": round(dec_sec * 1000.0 / n_gen, 2),
    }


def bench_quatbook(dev: torch.device, seq_lens: List[int]) -> Dict[str, object]:
    print("\n=== Loading local QuatBook-388M (checkpoints/quatbook_388m_instruct, bf16) ===")
    model, _ = load_safetensors_bundle("checkpoints/quatbook_388m_instruct", device=str(dev))
    model = model.to(device=dev, dtype=torch.bfloat16).eval()
    n_params = sum(p.numel() for p in model.parameters())
    weight_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
    print(f"Params: {n_params/1e6:.2f}M | Weight VRAM: {weight_mb:.1f} MB")

    modes_out = {}
    with torch.no_grad():
        for tag, mode, use_rot in (
            ("auto (exact)", "auto", True),
            ("auto + fast-T2", "auto", False),
        ):
            set_qlinear_mode(model, mode)
            for blk in model.blocks:
                blk.attn.use_local_rotation = use_rot
            print(f"\n  -- QuatBook-388M [{tag}] --")
            prefill = {}
            for n in seq_lens:
                x = torch.randint(10, 4000, (1, n), device=dev)
                _ = model(x, return_state=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                iters = 5 if n <= 1024 else 3
                t0 = time.perf_counter()
                out = None
                for _ in range(iters):
                    out = model(x, return_state=True)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                st_mb = qb_state_mb(out["states"])
                prefill[n] = {
                    "ms": round(ms, 2),
                    "tok_s": round(n / (ms / 1000.0), 1),
                    "peak_vram_mb": round(peak_mb, 1),
                    "state_mb": round(st_mb, 3),
                }
                print(
                    f"  QB-388M ({tag:<14}) N={n:4d} | prefill={ms:7.2f}ms ({n/(ms/1000):8.0f} tok/s) | "
                    f"peak={peak_mb:6.1f} MB | State={st_mb:6.3f} MB"
                )
                del out, x
                torch.cuda.empty_cache()

            # Streaming decode: Eager vs CUDA Graph!
            prompt = torch.randint(10, 4000, (1, 1024), device=dev)
            out = model(prompt, return_state=True)
            states = out["states"]
            tok0 = out["logits"][:, -1].argmax(dim=-1)

            # Eager decode
            st_e = model.clone_states(states)
            tok = tok0.clone()
            for _ in range(4):
                so = model.decode_step(tok, st_e)
                st_e = so["states"]
                tok = so["logits"].argmax(dim=-1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_gen = 64
            for _ in range(n_gen):
                so = model.decode_step(tok, st_e)
                st_e = so["states"]
                tok = so["logits"].argmax(dim=-1)
            torch.cuda.synchronize()
            eager_sec = time.perf_counter() - t0
            eager_tok_s = round(n_gen / eager_sec, 1)
            eager_ms = round(eager_sec * 1000.0 / n_gen, 2)

            # CUDA Graph decode (1 GPU launch for all 11 layers!)
            cg = QuatBookCUDAGraphDecoder(model, batch_size=1)
            cg.load_states(states)
            tok = tok0.clone()
            for _ in range(4):
                logits_cg, _ = cg.step(tok)
                tok = logits_cg.argmax(dim=-1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_gen):
                logits_cg, _ = cg.step(tok)
                tok = logits_cg.argmax(dim=-1)
            torch.cuda.synchronize()
            cg_sec = time.perf_counter() - t0
            cg_tok_s = round(n_gen / cg_sec, 1)
            cg_ms = round(cg_sec * 1000.0 / n_gen, 2)
            print(
                f"  QB-388M ({tag:<14}) Decode @ N=1024 | Eager: {eager_tok_s:5.1f} tok/s ({eager_ms:5.2f} ms) | "
                f"CUDA-Graph: {cg_tok_s:5.1f} tok/s ({cg_ms:5.2f} ms)"
            )
            del cg, st_e, states, out
            torch.cuda.empty_cache()

            modes_out[tag] = {
                "prefill": prefill,
                "decode_eager_tok_s": eager_tok_s,
                "decode_eager_ms": eager_ms,
                "decode_cudagraph_tok_s": cg_tok_s,
                "decode_cudagraph_ms": cg_ms,
            }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": "QuatBook-388M",
        "params": n_params,
        "weight_mb": round(weight_mb, 1),
        "modes": modes_out,
    }


def main() -> None:
    dev = torch.device("cuda")
    seq_lens = [256, 512, 1024, 2048, 4096]
    smol = bench_smollm2(dev, seq_lens)
    qb = bench_quatbook(dev, seq_lens)

    out_path = Path("benchmarks/results_vs_smollm2.json")
    out_path.write_text(json.dumps({"smollm2_360m": smol, "quatbook_388m": qb}, indent=2), encoding="utf-8")
    print(f"\nSaved head-to-head results to {out_path}")


if __name__ == "__main__":
    main()
