"""Benchmark 1: Sequence Scaling (O(N) vs O(N^2)) & Constant-Memory Decode State."""

import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import BaselineConfig, QuatBookConfig, QuatBookLM, StandardTransformerLM


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def quatbook_state_bytes(states) -> int:
    total = 0
    for st in states:
        for t in (st.S_state, st.Z_state, st.local_a_rot, st.local_a, st.local_v, st.prev_xbar):
            total += t.numel() * t.element_size()
    return total


def std_kv_cache_bytes(n_layers: int, bsz: int, seq_len: int, d_model: int, elem_bytes: int = 4) -> int:
    # 2 tensors (K, V) per layer of shape (B, N, d_model)
    return n_layers * 2 * bsz * seq_len * d_model * elem_bytes


def bench_forward(fn, warmup: int = 3, iters: int = 8) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}")

    q_cfg = QuatBookConfig(
        vocab_size=1024, d_quat=32, n_layers=4, n_heads=4, n_slots=16, window_size=32
    )
    b_cfg = BaselineConfig(
        vocab_size=1024, d_model=128, n_layers=4, n_heads=4
    )

    q_model = QuatBookLM(q_cfg).to(dev).eval()
    b_model = StandardTransformerLM(b_cfg).to(dev).eval()

    q_emb = q_model.embed.weight.numel() + (0 if q_cfg.tie_embeddings else q_model.lm_head.weight.numel())
    q_non_emb = count_params(q_model) - q_emb
    b_non_emb = count_params(b_model) - b_model.embed.weight.numel() - b_model.lm_head.weight.numel()
    print(f"QuatBook params: total={count_params(q_model):,} | backbone={q_non_emb:,}")
    print(f"Baseline params: total={count_params(b_model):,} | backbone={b_non_emb:,} "
          f"(backbone ratio: {b_non_emb / q_non_emb:.2f}x smaller in QuatBook)")
    print()

    print(f"{'Seq N':>7} | {'QuatBook ms':>11} | {'Std ms':>8} | {'QB State KB':>11} | {'Std KV KB':>10}")
    print("-" * 62)

    q_times = {}
    with torch.no_grad():
        for n in [128, 256, 512, 1024, 2048]:
            tokens = torch.randint(0, 1024, (1, n), device=dev)
            q_ms = bench_forward(lambda: q_model(tokens))
            b_ms = bench_forward(lambda: b_model(tokens))
            q_times[n] = q_ms

            st = q_model(tokens, return_state=True)["states"]
            qb_kb = quatbook_state_bytes(st) / 1024.0
            std_kb = std_kv_cache_bytes(b_cfg.n_layers, 1, n, b_cfg.d_model) / 1024.0
            print(f"{n:>7} | {q_ms:>11.2f} | {b_ms:>8.2f} | {qb_kb:>11.1f} | {std_kb:>10.1f}")

    # Scaling factor check (N=2048 vs N=512 is 4x length -> ~4x for O(N), ~16x for O(N^2))
    print(f"\nQuatBook 4x length scaling (512 -> 2048): {q_times[2048] / q_times[512]:.2f}x (ideal O(N) = ~4.0x)")
    print("Note: QuatBook scan is currently pure eager PyTorch (not yet a fused Triton kernel).")


if __name__ == "__main__":
    main()
