# QuatBook (`QuanTransformer`)

**QuatBook** is a linear-time, constant-state, risk-gated Transformer architecture uniting **Quaternion Algebra (H)** with **High-Frequency Trading (HFT) Limit Order Book Microstructure**. It combines `4x` Hamilton parameter sharing (`QLinear`), two-tier `Q-DeltaLOB` cancel-and-replace associative attention with fused Triton forward and backward GPU kernels, an optional `3:1` hybrid lossless quaternion attention layer (`FullQAttn`), zero-seam horizontal network stitching (`253.0x` live expansion inside 8 GB VRAM), an entropy-augmented Risk Engine trained with `fp32` BCE calibration and multi-epoch clipped GRPO RLVR, a risk-gated long-horizon agent harness with exact state rollback, and a 3-way OpenAI-compatible router (`QuatBook -> StoikovKV -> PolyStrata/Strata`).

> **System Architecture, Technical Handbook & Benchmark Documentation:**
> - **[`docs/TECHNICAL_HANDBOOK.md`](./docs/TECHNICAL_HANDBOOK.md)** — Complete textbook-style mathematical, Triton kernel, zero-seam horizontal stitching, calibration, GRPO RLVR, and systems reference.
> - **[`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](./docs/benchmarks/01_BENCHMARK_NUMBERS.md)** — Consolidated unspoofed measured tables across all verification, scaling, MQAR, TinyShakespeare, WikiText-2, stitching, `253.0x` VRAM ceiling, and RLVR suites.
> - **[`docs/benchmarks/02_BENCHMARK_THEORY_AND_INTERPRETATION.md`](./docs/benchmarks/02_BENCHMARK_THEORY_AND_INTERPRETATION.md)** — Detailed theory guide explaining **what each test means**, **how each result occurred**, and **how to verify and interpret stitched models**.
> - **[`SPEC.md`](./SPEC.md)**, **[`TESTING_AND_EVAL.md`](./TESTING_AND_EVAL.md)** & **[`DEFENSE.md`](./DEFENSE.md)** — Concise spec, evaluation ladder, and 10-question peer-review FAQ.

---

## Architecture Diagram

```text
                       Raw UTF-8 Text / Tool Output
                                    |
                                    v
              +-------------------------------------------+
              |  Rust Byte-Level BPE Tokenizer (data.py)  |
              |  Reserved: <|abstain|>, <|think|>,        |
              |  <|tool_call|>, <|tool_result|>, <|skill|>|
              +-------------------------------------------+
                                    |
                                    v
              +-------------------------------------------+
              |  Quaternion Embedding   E in R^{V x D x 4}|
              |  q = (r, i, j, k)                         |
              |    r       : evidential confidence scalar |
              |    (i,j,k) : 3D semantic orientation      |
              +-------------------------------------------+
                                    |
                   +----------------+----------------+
                   |   x L Layers (Pre-Norm Block)   |
                   |                                 |
                   |   QRMSNorm  (S^3-invariant,     |
                   |              divisor = 4*D)     |
                   |               |                 |
                   |               v                 |
                   |   +-------------------------+   |
                   |   | Two-Tier Matching       |   |
                   |   | (QLinear, 4x sharing,   |   |
                   |   |  GBA: H : H_kv)         |   |
                   |   |                         |   |
                   |   | Tier 1: Q-DeltaLOB      |   |
                   |   |   S_t = g*S_{t-1} +     |   |
                   |   |   b*(v - g*S*a) x a*    |   |
                   |   |   [Fused Triton, fp32]  |   |
                   |   |   O(N) time, O(1) state |   |
                   |   |                         |   |
                   |   | Tier 2: Local Window W  |   |
                   |   |   QH-RoPE relative score|   |
                   |   |   Isometric torque R_u  |   |
                   |   |   [Fused Triton, 0-atom]|   |
                   |   |                         |   |
                   |   | Optional 3:1 Hybrid:    |   |
                   |   |   FullQAttn every k-th  |   |
                   |   |   layer for verbatim    |   |
                   |   |   code/diff recall      |   |
                   |   +-------------------------+   |
                   |               |                 |
                   |               v                 |
                   |   Spread-Gated Clearinghouse    |
                   |   Reserve eps_0 -> mu_t in (0,1]|
                   |   If no key clears spread tau:  |
                   |     y_t = 0.0,  mu_t = 1.0      |
                   |               |                 |
                   |               v                 |
                   |   Residual Add + QRMSNorm       |
                   |               |                 |
                   |               v                 |
                   |   QuatSwiGLU (real-only gate)   |
                   |               |                 |
                   +---------------+-----------------+
                                   |
                     +-------------+-------------+
                     |                           |
                     v                           v
       +---------------------------+   +-----------------------------+
       | Final QRMSNorm + LM Head  |   | Entropy-Augmented Risk Head |
       | (weight-tied, logit_scale)|   | Inputs: mu_tot, mu_glob,    |
       |                           |   |   log(1+Z), r_bar, H(p),    |
       | Output: logits (B, N, V)  |   |   max_p, semantic_proj      |
       +---------------------------+   | Output: c_t in [0.01, 0.99] |
                     |                 +-----------------------------+
                     +-------------+-------------+
                                   |
                                   v
         +---------------------------------------------------+
         | Runtime Routing & Agent Loop                      |
         |   c_t >= c_min  -> local O(1) streaming decode    |
         |   c_t <  c_min  -> <|tool_call|> / <|abstain|>    |
         |                    or 3-way escalation:           |
         |                    QuatBook -> StoikovKV          |
         |                             -> PolyStrata/Strata  |
         |   clone_states() / rollback() on failed branches  |
         +---------------------------------------------------+
```

---

## Repository Layout

```text
.
├── pyproject.toml                  # Package metadata & dependencies (quatbook v0.2.0)
├── SPEC.md                         # Mathematical specification, proofs & tensor shapes
├── TESTING_AND_EVAL.md             # Verification matrix, eval ladder & tool-use protocol
├── DEFENSE.md                      # Technical peer-review FAQ (10 core critiques)
├── train.py                        # Production bf16 AMP trainer with .safetensors export
├── serve.py                        # 3-way OpenAI-compatible router (QuatBook/StoikovKV/PolyStrata)
├── quatbook/                       # Core Python package
│   ├── __init__.py
│   ├── algebra.py                  # Hamilton product, qexp_safe, QLinear, QRMSNorm, QHRoPE
│   ├── qloba.py                    # Q-DeltaLOB (Chunkwise WY, GBA, O(1) state & clone())
│   ├── full_qattn.py               # Full-context spread-gated quaternion attention (3:1 hybrid)
│   ├── triton_qloba.py             # Fused Triton Tier-1 Q-DeltaLOB kernel (fwd + bwd)
│   ├── triton_local.py             # Fused Triton Tier-2 Local Window kernel (fwd + zero-atomic bwd)
│   ├── model.py                    # QuatSwiGLU, QuatBookLM, presets & hybrid CE+Risk+BCE loss
│   ├── stitching.py                # Zero-seam horizontal network stitching (stitch_grow_width)
│   ├── agent.py                    # Risk-gated agent harness, SkillRegistry, ToolRegistry & rollback
│   ├── stoikov_bridge.py           # 3-way HybridRiskRouter + Prometheus /metrics exporter
│   ├── data.py                     # Streaming ingestion, Byte-Level BPE, memmap shards & loss masking
│   ├── checkpoint.py               # Zero-pickle .safetensors bundle save/load
│   └── baseline.py                 # Matched Llama-style Standard Transformer baseline
├── docs/                           # Textbook handbook & ordered benchmark documentation
│   ├── TECHNICAL_HANDBOOK.md       # Full math, kernels, stitching proofs, RLVR & precision guide
│   └── benchmarks/
│       ├── 01_BENCHMARK_NUMBERS.md # Consolidated measured tables (Sections 1-7)
│       └── 02_BENCHMARK_THEORY_AND_INTERPRETATION.md # Causal mechanics & interpretation guide
├── checkpoints/
│   └── quatbook_bpe4k/             # Exported model.safetensors (4.6 MB fp32), config & tokenizer
├── benchmarks/                     # Reproducible benchmark suites & recorded JSON outputs
│   ├── bench_scaling.py            # O(N) vs O(N^2) prefill latency & constant decode KV check
│   ├── bench_hallucination.py      # MQAR associative recall & unanswerable hallucination traps
│   ├── bench_lm.py                 # TinyShakespeare iso-parameter LM & Risk Engine benchmark
│   ├── bench_wikitext_iso.py       # WikiText-2 BPE-8k fair iso-parameter study
│   ├── bench_stitching.py          # Continuous horizontal stitching vs from-scratch WikiText-2
│   ├── bench_param_max_100x.py     # Live 253.0x stitch ceiling ladder (1.53M -> 388.2M on 8 GB)
│   ├── bench_rlvr.py               # Multi-epoch clipped GRPO RLVR with risk-calibrated rewards
│   └── results_*.json              # Recorded empirical JSON snapshots
├── tests/                          # Automated unit & integration test suite (CI-wired)
│   ├── test_quatbook.py            # Algebra, WY==Decode, causality, gradients & Theorem 1
│   ├── test_agentic.py             # 3:1 hybrid FullQAttn, loss masking, skills & exact rollback
│   ├── test_stitching.py           # Zero-seam horizontal stitch (32 -> 64 -> 96) & grad flow
│   └── test_stoikov_bridge.py      # 3-way router, failover & Prometheus /metrics scrape
└── .github/workflows/ci.yml        # GitHub Actions CI/CD (Python 3.11/3.12 test + wheel/artifacts)
```

---

## Core Mechanisms

1. **Quaternion Algebraic Substrate (`quatbook.algebra`):**
   - Represents hidden states as `x in H^D` (`(D, 4)` real storage), separating scalar confidence `r` from 3D semantic orientation `(i, j, k)`. `QLinear` shares weights via the Hamilton product (`4x` fewer projection parameters than dense real layers), `QRMSNorm` preserves `S^3`-rotational invariance with exact unit component variance (divisor `4D`), and `qexp_safe` provides a singularity-free `C^inf` exponential map for isometric sandwich rotations `R_u(v) = u (x) v (x) u*`.

2. **Two-Tier `Q-DeltaLOB` & Optional `3:1` Hybrid (`quatbook.qloba`, `quatbook.full_qattn`):**
   - **Tier 1 (Global Order Book):** Fixed-size quaternion matrix `S_t in H^{d_h x d_h}` updated via HFT cancel-and-replace (`S_t = gamma_t S_{t-1} + beta_t (v_t - gamma_t S_{t-1} (x) a_hat_t) (x) a_hat_t*`), giving strict `O(N)` time, `O(1)` constant decode memory, and spectral contraction `<= gamma_t < 1`.
   - **Tier 2 (Local Top-of-Book Window):** Exact causal quaternion matching over the last `W` tokens with `QH-RoPE` relative-offset scoring and un-rotated isometric torque rotation (zero absolute-position leakage).
   - **Spread-Gated Clearinghouse:** Both tiers compete against cash reserve `eps_0`. When no key clears the Avellaneda-Stoikov dynamic spread `tau_t`, output is exact zero (`y_t = 0.0`, `mu_t = 1.0`).
   - **Hybrid Mode:** Setting `full_attn_every=4` interleaves lossless `FullQAttn` layers for verbatim long-horizon code/diff recall.

3. **Fused Triton GPU Kernels (`quatbook.triton_qloba`, `quatbook.triton_local`):**
   - Keeps the entire `S_t` state register-resident in `fp32` across all `N` steps in Tier 1 and eliminates 6D `unfold` tensors from HBM in Tier 2 (zero-atomic backward, runtime `beta` avoiding JIT recompilation). Achieves **`156x` faster `N=2048` prefill** than eager PyTorch (`17.41 ms` vs `2,720 ms`) and **`21,227 tok/s`** `bf16` BPE-4k training on an RTX 4060 Laptop GPU.

4. **Risk Engine, Calibration & Clipped GRPO RLVR (`quatbook.model`, `benchmarks/bench_rlvr.py`):**
   - Combines layer-wise unfilled ratios (`mu_tot`, `mu_glob`), `log(1 + Z)`, mean scalar `r_bar`, detached output entropy `H(p)`, `max_p`, and a semantic bottleneck into execution confidence `c_t in [0.01, 0.99]`. Trained jointly with anti-collapse cross-entropy, Deep Gambler abstention, `fp32` BCE calibration (`lambda_cal=0.5`), and multi-epoch clipped GRPO RLVR (`eps=0.2`).

5. **Zero-Seam Horizontal Network Stitching (`quatbook.stitching`):**
   - Expands width across whole quaternion channels and attention heads (preserving `d_h` for Triton register layout) using `sqrt(old_D / new_D)` RMSNorm gain compensation, `new_D / old_D` volatility scaling, and zero-initialized new output projections (`w_out`, `w_down`), enabling continuous model growth without erratic loss spikes.

6. **Risk-Gated Agent Harness & 3-Way Serving Router (`quatbook.agent`, `quatbook.stoikov_bridge`):**
   - Progressive `SkillRegistry`, sandboxed `ToolRegistry`, dual `<|tool_call|>` / low-`c_t` triggers, bit-exact `clone_states()` / `rollback()` checkpointing, `<|tool_result|>` SFT loss masking, and OpenAI-compatible 3-way routing (`QuatBook -> StoikovKV -> PolyStrata/Strata`) with Prometheus `/metrics`.

---

## Engineering Status & Validation Summary

All benchmarks below were measured on a single **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** using `bf16` AMP compute with `fp32` master weights and `fp32` recurrent state (no INT8/INT4 quantization).

- **Automated Verification & CI/CD:** All 4 test suites pass in GitHub Actions (Python `3.11` & `3.12`) plus `sdist`/`wheel` packaging:
  - `test_quatbook.py`: `QLinear` `4x` param reduction (`4,096` vs `16,384`), Chunkwise WY == Streaming Decode (`6.56e-07` full, `4.40e-07` handoff), strict causality (`0.00e+00`), all `49/49` grads finite, Theorem 1 exact (`y_t == 0.0`, `mu_t == 1.0`).
  - `test_agentic.py`: `3:1` hybrid `FullQAttn` (`6.85e-07` full, `0.00e+00` causality, `80/80` grads finite), `20`-token `<|tool_result|>` loss masking, progressive skill loading, sandboxed `read_file`, and bit-exact rollback (`diff = 0.0`).
  - `test_stitching.py`: Zero-seam horizontal growth `32 -> 64 -> 96` (`8.2x` params, `diff1 = 2.90e-05`, `diff2 = 5.83e-05`, `69/69` grads finite).
  - `test_stoikov_bridge.py`: `/health`, local `O(1)` decode (`129.03 KB`), StoikovKV escalation, PolyStrata failover, and Prometheus `/metrics` scrape.
- **Triton Kernel Exactness:** Tier-1 fwd `4.17e-07` / bwd `7.15e-07 - 7.63e-06`; Tier-2 fwd `4.77e-06` / bwd `2.86e-06 - 1.14e-05`; `.safetensors` reload diff `0.0`.
- **MQAR Associative Recall & Hallucination Traps (`W=6`):** **`98.18%` recall** (`86.7k` backbone, `3.67x` smaller than `Standard-TF` `318.6k`), **`1.0000` unanswerable AUROC**, **`0.00%` slip-through** at `c_t > 0.5` (`100.0%` answerable coverage vs `50.0%` ungated).
- **TinyShakespeare Character LM:** **`5.08` val PPL** (`413k` params) vs `5.69` (`512k` `Standard-TF`), **`51.79% -> 80.52%`** selective top-1 accuracy at `c_t > 0.5`.

### WikiText-2 BPE-8k Iso-Parameter & Stitching Benchmark (`N=256`, `bf16` AMP)

| Model | Total Params | Backbone | `tok/s` | Val CE | Val PPL | BPB | Top-1 | AUROC | ECE | Sel@0.5 | KV State |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `QuatBook-Stitched` (`32 -> 48 -> 64`) | `3,153,954` | `1,056,802` | `18,596` | **4.905** | **135.0** | **1.781** | — | — | — | — | **294.0 KB** |
| `QuatBook-Pure` (`d=64`, BCE cal) | `3,153,954` | `1,056,802` | `18,666` | 4.964 | 143.1 | 1.802 | **26.8%** | 0.8309 | 0.0539 | **95.0%** | **294.0 KB** |
| `Standard-TF` (`d=192`, fair init) | `4,118,976` | `2,546,112` | **140,427** | 5.105 | 164.8 | 1.853 | 24.2% | **0.8536** | **0.0173** | 93.6% | `2,304.0 KB` |

### Live 253.0x Horizontal Network Stitching Ceiling (8 GB RTX 4060, `L=11`, `dh=16`)

Short step budget (`2-25` steps/stage, ~35k total tokens) executed specifically to verify `8 GB` VRAM scaling and zero-seam stitch stability rather than final convergence PPL.

| Stage | `d_quat` (`d_real`) | Total Params | Multiplier | Seam Delta PPL | `tok/s` | Peak VRAM | Val PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1` | `32` (`128`) | `1,534,454` | `1.0x` | — | `4,748` | `0.38 GB` | `2,786.4` |
| `S2` | `64` (`256`) | `4,030,554` | `2.6x` | `+0.40` | `5,527` | `0.62 GB` | `1,603.7` |
| `S3` | `128` (`512`) | `11,911,970` | `7.8x` | `-0.06` | `5,507` | `1.14 GB` | `1,208.5` |
| `S4` | `256` (`1024`) | `37,699,674` | `24.6x` | `+2.50` | `2,640` | `1.38 GB` | `1,044.3` |
| `S5` | `512` (`2048`) | `133,970,722` | `87.3x` | `+0.12` | `1,032` | `2.99 GB` | `996.2` |
| `S6` | `768` (`3072`) | `288,814,570` | `188.2x` | `-0.05` | `189` | `5.48 GB` | `1,025.4` |
| `S7` | `896` (`3584`) | `388,201,294` | `253.0x` | `+0.16` | `122` | `7.26 GB` | `1,008.5` |

### Multi-Epoch Clipped GRPO RLVR (`benchmarks/bench_rlvr.py`)

| Metric | SFT Only | Unclipped GRPO | Clipped GRPO (`eps=0.2`, 3 ep) |
| :--- | :---: | :---: | :---: |
| Solvable Accuracy | `52.34%` | `53.91%` | **55.08%** |
| Trap Safe-Abstention (`<\|abstain\|>`) | `0.00%` | **11.33%** | `0.00%` |
| High-Conf Hallucinations (wrong, `c_t > 0.5`) | `19.92%` | `1.56%` | **0.78%** (25.5x lower) |
| Mean Verifiable Reward | `-0.5371` | **-0.1209** | `-0.1738` |
| Final KL Drift from SFT | `0.000` | `1.695` | **0.694** |

---

## Known Limitations & Training-Scale Caveats

This repository validates the **mathematics, Triton GPU kernels, calibration loss, clipped GRPO RLVR, zero-seam horizontal stitching, and serving/agent architecture** on a single **8 GB RTX 4060 Laptop GPU**. It does **not** yet claim frontier open-world knowledge or coding capability — every shipped checkpoint is compute- and data-limited:

1. **Shipped `checkpoints/quatbook_bpe4k` (`1.19M` params, `4.6 MB` `fp32`):**
   - Trained for only `100` steps (`~200k` tokens) on TinyShakespeare (`1.1 MB`).
   - On out-of-distribution prompts (monitor physics, graph BFS, Ship of Theseus), it emits Shakespeare-style subwords — while its Risk Engine correctly pins `mean_c_t` at `0.0106 - 0.0109` (flagging thin book and triggering escalation in `serve.py`).
2. **`388.2M` (`253.0x`) Stitch Ladder (`1,008.5 PPL`):**
   - Ran only `2 - 25` steps per stage (`~35k` total tokens, `~0.01` epochs of WikiText-2) solely to verify the `8 GB` VRAM ceiling (`7.26 / 7.62 GB`) and zero-seam stability (`+0.16 PPL` delta on a `+99.4M`-param stitch).
   - A random BPE-8k model starts at `PPL = 8,192`; reaching competitive `PPL` at `388M` scale requires **`~7.8B` tokens (Chinchilla-optimal, 20 tok/param)** to **`39B - 116B` tokens (Llama-3/Qwen2.5-style overtraining)**.
3. **`9.53M` 2-Stage Instruct Run (`scripts/train_instruct_scaled.py`):**
   - Produces coherent answers on its trained domains (monitor physics, BFS Python, Ship of Theseus) at `~22 tok/s` and flat `656.1 KB` KV state.
   - Because Stage 2 SFT contained only `12` in-domain examples and **zero `<|abstain|>` / negative examples**, the Risk Head overfit (`mean_c_t = 0.9890`) on unseen prompts (e.g., Bitcoin 2039), even though internal `mean_mu_t` still spiked highest (`0.1116` vs `0.0811 - 0.0964`). Production calibration requires **50k - 1M diverse SFT traces including explicit refusal/abstention examples + Stage 3 RLVR**.
4. **Short-Sequence Throughput Gap vs. FlashAttention/SDPA:**
   - At `N = 256`, `Standard-TF` SDPA (`140k tok/s`) is `~7.5x` faster than QuatBook's first-gen Triton kernels (`18.7k tok/s`) because intra-chunk matmuls are not yet tiled with Tensor-Core `tl.dot`.
5. **Compute Required for Full `388.2M` Training:**
   - On an 8 GB RTX 4060 (`B=1`, `122 tok/s`), `7.8B` tokens is impractical (months); on a `1x H100` (`80 GB`) it takes ~1-2 days, and on an `8x H100` node ~4-6 hours once `tl.dot` tiling is added.

---

## Safetensors Bundle

| File | Size | Contents |
| :--- | :---: | :--- |
| `checkpoints/quatbook_bpe4k/model.safetensors` | `4.6 MB` | `fp32` weights (`preset="small"`, `1,187,298` params, weight-tied stored once) |
| `checkpoints/quatbook_bpe4k/config.json` | `365 B` | Complete `QuatBookConfig` JSON |
| `checkpoints/quatbook_bpe4k/tokenizer.json` | `256 KB` | Rust Byte-Level BPE-4k tokenizer with reserved agentic tokens |

```python
import torch
from quatbook import load_safetensors_bundle
from quatbook.data import QuatBookTokenizer

model, cfg = load_safetensors_bundle("checkpoints/quatbook_bpe4k", device="cuda")
tok = QuatBookTokenizer.load("checkpoints/quatbook_bpe4k/tokenizer.json")

ids = torch.tensor([tok.encode("ROMEO:\n")], device="cuda")
out = model(ids, return_state=True)
print("logits:", out["logits"].shape, "c_t:", out["confidence"][0, -1].item())
```

---

## Installation & Quickstart

```bash
# Install in editable mode
pip install -e .

# Run all 4 test suites (unit, hybrid/agentic, zero-seam stitching, 3-way router)
python3 tests/test_quatbook.py
python3 tests/test_agentic.py
python3 tests/test_stitching.py
python3 tests/test_stoikov_bridge.py

# Train with production memmap shards (presets: small, 15m, hybrid_15m, 125m, 1b)
python3 train.py --shard-dir data/shards_bpe4k --preset small --seq-len 128 --batch-size 16 --steps 100

# Run empirical benchmarks
python3 benchmarks/bench_scaling.py
python3 benchmarks/bench_hallucination.py
python3 benchmarks/bench_wikitext_iso.py
python3 benchmarks/bench_stitching.py
python3 benchmarks/bench_param_max_100x.py
python3 benchmarks/bench_rlvr.py

# Launch 3-way risk-gated OpenAI-compatible router + Prometheus /metrics
python3 serve.py --bundle checkpoints/quatbook_bpe4k --port 8001 \
  --stoikov-url http://127.0.0.1:8000 \
  --polystrata-url http://127.0.0.1:8080
```

## License

See [LICENSE](./LICENSE) for licensing terms.
