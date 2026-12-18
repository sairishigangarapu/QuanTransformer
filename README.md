# QuatBook (`QuanTransformer`)

**Quaternion Algebra (H) and High-Frequency Trading (HFT) Limit Order Book Microstructure unified into a linear-time, constant-state, risk-gated Transformer architecture.**

QuatBook replaces quadratic `O(N^2)` softmax attention and linearly growing `O(N)` KV caches with **Q-DeltaLOB** — a two-tier quaternion matching engine backed by **fused Triton forward and backward GPU kernels**, **4x Hamilton weight sharing**, **zero-seam horizontal network stitching**, an optional **3:1 hybrid lossless attention schedule**, and an end-to-end **Risk Engine** trained with cross-entropy, Deep Gambler abstention, `fp32` BCE calibration, and multi-epoch clipped GRPO RLVR.

All numbers below were measured on a single **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** using `bf16` AMP compute with `fp32` master weights and `fp32` recurrent state. No quantization (INT8/INT4) is applied.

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

## Verified Benchmark Results

### 1. WikiText-2 BPE-8k Iso-Parameter & Stitching Study (`N=256`, `bf16` AMP)

Fair baseline initialization (`std=0.02` on tied embeddings for `Standard-TF`, modern Llama-style Pre-Norm `RMSNorm` + 2D `RoPE` + `SDPA` Flash/Attention + `SwiGLU`).

| Model | Total Params | Backbone | `tok/s` | Val CE | Val PPL | BPB | Top-1 | AUROC | ECE | Sel@0.5 | KV State |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `QuatBook-Stitched` (`32 -> 48 -> 64`) | `3,153,954` | `1,056,802` | `18,596` | **4.905** | **135.0** | **1.781** | — | — | — | — | **294.0 KB** |
| `QuatBook-Pure` (`d=64`, BCE cal) | `3,153,954` | `1,056,802` | `18,666` | 4.964 | 143.1 | 1.802 | **26.8%** | 0.8309 | 0.0539 | **95.0%** | **294.0 KB** |
| `Standard-TF` (`d=192`, fair init) | `4,118,976` | `2,546,112` | **140,427** | 5.105 | 164.8 | 1.853 | 24.2% | **0.8536** | **0.0173** | 93.6% | `2,304.0 KB` |

- `QuatBook-Pure` beats `Standard-TF` by **-0.141 nats (13.2% lower PPL)** with **23.4% fewer total params**, a **2.4x smaller backbone**, and **7.8x smaller decode KV state** at `N=256`.
- `QuatBook-Stitched` beats from-scratch `QuatBook-Pure` by **-8.1 PPL** and `Standard-TF` by **-29.8 PPL** (stitch seam deltas: `+1.05 PPL` at `1.31M -> 2.15M`, `+4.29 PPL` at `2.15M -> 3.15M`).
- Adding `fp32` BCE calibration (`lambda_cal=0.5`) improved `QuatBook-Pure` AUROC from `0.6582 -> 0.8309` and lowered ECE from `0.1760 -> 0.0539`.

### 2. Live 253.0x Horizontal Network Stitching Ceiling (8 GB RTX 4060)

Single continuous model grown horizontally along whole quaternion channels and heads (`L=11`, `dh=16`, `bf16` AMP, full `fp32` AdamW, zero OOM, zero NaN). Note: this run used a short step budget (`2-25` steps/stage, ~35k total tokens) specifically to verify VRAM scaling and zero-seam stitch stability rather than convergence PPL.

| Stage | `d_quat` (`d_real`) | Total Params | Multiplier | Seam Delta PPL | `tok/s` | Peak VRAM | Val PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1` | `32` (`128`) | `1,534,454` | `1.0x` | — | `4,748` | `0.38 GB` | `2,786.4` |
| `S2` | `64` (`256`) | `4,030,554` | `2.6x` | `+0.40` | `5,527` | `0.62 GB` | `1,603.7` |
| `S3` | `128` (`512`) | `11,911,970` | `7.8x` | `-0.06` | `5,507` | `1.14 GB` | `1,208.5` |
| `S4` | `256` (`1024`) | `37,699,674` | `24.6x` | `+2.50` | `2,640` | `1.38 GB` | `1,044.3` |
| `S5` | `512` (`2048`) | `133,970,722` | `87.3x` | `+0.12` | `1,032` | `2.99 GB` | `996.2` |
| `S6` | `768` (`3072`) | `288,814,570` | `188.2x` | `-0.05` | `189` | `5.48 GB` | `1,025.4` |
| `S7` | `896` (`3584`) | `388,201,294` | `253.0x` | `+0.16` | `122` | `7.26 GB` | `1,008.5` |

### 3. Multi-Epoch Clipped GRPO RLVR (`benchmarks/bench_rlvr.py`)

In-context key-value arithmetic with 50% missing-key traps. Phase 1 SFT never sees `<|abstain|>`; Phase 2 applies verifiable outcome + risk-calibrated honesty rewards (`-2.0` max penalty for high-confidence wrong guesses).

| Metric | SFT Only | Unclipped GRPO | Clipped GRPO (`eps=0.2`, 3 ep) |
| :--- | :---: | :---: | :---: |
| Solvable Accuracy | `52.34%` | `53.91%` | **55.08%** |
| Trap Safe-Abstention (`<\|abstain\|>`) | `0.00%` | **11.33%** | `0.00%` |
| High-Conf Hallucinations (wrong, `c_t > 0.5`) | `19.92%` | `1.56%` | **0.78%** (25.5x lower) |
| Mean Verifiable Reward | `-0.5371` | **-0.1209** | `-0.1738` |
| Final KL Drift from SFT | `0.000` | `1.695` | **0.694** |

### 4. Additional Verified Benchmarks

| Benchmark | QuatBook (`Q-DeltaLOB`) | Standard Transformer |
| :--- | :---: | :---: |
| MQAR Recall (`W=6`, 3.67x smaller backbone) | `98.18%` (`86.7k` backbone) | `100.00%` (`318.6k` backbone) |
| MQAR Unanswerable AUROC / Slip-Through | `1.0000` / `0.00%` (`100%` cov) | `1.0000` / `50.0%` (ungated) |
| TinyShakespeare Val PPL (`19.3%` fewer params) | `5.08` (`413k` params) | `5.69` (`512k` params) |
| TinyShakespeare Top-1 / Risk-Gated (`c_t > 0.5`) | `51.79%` -> `80.52%` | `48.74%` |
| Full-Triton Prefill `N=2048` / Decode State | `17.41 ms` / `210.1 KB` | `3.50 ms` / `8,192.0 KB` |
| Full-Triton `bf16` BPE-4k Training Throughput | `21,227 tok/s` | — |
| Triton Fwd / Bwd vs PyTorch Autograd | `4.17e-07` / `~1e-06` | — |
| Prefill == Streaming Decode / `3:1` Hybrid | `6.56e-07` / `6.85e-07` | — |
| Horizontal Stitch `32 -> 64 -> 96` (`fp32`) | `2.90e-05` / `5.83e-05` | — |
| State Rollback Diff (`clone_states`) | `0.0` (bit-exact) | — |
| `.safetensors` Reload Diff | `0.0` (bit-exact) | — |

---

## Safetensors Bundle

The repository ships a zero-pickle, HuggingFace-style `.safetensors` bundle at `checkpoints/quatbook_bpe4k/`:

| File | Size | Format / Contents |
| :--- | :---: | :--- |
| `checkpoints/quatbook_bpe4k/model.safetensors` | `4.6 MB` | `fp32` weights (`QuatBookConfig.preset("small")`, `1,187,298` params, weight-tied `embed`/`lm_head` stored once) |
| `checkpoints/quatbook_bpe4k/config.json` | `365 B` | Complete `QuatBookConfig` JSON |
| `checkpoints/quatbook_bpe4k/tokenizer.json` | `256 KB` | Rust Byte-Level BPE-4k tokenizer with special tokens |

Reload check (`0.0` max abs diff on both logits and confidence):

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

## Repository Layout

```text
SPEC.md                         Mathematical specification and proofs
TESTING_AND_EVAL.md             6-tier verification matrix, eval ladder, tool-use protocol
DEFENSE.md                      Technical FAQ addressing 10 core ML/systems/quant critiques
train.py                        Production bf16 AMP trainer with .safetensors export
serve.py                        3-way OpenAI-compatible router (QuatBook -> StoikovKV -> PolyStrata)
quatbook/
  algebra.py                    Hamilton product, qexp_safe, QLinear, QRMSNorm, QHRoPE
  qloba.py                      Q-DeltaLOB (Chunkwise WY + GBA + O(1) state + clone())
  full_qattn.py                 Full-context spread-gated quaternion attention (3:1 hybrid)
  triton_qloba.py               Fused Triton Tier-1 Q-DeltaLOB (fwd + bwd)
  triton_local.py               Fused Triton Tier-2 Local Window (fwd + zero-atomic bwd)
  stitching.py                  Zero-seam horizontal width stitching (stitch_grow_width)
  agent.py                      Risk-gated agent harness, SkillRegistry, ToolRegistry, rollback
  stoikov_bridge.py             3-way HybridRiskRouter + Prometheus /metrics exporter
  data.py                       Streaming ingestion, Byte-Level BPE, memmap shards, loss masking
  checkpoint.py                 Zero-pickle .safetensors save/load
  model.py                      QuatSwiGLU, QuatBookLM, presets, hybrid loss (CE + Risk + BCE)
  baseline.py                   Matched Llama-style Standard Transformer baseline
checkpoints/quatbook_bpe4k/     Exported model.safetensors + config.json + tokenizer.json
tests/                          Unit, hybrid, agentic, stitching & 3-way router tests
benchmarks/                     Scaling, MQAR, LM, WikiText-2, RLVR, stitching & 253x scripts
```

---

## Quickstart

### Run All Tests
```bash
python3 tests/test_quatbook.py
python3 tests/test_agentic.py
python3 tests/test_stitching.py
python3 tests/test_stoikov_bridge.py
```

### Train with Production Memmap Shards
```bash
python3 train.py --shard-dir data/shards_bpe4k --preset small --seq-len 128 --batch-size 16 --steps 100
```
Presets via `QuatBookConfig.preset(...)`: `small`, `15m`, `hybrid_15m`, `125m`, `1b`.

### Serve the 3-Way Risk-Gated Router (QuatBook -> StoikovKV -> PolyStrata)
```bash
python3 serve.py --bundle checkpoints/quatbook_bpe4k --port 8001 \
  --stoikov-url http://127.0.0.1:8000 \
  --polystrata-url http://127.0.0.1:8080
```
Exposes `/health`, `/v1/chat/completions`, `/telemetry`, and Prometheus `/metrics`.

---

## Documentation
- [SPEC.md](SPEC.md) — Quaternion algebra, `Q-DeltaLOB` equations, spectral contraction proof, and Risk Engine objective.
- [TESTING_AND_EVAL.md](TESTING_AND_EVAL.md) — Verification tiers, intelligence/hallucination eval ladder, and risk-triggered tool-use protocol.
- [DEFENSE.md](DEFENSE.md) — Peer-review defense covering the 10 toughest ML, systems, and quant critiques.
