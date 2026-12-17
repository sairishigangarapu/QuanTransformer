# QuatBook (`QuanTransformer`)

**Quaternion Algebra ($\mathbb{H}$) + High-Frequency Trading (HFT) Limit Order Book Microstructure $\to$ Linear-Time, Risk-Gated Transformer Architecture.**

QuatBook replaces $O(N^2)$ softmax attention and $O(N)$ growing KV caches with **Q-DeltaLOB** — a two-tier quaternion matching engine with **fused Triton forward & backward GPU kernels**, **4× Hamilton weight sharing**, **constant $O(1)$ decode state**, and an end-to-end **HFT Risk Engine** trained with anti-collapse Deep Gambler abstention loss.

---

## Key Verified Results

| Benchmark | **QuatBook (`Q-DeltaLOB`)** | **Standard Transformer** |
| :--- | :---: | :---: |
| **MQAR Associative Recall** ($W=6$, 3.67× smaller backbone) | **`98.18%`** (`86.7k` backbone) | `100.00%` (`318.6k` backbone) |
| **MQAR Unanswerable AUROC / Hallucination Slip** | **`1.0000` / `0.00%`** (`100%` cov) | `1.0000` / `50.0%` *(ungated)* |
| **TinyShakespeare Val PPL** (`19.3%` fewer params) | **`5.08`** (`413k` params) | `5.69` (`512k` params) |
| **TinyShakespeare Top-1 / Risk-Gated Acc (`c_t > 0.5`)** | **`51.79%` → `80.52%`** | `48.74%` |
| **Full-Triton Prefill `N = 2048` / Decode KV State** | **`17.41 ms`** / **`210.1 KB`** | `3.50 ms` / `8,192.0 KB` |
| **Full-Triton `bf16` BPE-4k Training Throughput** | **`21,227 tok/s`** *(RTX 4060)* | — |
| **Prefill == $O(1)$ Streaming Decode / `.safetensors` Reload** | **`6.56e-07`** / **`0.0` bit-exact** | — |

---

## Repository Layout

```text
├── SPEC.md                        # Complete mathematical specification & proofs
├── TESTING_AND_EVAL.md            # Testing matrix, eval ladder, tool-use & hyperparams
├── DEFENSE.md                     # Technical FAQ & peer-review defense
├── train.py                       # Production bf16 AMP trainer with .safetensors export
├── quatbook/
│   ├── algebra.py                 # Hamilton product, qexp_safe, QLinear, QRMSNorm, QHRoPE
│   ├── qloba.py                   # Q-DeltaLOB (Chunkwise WY + GBA + O(1) Streaming State)
│   ├── triton_qloba.py            # Fused Triton Tier-1 Q-DeltaLOB (fwd + bwd)
│   ├── triton_local.py            # Fused Triton Tier-2 Local Window (fwd + zero-atomic bwd)
│   ├── model.py                   # QuatSwiGLU, QuatBookLM, Scaling Presets, Risk Engine
│   ├── data.py                    # Streaming ingestion, Rust Byte-Level BPE, memmap shards
│   ├── checkpoint.py              # Zero-pickle .safetensors bundle save/load
│   └── baseline.py                # Matched Standard Transformer (RoPE + SDPA + SwiGLU)
├── checkpoints/quatbook_bpe4k/    # Pre-exported model.safetensors + config.json + tokenizer.json
├── tests/test_quatbook.py         # Unit, equivalence, causality, gradient & Theorem 1 tests
└── benchmarks/                    # Scaling, MQAR hallucination & TinyShakespeare LM scripts
```

---

## Quickstart

### 1. Run Verification Tests
```bash
python3 tests/test_quatbook.py
```

### 2. Load the Exported `.safetensors` Bundle
```python
import torch
from quatbook import load_safetensors_bundle
from quatbook.data import QuatBookTokenizer

model, cfg = load_safetensors_bundle("checkpoints/quatbook_bpe4k", device="cuda")
tok = QuatBookTokenizer.load("checkpoints/quatbook_bpe4k/tokenizer.json")

ids = torch.tensor([tok.encode("ROMEO:\n")], device="cuda")
out = model(ids, return_state=True)
print("Logits:", out["logits"].shape, "Execution confidence c_t:", out["confidence"][0, -1].item())
```

### 3. Production Ingestion & Training
```bash
python3 train.py --shard-dir data/shards_bpe4k --preset small --seq-len 128 --batch-size 16 --steps 100
```
Available scaling presets via `QuatBookConfig.preset(...)`: `"small"`, `"15m"`, `"125m"`, `"1b"`.

---

## Documentation
- **[SPEC.md](SPEC.md)** — Full quaternion algebra, `Q-DeltaLOB` cancel-and-replace equations, spectral contraction proof, and Risk Engine objective.
- **[TESTING_AND_EVAL.md](TESTING_AND_EVAL.md)** — 6-tier verification matrix, intelligence/hallucination eval ladder, and risk-triggered web/tool-use protocol.
- **[DEFENSE.md](DEFENSE.md)** — Deep technical FAQ addressing the 10 toughest ML, systems, and quant critiques.
