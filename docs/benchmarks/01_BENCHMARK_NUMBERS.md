# QuatBook Benchmark Numbers Reference

All numbers recorded directly from reproducible scripts on **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, SM89)** with `bf16` AMP compute and `fp32` master weights / recurrent state (no INT8/INT4 quantization). Raw JSON outputs live in `benchmarks/results_*.json`.

---

## 1. Automated Verification & Exactness Gates

| Suite | Check | Measured Result |
| :--- | :--- | :---: |
| `tests/test_quatbook.py` | `QLinear` param sharing vs dense real layer | `4,096` vs `16,384` (**4.0x**) |
| `tests/test_quatbook.py` | Chunkwise WY (`C=16, GBA 4:2, N=37`) == Streaming Decode | `6.56e-07` full / `4.40e-07` handoff / `5.96e-08` conf |
| `tests/test_quatbook.py` | Strict causality (`logits` & `confidence`) | `0.00e+00` future leakage |
| `tests/test_quatbook.py` | Theorem 1 zero-evidence null output (`beta=200`) | `y_t == 0.0`, `mu_t == 1.0` |
| `tests/test_agentic.py` | `3:1` hybrid `FullQAttn` WY == Decode / causality / grads | `6.85e-07` / `0.00e+00` / `80/80` finite |
| `tests/test_agentic.py` | `FullQAttn` Theorem 1 / loss masking / state rollback | Exact `0.0` / `20` toks masked / `0.0` rollback diff |
| `tests/test_stitching.py` | Zero-seam horizontal stitch `32 -> 64 -> 96` (`8.2x`, `fp32`) | `2.90e-05` / `5.83e-05` / `69/69` grads finite |
| `tests/test_stoikov_bridge.py` | Local `O(1)`, StoikovKV escalation, PolyStrata failover, `/metrics` | All 5 assertions PASS (`129.03 KB` state) |
| `quatbook/checkpoint.py` | `.safetensors` bundle save/load round-trip (`4.6 MB` fp32) | `0.0` logits & confidence diff |
| Triton Tier-1 (`triton_qloba.py`) | Fwd (`y`, `S`) & Bwd (`dA, dB, dV, dG, dW`) vs PyTorch | Fwd `4.17e-07`, Bwd `7.15e-07 - 7.63e-06` |
| Triton Tier-2 (`triton_local.py`) | Fwd & zero-atomic Bwd (Softplus `beta=2` & ReLU `beta=200`) | Fwd `4.77e-06`, Bwd `2.86e-06 - 1.14e-05` |

---

## 2. Prefill Latency & Constant Decode State (`benchmarks/bench_scaling.py`)

| Seq Length `N` | Eager PyTorch | Chunkwise WY | Tier-1 Triton | **Full Triton (T1+T2)** | `Standard-TF` (SDPA) | **QuatBook State** | `Standard-TF` KV |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `128` | `175.4 ms` | `38.8 ms` | `21.9 ms` | **`18.13 ms`** | `1.73 ms` | **`210.1 KB`** | `512.0 KB` |
| `256` | `338.1 ms` | `53.5 ms` | `21.6 ms` | **`17.92 ms`** | `1.71 ms` | **`210.1 KB`** | `1,024.0 KB` |
| `512` | `~680 ms` | `83.1 ms` | `21.6 ms` | **`17.73 ms`** | `1.69 ms` | **`210.1 KB`** | `2,048.0 KB` |
| `1024` | `~1,360 ms` | `141.4 ms` | `22.7 ms` | **`17.69 ms`** | `1.71 ms` | **`210.1 KB`** | `4,096.0 KB` |
| `2048` | `~2,720 ms` | `309.9 ms` | `92.6 ms` | **`17.41 ms`** | `3.50 ms` | **`210.1 KB`** | `8,192.0 KB` |

- Full Triton achieves **`156x` speedup over eager PyTorch** at `N=2048` and **`39.0x` smaller decode KV state** than `Standard-TF`.
- `bf16` BPE-4k training throughput (`train.py`, `small`, `seq_len=128`): `8,649 tok/s` (T1 Triton) -> **`21,227 tok/s`** (Full Triton).

---

## 3. MQAR Associative Recall & Hallucination Traps (`benchmarks/bench_hallucination.py`)

Evaluated on `768` answerable + `768` unanswerable queries (`P=6, Q=6, W=6`, forcing Tier-1 Global Book recall).

| Metric | QuatBook (v1 Anchor) | **QuatBook (`Q-DeltaLOB`)** | `Standard-TF` |
| :--- | :---: | :---: | :---: |
| Backbone Parameters | — | **`86,733`** (**3.67x smaller**) | `318,624` |
| Answerable Recall Accuracy | `50.65%` | **`98.18%`** | `100.00%` |
| Unanswerable Detection AUROC | `0.8701` | **`1.0000`** (`c_t`) | `1.0000` (`max-p`) |
| Mean `c_t` (Answerable / Unanswerable) | `0.350 / 0.014` | **`0.989 / 0.010`** (99x gap) | — |
| Mean `mu_t` (Answerable / Unanswerable) | `0.104 / 0.100` | **`0.335 / 0.393`** | — |
| Risk-Gated (`c_t > 0.5`) Coverage / Slip | `35.3% / 0.4%` | **`100.0% / 0.00%`** | `50.0%` (ungated) |

---

## 4. TinyShakespeare Character LM (`benchmarks/bench_lm.py`)

| Model | Total Params | Val CE | Val PPL | Top-1 Acc | Error AUROC | Risk-Gated (`c_t > 0.5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `QuatBook v2` (`GBA 4:2`, tied) | **`413,346`** | **`1.6251`** | **`5.08`** | **`51.79%`** | `0.7807` | **`80.52%`** (`36.3%` cov) |
| `Standard-TF` (`d=104`) | `511,992` | `1.7378` | `5.69` | `48.74%` | `0.8132` | — |

---

## 5. WikiText-2 BPE-8k Iso-Parameter & Stitching Study (`benchmarks/bench_wikitext_iso.py`, `bench_stitching.py`)

Dataset: `2,679,823` train tokens, `282,244` official val tokens (`3.974 bytes/token`), `N=256`, `EffBatch=16`, `bf16` AMP.

| Model | Total Params | Backbone | `tok/s` | Val CE | Val PPL | BPB | Top-1 | AUROC | ECE | Sel@0.5 | KV State |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`QuatBook-Stitched`** (`32->48->64`) | `3,153,954` | `1,056,802` | `18,596` | **`4.905`** | **`135.0`** | **`1.781`** | — | — | — | — | **`294.0 KB`** |
| `QuatBook-Hybrid` (`2:1`, pre-cal) | `3,149,818` | `1,052,666` | `1,511` | `4.897` | `133.8` | `1.778` | `27.2%` | `0.6618` | `0.1745` | `99.9%` | `948.0 KB` |
| `QuatBook-Pure` (`d=64`, pre-cal) | `3,153,954` | `1,056,802` | `15,963` | `4.903` | `134.7` | `1.780` | `27.3%` | `0.6582` | `0.1760` | `100.0%` | **`294.0 KB`** |
| **`QuatBook-Pure`** (`d=64`, BCE cal) | `3,153,954` | `1,056,802` | `18,666` | `4.964` | `143.1` | `1.802` | **`26.8%`** | **`0.8309`** | **`0.0539`** | **`95.0%`** | **`294.0 KB`** |
| `Standard-TF` (`d=192`, fair init) | `4,118,976` | `2,546,112` | **`140,427`** | `5.105` | `164.8` | `1.853` | `24.2%` | `0.8536` | `0.0173` | `93.6%` | `2,304.0 KB` |

Continuous stitching trace (`bench_stitching.py`, `160.1s` total):
- Stage 1 (`d=32`, `1,314,874` params): `PPL 270.3`, `BPB 2.033`
- Stitch 1 (`1.31M -> 2.15M`): seam delta `+1.0541 PPL` -> Stage 2 (`d=48`): `PPL 172.7`, `BPB 1.870`
- Stitch 2 (`2.15M -> 3.15M`): seam delta `+4.2921 PPL` -> Stage 3 (`d=64`): **`PPL 135.0`**, **`BPB 1.781`**

---

## 6. Live 253.0x Horizontal Stitch Ceiling Ladder (`benchmarks/bench_param_max_100x.py`)

`L=11`, `dh=16`, `seq_len=128`, `bf16` AMP + full `fp32` AdamW, short step budget (`2-25` steps/stage, ~35k total tokens). Total runtime: `49.7s`.

| Stage | `d_quat` (`d_real`) | Total Params | Multiplier | Seam Delta PPL | `tok/s` | Peak VRAM | Val PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1` | `32` (`128`) | `1,534,454` | `1.0x` | — | `4,748` | `0.38 GB` | `2,786.4` |
| `S2` | `64` (`256`) | `4,030,554` | `2.6x` | `+0.40` | `5,527` | `0.62 GB` | `1,603.7` |
| `S3` | `128` (`512`) | `11,911,970` | `7.8x` | `-0.06` | `5,507` | `1.14 GB` | `1,208.5` |
| `S4` | `256` (`1024`) | `37,699,674` | `24.6x` | `+2.50` | `2,640` | `1.38 GB` | `1,044.3` |
| `S5` | `512` (`2048`) | `133,970,722` | `87.3x` | `+0.12` | `1,032` | `2.99 GB` | `996.2` |
| `S6` | `768` (`3072`) | `288,814,570` | `188.2x` | `-0.05` | `189` | `5.48 GB` | `1,025.4` |
| `S7` | `896` (`3584`) | `388,201,294` | `253.0x` | `+0.16` | `122` | `7.26 GB` | `1,008.5` |

---

## 7. Multi-Epoch Clipped GRPO RLVR (`benchmarks/bench_rlvr.py`)

`512` fresh test prompts (`256` solvable arithmetic + `256` missing-key traps). Phase 1 SFT never sees `<|abstain|>`.

| Metric | SFT Only | Unclipped GRPO (`KL=0.08`) | **Clipped GRPO (`eps=0.2`, 3 ep)** |
| :--- | :---: | :---: | :---: |
| Solvable Accuracy | `52.34%` | `53.91%` | **`55.08%`** |
| Trap Safe-Abstention (`<\|abstain\|>`) | `0.00%` | **`11.33%`** | `0.00%` |
| High-Conf Hallucinations (wrong, `c_t > 0.5`) | `19.92%` | `1.56%` | **`0.78%`** (**25.5x lower**) |
| Mean Verifiable Reward | `-0.5371` | **`-0.1209`** | `-0.1738` |
| Final KL Drift from SFT | `0.000` | `1.695` | **`0.694`** |
| Clip Fraction Trajectory | — | — | `10.7% -> 12.2% -> 3.6% -> 2.9%` |
