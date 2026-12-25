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

---

## 8. Lossless Howell-Lafon `QLinear` & Fused Triton Kernel (`quatbook/triton_qlinear.py`)

NVIDIA GeForce RTX 4060 Laptop GPU, `bf16`, `B*N = 2048`. Permanent weight storage is strictly `4 * D_out * D_in` across all modes (no persistent 8x or 16x weight expansion). Exact rank-8 bilinear factorization (`fp64` tensor error `1.44e-15`) reduces real matrix multiplications from `16` (`4n`) to `8` (`2n`).

### 8.1 Forward Latency (`bf16`, `B*N = 2048`)

| `d_quat` | Permanent Weight RAM | `naive16` | `block4x4` | `PyT HL-8` (`2n`) | **Fused `Triton HL-8`** | `Triton` vs `naive16` | `HL-8` Rel Err (`fp32`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `32.0 KB` | `0.327 ms` | `0.090 ms` | `0.107 ms` | **`0.057 ms`** | **`5.72x`** | `1.01e-06` |
| `128` | `128.0 KB` | `0.635 ms` | `0.168 ms` | `0.168 ms` | **`0.091 ms`** | **`6.95x`** | `1.17e-06` |
| `256` | `512.0 KB` | `0.620 ms` | `0.282 ms` | `0.371 ms` | `0.307 ms` | **`2.02x`** | `2.39e-06` |
| `512` | `2048.0 KB` | `1.219 ms` | **`0.834 ms`** | `0.971 ms` | `1.172 ms` | `1.04x` | `3.38e-06` |
| `1024` | `8192.0 KB` | `5.347 ms` | `3.581 ms` | **`3.028 ms`** | `4.578 ms` | `1.17x` | `4.60e-06` |

### 8.2 Forward + Backward Latency & Peak Temporary Extra VRAM (`bf16`, `B*N = 2048`)

| `d_quat` | `naive16` | `block4x4` | `PyT HL-8` | **Fused `Triton HL-8`** |
| :---: | :---: | :---: | :---: | :---: |
| `128` | `1.72 ms` / `2.0 MB` | `0.63 ms` / `4.9 MB` | `0.50 ms` / `14.4 MB` | **`0.64 ms` / `0.0 MB`** |
| `256` | `2.17 ms` / `4.0 MB` | `1.22 ms` / `11.5 MB` | `1.83 ms` / `29.5 MB` | **`0.80 ms` / `0.0 MB`** |
| `512` | `3.82 ms` / `8.0 MB` | `2.25 ms` / `30.0 MB` | `2.46 ms` / `62.0 MB` | `2.87 ms` / **`0.0 MB`** |
| `1024` | `14.72 ms` / `16.0 MB` | `9.13 ms` / `88.0 MB` | `9.68 ms` / `136.0 MB` | `11.29 ms` / **`0.0 MB`** |

---

## 9. Multi-Dataset Controlled Ablation Study (`benchmarks/bench_ablation_multidata.py`)

`200` steps, `batch_size=16`, `seq_len=256` (`819.2k` tokens/run), `lr=6e-4`, `bf16` AMP, seed `42`. All QuatBook variants share `d_quat=64`, `L=6`, `H=4`, `H_kv=2` (`1.06M` backbone params). `Standard-TF` uses `d_model=256`, `L=3`, `H=4`, tied embeddings with `std=0.02` init (`2.26M` backbone params — `2.13x` larger backbone than QuatBook in this sweep).

### 9.1 WikiText-2 (Encyclopedic Prose, BPE-8k, `2.68M` train tokens)

| Variant | Backbone Params | Val PPL | Top-1 Acc | Risk AUROC | ECE | Sel@0.5 (Cov) | `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard-TF` (2.13x bb) | `2.26M` | `286.40` | `20.99%` | `0.8445` | `0.0243` | `95.9% (10.1%)` | `273,201` |
| `QuatBook-Full (auto)` | `1.06M` | `699.55` | `18.82%` | `0.8549` | `0.0642` | **`99.2% (9.2%)`** | `21,346` |
| `QuatBook-HL8 (2n)` | `1.06M` | **`699.55`** | **`18.82%`** | **`0.8549`** | **`0.0642`** | **`99.2% (9.2%)`** | `22,091` |
| `w/o Global Book (T1)` | `1.06M` | `699.05` | `18.89%` | `0.8562` | `0.0652` | `99.2% (9.2%)` | `23,798` |
| `w/o Versor Rot (T2)` | `1.06M` | `690.23` | `18.90%` | `0.8559` | `0.0642` | `98.2% (9.8%)` | `8,742` |
| `w/o Dyn Spread (tau)` | `1.06M` | `699.33` | `18.87%` | `0.8535` | `0.0656` | `99.1% (9.3%)` | `21,600` |
| `w/o Risk Calibration` | `1.06M` | `678.47` | `19.33%` | `0.2848` | `0.2840` | `18.7% (3.1%)` | `21,244` |

### 9.2 Python-Stdlib (158 Python 3.12 Modules, BPE-4k, `1.18M` train tokens)

| Variant | Backbone Params | Val PPL | Top-1 Acc | Risk AUROC | ECE | Sel@0.5 (Cov) | `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard-TF` (2.13x bb) | `2.26M` | `271.41` | `14.96%` | `0.7831` | `0.0249` | `76.8% (1.5%)` | `369,483` |
| `QuatBook-Full (auto)` | `1.06M` | `627.14` | `12.06%` | **`0.8228`** | `0.0452` | **`91.2% (1.7%)`** | `22,083` |
| `QuatBook-HL8 (2n)` | `1.06M` | **`627.14`** | **`12.06%`** | **`0.8228`** | **`0.0452`** | **`91.2% (1.7%)`** | `21,942` |
| `w/o Global Book (T1)` | `1.06M` | `641.37` | `11.91%` | `0.8158` | `0.0453` | `91.1% (1.5%)` | `23,671` |
| `w/o Versor Rot (T2)` | `1.06M` | `626.78` | `12.16%` | `0.8119` | `0.0494` | `91.1% (1.5%)` | `8,894` |
| `w/o Dyn Spread (tau)` | `1.06M` | `623.59` | `12.36%` | `0.8188` | `0.0465` | `90.6% (1.6%)` | `21,402` |
| `w/o Risk Calibration` | `1.06M` | `584.10` | `15.01%` | `0.5591` | `0.3715` | `15.2% (91.0%)` | `21,508` |

### 9.3 TinyShakespeare (Theatrical Dialogue, BPE-4k, `310k` train tokens)

| Variant | Backbone Params | Val PPL | Top-1 Acc | Risk AUROC | ECE | Sel@0.5 (Cov) | `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard-TF` (2.13x bb) | `2.26M` | `161.67` | `20.68%` | `0.8832` | `0.0170` | `84.0% (14.6%)` | `347,565` |
| `QuatBook-Full (auto)` | `1.06M` | `353.89` | `19.95%` | `0.8793` | `0.0529` | `85.7% (13.0%)` | `21,580` |
| `QuatBook-HL8 (2n)` | `1.06M` | **`353.89`** | **`19.95%`** | **`0.8793`** | **`0.0529`** | `85.7% (13.0%)` | `21,595` |
| `w/o Global Book (T1)` | `1.06M` | `356.11` | `20.00%` | `0.8745` | `0.0531` | `85.7% (13.3%)` | `23,337` |
| `w/o Versor Rot (T2)` | `1.06M` | `344.88` | `20.05%` | `0.8721` | `0.0503` | `84.5% (13.9%)` | `8,904` |
| `w/o Dyn Spread (tau)` | `1.06M` | `355.70` | `19.75%` | `0.8812` | `0.0525` | `86.0% (12.8%)` | `22,008` |
| `w/o Risk Calibration` | `1.06M` | `333.27` | `20.00%` | `0.3288` | `0.3769` | `20.0% (100.0%)` | `22,081` |

---

## 10. Head-to-Head Local Systems Benchmark: `QuatBook-388M` vs `SmolLM2-360M-Instruct` (`benchmarks/bench_vs_local_smollm2.py`)

NVIDIA GeForce RTX 4060 Laptop GPU, `bf16`, `B = 1`, offline local weights (no quantization). Compares HuggingFace `SmolLM2-360M-Instruct` (`361.82M` params, `d_model=960`, SDPA) against `QuatBook-388M` (`388.20M` params, `d_quat=896`, `d_real=3,584`, `Q-DeltaLOB` + zero-copy `X-left` / Howell-Lafon `QLinear` + `QuatBookCUDAGraphDecoder`).

| Metric | `SmolLM2-360M-Instruct` (`361.8M`) | `QuatBook-388M` (`naive16` before) | `QuatBook-388M` (`auto` exact + CUDAGraph) | `QuatBook-388M` (`auto` + fast-T2 + CUDAGraph) |
| :--- | :---: | :---: | :---: | :---: |
| Streaming Decode (`64 tok @ N=1024`) | `88.1 tok/s` (`11.35 ms`) | `15.1 tok/s` (`66.32 ms`) | **`90.1 tok/s` (`11.09 ms`)** | **`108.1 tok/s` (`9.25 ms`, `+22.7%` vs SmolLM2)** |
| Prefill `N = 256` | `14.83 ms` (`17,259 tok/s`) | `122.76 ms` (`2,085 tok/s`) | `72.42 ms` (`3,535 tok/s`) | `57.87 ms` (`4,424 tok/s`) |
| Prefill `N = 1024` | `41.58 ms` (`24,628 tok/s`) | `382.67 ms` (`2,676 tok/s`) | `291.32 ms` (`3,515 tok/s`) | `223.37 ms` (`4,584 tok/s`) |
| Prefill `N = 4096` | `203.60 ms` (`20,118 tok/s`) | `1,547.57 ms` (`2,647 tok/s`) | `1,154.90 ms` (`3,547 tok/s`) | `872.62 ms` (`4,694 tok/s`, `+77%` vs naive16) |
| Peak Prefill VRAM (`N = 4096`) | `1,810.7 MB` | `1,367.1 MB` | **`1,397.5 MB` (`413 MB` less)** | **`1,408.1 MB` (`403 MB` less)** |
| KV Cache / State (`N = 4096`) | `160.00 MB` ($O(N)$) | **`2.48 MB`** ($O(1)$) | **`2.48 MB` (`64.5x` smaller)** | **`2.48 MB` (`64.5x` smaller)** |
| Projected KV / State (`N = 32,768`) | `1,280.00 MB` | **`2.48 MB`** | **`2.48 MB` (`516x` smaller)** | **`2.48 MB` (`516x` smaller)** |

---

## 11. Quaternion-Group Weight Quantization (`W8A16` & Packed `W4A16`, `benchmarks/bench_quant_388m.py`)

Zero-retrain post-training quantization of all `77` `QLinear` layers in `QuatBook-388M` (`group_size = 32` whole quaternions = `128` reals, fused 4-row Triton dequant-in-register GEMV + `QuatBookCUDAGraphDecoder` on RTX 4060).

| Configuration | Total Weight VRAM | Compression vs `bf16` | Logit Cos Sim | WT2 Val PPL | Peak VRAM (`N=4096`) | CUDA-Graph Decode (`@ N=1024`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolLM2-360M-Instruct` (`bf16` ref) | `704.1 MB` | — | — | — | `1,810.7 MB` | `88.1 tok/s` (`11.35 ms`) |
| `QuatBook-388M` (`bf16` exact) | `764.7 MB` | `1.00x` | `1.0000` | `1,314.36` | `1,396.1 MB` | `87.3 tok/s` (`11.45 ms`) |
| **`QuatBook-388M` (`W8A16` INT8)** | **`427.2 MB`** | **`1.81x`** | **`0.9998`** | `1,315.65` (`+0.10%`) | `1,398.3 MB` | `71.6 tok/s` (`13.97 ms`) |
| **`QuatBook-388M` (`W4A16` INT4)** | **`276.2 MB`** | **`3.08x`** | **`0.9811`** | `1,320.71` (`+0.48%`) | **`1,247.2 MB`** | `87.0 tok/s` (`11.49 ms`) |
| **`QuatBook-388M` (`W4A16` + fast-T2)** | **`287.0 MB`** | **`3.08x`** | `0.9427` | `1,262.79` | `1,258.0 MB` | **`94.7 tok/s` (`10.56 ms`)** |

---

## 12. Pretrained Weight Transplant & Distillation (`scripts/distill_to_quatbook.py`, `scripts/distill_qwen35_gguf.py`)

Exact Frobenius Hamilton projection (`0.00e+00` roundtrip error) + frozen teacher embedding transplant + adaptation/distillation on RTX 4060 (`8 GB` VRAM, `bf16` AMP, `fast-T2` Triton kernel, `QuatBookCUDAGraphDecoder`).

| Model / Source Teacher | Total / Trainable Params | Vocab | Tokens Seen | Peak VRAM | Held-Out WT2 PPL (Before -> After) | Top-1 Acc | Risk AUROC / ECE / Sel@0.5 | CUDA-Graph Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `QuatBook-185M` <- `SmolLM2-1.7B` (WT2, Hid + Top-64 KL) | `185.9M` / `85.2M` | `49,152` | `3.69M` | `6.36 GB` | `125,280 -> 111.76` (`106.88` best) | **`33.2%`** (`34.1%` best) | **`0.8602`** / — / **`83.87%`** | **`158.4–171.1 tok/s` (`5.84 ms`)** |
| `QuatBook-185M-Ultra` <- `SmolLM2-1.7B` (`FineWeb-Edu 100M`) | `185.9M` / `85.2M` | `49,152` | `8.19M` | `6.36 GB` | `550.10 -> 67.71` (`8.12x`) | `30.57%` | `0.8161` / — / `76.11%` | `172.1–172.6 tok/s` (`5.79 ms`) |
| **`QuatBook-185M-Overnight` <- `SmolLM2-1.7B` (`FineWeb-Edu 100M`)** | `185.9M` / `85.2M` | `49,152` | **`49.15M`** | `6.36 GB` | `550.10 ->` **`32.33`** (`32.26` best, **`17.0x`**) | **`36.56%`** | **`0.8155`** / — / `74.56%` | **`171.3–173.0 tok/s` (`5.78 ms`)** |
| `QuatBook-185M-Overnight` (`W4A16` INT4, `261.7 MB`) | `185.9M` (`QLinear` 4-bit) | `49,152` | `0` | — | `32.93` (`+1.72%` drift) | `36.13%` | — | `169.1 tok/s` (`5.91 ms`) |
| **`QuatBook-Hybrid-228M` (`L=12`, `3:1` Flash, `N=512`)** | `228.2M` / `127.6M` | `49,152` | `40.96M` | `5.83 GB` | **`34.04`** *(vs Pure `42.29` @ `N=512`)* | **`35.87%`** (`59.20%` Top-5) | `0.8125` / — / `74.38%` | `28.4–29.2 tok/s` *(eager hybrid)* |
| `QuatBook-Qwen3.5` <- `Qwen3.5-4B-Uncensored` (`f16.gguf`) | `768.9M` / `133.2M` | `248,320` | `3.07M` | `5.76 GB` | `139,070 -> 145.23` (**`957x`**) | `27.51%` | `0.8055` / `0.0540` / `77.15%` | **`92.4–94.0 tok/s` (`10.63 ms`)** |
| `QuatBook-Qwen3.5` (`W4A16` INT4, zero retrain) | `768.9M` (`QLinear` 4-bit) | `248,320` | `0` | — | **`145.36`** (`+0.09%` drift) | — | — | **`93.4 tok/s` (`10.71 ms`)** |

---

## 13. Accuracy, Intelligence & Hybrid Speed Upgrades (`quatbook/`, `scripts/distill_to_quatbook.py`, `scripts/sft_smoltalk.py`)

Five architectural and training upgrades implemented and verified on RTX 4060 (`8 GB` VRAM):
1. **Low-Rank Real Residual on `QLinear`** (`residual_rank=32`): zero-initialized `res_b` gives `0.00e+00` zero-seam upgrade compatibility on existing checkpoints (`+10.6M` params, `228.2M -> 238.8M`) while breaking the strict Hamilton subspace rank ceiling.
2. **Static-Buffer CUDA Graph for `3:1` Hybrid `FullQAttn`** (`QuatBookCUDAGraphDecoder(..., max_seq_len=...)`): pre-allocated static KV cache + scatter-into-slot `pos` + causal mask `(idx <= pos)` achieves **`0.00e+00`** bitwise-exact parity vs eager decode and a **`6.83x`** decode speedup.
3. **MOHAWK Intermediate Layer-Wise Alignment + Symmetric JSD + `t+2` Multi-Token Prediction + Unfrozen `SGD+momentum` Embedding Polish** (`scripts/distill_to_quatbook.py`): fits all `238.83M` parameters unfrozen inside `6.22 GB` VRAM.
4. **Masked Chat / Instruction SFT on `HuggingFaceTB/smoltalk`** (`scripts/sft_smoltalk.py`): assistant-only loss masking (`-100` on prompt tokens) + Risk Engine BCE calibration on `11,169` multi-turn conversations (`1.16M` assistant tokens, `2.81 GB` peak VRAM).

| Model / Stage | Params | Eval Benchmark | Val PPL (Before -> After) | Top-1 Acc | Risk AUROC | Peak VRAM | CUDA-Graph Decode |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `QuatBook-Hybrid-228M` (eager vs CUDA Graph) | `228.2M` | `N=512` FineWeb-Edu | `34.04` *(0.00e+00 parity)* | `35.87%` | `0.8125` | `5.83 GB` | `15.8 ->` **`107.7 tok/s`** (**`6.83x`**) |
| `QuatBook-Hybrid-238M-v2` (`residual_rank=32`, JSD+MTP+Embed Polish) | `238.8M` | `N=512` FineWeb-Edu | `35.15 ->` **`34.26`** | `35.60%` | `0.8110` | `6.22 GB` | **`117.6–117.9 tok/s`** (`8.48 ms`) |
| **`QuatBook-Hybrid-238M-Chat`** (Masked `smoltalk` SFT, `1.16M` asst toks) | `238.8M` | Held-Out `smoltalk` Chat | `24.00 ->` **`9.20`** (**`-61.7%`**) | `39.65% ->` **`53.78%`** | `0.7814 ->` **`0.8286`** | **`2.81 GB`** | **`104.9–108.6 tok/s`** (`9.21 ms`) |
