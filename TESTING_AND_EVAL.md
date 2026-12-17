# QuatBook Transformer — Testing, Benchmarking, Intelligence & Tool-Use Blueprint

This document defines the complete verification, evaluation, agentic tool-use, token-efficiency, and hyperparameter playbook for scaling **QuatBook (`Q-DeltaLOB`)** from prototype (`0.4M–1.2M`) to production (`15M / 125M / 1B+`).

---

## 1. Software & Mathematical Verification Suite (Testing)

Every code change or kernel optimization must pass all 6 tiers of testing before merging:

| Test Tier | What It Verifies | Pass Criterion | Implementation |
| :--- | :--- | :--- | :--- |
| **T1. Algebraic Invariants** | Hamilton associativity, non-commutativity, Hermitian symmetry/skew-symmetry, versor isometry & scalar invariance, `QH-RoPE` relative-offset invariance | `< 1e-12` (fp64) | `verify_math.py` |
| **T2. Kernel Equivalence** | Fused Triton Tier-1 (`triton_qdeltalob`) & Tier-2 (`triton_qlocal_window`) fwd + bwd vs PyTorch reference across GBA (`n_kv_heads < n_heads`), non-power-of-2 `dh`, non-multiple `N`, Softplus & hard ReLU | Fwd `< 1e-5`, Bwd `< 1e-4` | `test_quatbook.py` |
| **T3. Prefill == Decode** | Parallel prefill (`forward`), pure token-by-token streaming (`decode_step`), and mid-sequence handoff (`prefill(N1) -> decode(N2)`) | `< 1e-5` (fp32) | `test_quatbook.py` |
| **T4. Strict Causality** | Perturbing tokens `[K:]` has zero effect on `logits[:, :K]`, `confidence[:, :K]`, and `mu[:, :, :K]` | Exact `0.00e+00` | `test_quatbook.py` |
| **T5. Gradient & Theorem Hygiene** | Finite non-None gradients on 100% of parameters; `qexp_safe` autograd finite at `omega = 0`; Theorem 1 (`y=0, mu=1` above spread); contraction stability over $N = 10{,}000$ | Zero NaNs/Infs; exact Theorem 1 | `test_quatbook.py` |
| **T6. Serialization Integrity** | `.safetensors` bundle (`model.safetensors` + `config.json` + `tokenizer.json`) save/load round-trip with tied weights | Exact `0.0` logit & conf diff | `quatbook/checkpoint.py` |

---

## 2. Systems & Performance Benchmarking

Compare **QuatBook (`Q-DeltaLOB` + Full Triton)** against **Standard Transformer (FlashAttention-2 / SDPA)** and **Linear/Hybrid Baselines (Mamba-2, Gated DeltaNet)** on identical hardware:

1. **Prefill Latency (TTFT — Time To First Token):**
   - Sweep $N \in \{128, 512, 1024, 2048, 4096, 8192, 16384, 32768\}$ at `B = 1` (`bf16`).
   - Track exact **crossover point** where QuatBook's $O(N)$ overtakes FlashAttention-2's $O(N^2)$.
2. **Decode Latency (TPOT — Time Per Output Token):**
   - Measure `ms/token` at context lengths $N = 1\text{k}, 10\text{k}, 100\text{k}$ — verify QuatBook stays **strictly flat $O(1)$** while Standard Transformer degrades linearly with KV bandwidth.
3. **Peak VRAM & KV State Footprint:**
   - Track decode state memory (`KB/MB`) across $N$: QuatBook stays **strictly constant** ($L \cdot H_{kv} \cdot (d_h^2 + 3 W d_h) \cdot 16$ bytes).
4. **Training Throughput (`tok/s` & MFU):**
   - Measure end-to-end `tok/s` with `MemmapTokenDataset` + `bf16` AMP + gradient accumulation.
   - *Current verified baseline on RTX 4060 Laptop GPU (`small`, BPE-4k):* **`21,227 tok/s`** training, **`17.4 ms`** flat prefill up to $N = 2048$, **`210.1 KB`** constant decode state.

---

## 3. Intelligence, Reasoning & Hallucination Evaluation Ladder

Evaluate at **matched parameter count (iso-parameter)** AND **matched training FLOPs (iso-FLOP)** across model scales:

### Stage A — Prototype & Small Scale (`0.5M – 15M`)
- **Language Modeling:** Bits-Per-Byte (**BPB** — tokenizer-agnostic!) and Perplexity (**PPL**) on TinyShakespeare, WikiText-103, and FineWeb-Edu validation splits.
- **Associative Recall & Long Context:** **MQAR** (varying $P$ pairs & distance $> W$), **Needle-in-a-Haystack (NIAH)** at $N = 1\text{k}\text{–}16\text{k}$.
- **Hallucination / Selective Prediction:**
  - **Unanswerable MQAR AUROC** & **Hallucination Slip-Through Rate** at `c_t > 0.5`.
  - **AURC (Area Under Risk-Coverage Curve):** Measures selective error rate across all confidence thresholds $c \in [0, 1]$ (lower is better).
  - **ECE (Expected Calibration Error):** Measures whether `c_t = 0.80` actually corresponds to 80% real-world accuracy.

### Stage B — Mid & Production Scale (`125M – 1B+`)
Run via `lm-evaluation-harness` (zero-shot / few-shot):
- **General Knowledge & Commonsense:** HellaSwag, PIQA, WinoGrande, ARC-Easy, ARC-Challenge, MMLU (5-shot).
- **Math & Code Reasoning:** GSM8K (chain-of-thought), HumanEval / MBPP (pass@1).
- **Long-Context Retrieval & Multi-Hop:** **RULER** (4k–32k), **LongBench**.
- **Truthfulness & Hallucination Resistance:** **TruthfulQA** (MC1/MC2), **HaluEval** (QA, Dialogue, Summarization), **PopQA** (long-tail entity abstention: does `c_t` drop on obscure facts?).

---

## 4. Skill & Tool Usage (Web Search, Code Execution, RAG)

Standard LLMs struggle with tool use because they don't know *when* they don't know — they either hallucinate instead of searching, or over-call tools on trivial facts.

**QuatBook turns tool calling into a mathematically gated liquidity loop:**

```
Decode Token t ──▶ Risk Engine evaluates (c_t, μ_t, μ_glob_t)
                         │
        ┌────────────────┴────────────────┐
        ▼ c_t >= c_high                   ▼ c_t < c_low (Thin Book / High Risk)
   Emit token normally             HALT GENERATION (Risk Trigger)
                                          │
                                          ▼
                            Emit <|tool_call|> (Web Search / RAG / Python REPL)
                                          │
                                          ▼
                            Inject tool output into context ─▶ Prefill updates S_t
                                          │
                                          ▼
                            Re-evaluate c_t (Book is now liquid!) ─▶ Resume Decode
```

### Special Token & Protocol Schema
Already reserved in `quatbook/data.py` (`SPECIAL_TOKENS`), extendable with:
- `<|abstain|>` — Hard refusal / uncertainty declaration when no tool is available.
- `<|tool_call|>`, `<|tool_result|>` — Structured JSON tool invocation & observation injection.

### Tool-Use Benchmarks to Track
1. **Tool-Trigger Precision / Recall:** On mixed known + unknown (post-cutoff / real-time) queries, how accurately does `c_t < c_low` trigger web search *only* when needed?
2. **Unnecessary Tool-Call Rate:** % of easy/known questions where the model wastes a web call.
3. **Post-Search Faithfulness (Groundedness):** After injecting `<|tool_result|>` into the Order Book $S_t$, does answer accuracy jump to >95% and `c_t` rise from `<0.2` to `>0.9`?
4. **Tool Benchmarks:** **BFCL (Berkeley Function Calling Leaderboard)** and **ToolBench** (at 125M–1B+ SFT scale).

---

## 5. Token Efficiency, Parameter Efficiency & Hyperparameter Playbook

### Token & Parameter Efficiency Metrics
- **Bits-Per-Byte (BPB):** $\text{BPB} = \frac{\mathcal{L}_{\text{CE}}}{\ln 2} \cdot \frac{N_{\text{tokens}}}{N_{\text{bytes}}}$ — allows 100% fair comparison across different tokenizers (char vs BPE-4k vs BPE-50k).
- **Tokenizer Fertility:** Average tokens per English word (target `~1.25–1.35` at `V = 32k–50k` Byte-Level BPE).
- **Effective Width per Parameter:** Because `QLinear` uses **4× fewer weights** than real dense layers, QuatBook achieves **~2× wider hidden representations** at the same parameter budget (verified on TinyShakespeare: `d_real=192` QuatBook at `413k` params beat `d_real=104` Standard at `512k` params by `-0.113` val CE / `11%` lower PPL).

### Production Hyperparameter Table

| Parameter | Recommended Setting | Why |
| :--- | :--- | :--- |
| **Head dim `dh` (quats)** | `16`–`32` (`64`–`128` real dims) | Gives `64`–`128` orthogonal associative slots per KV head while keeping $S_t$ register-resident in Triton (`BD <= 32`). |
| **GBA Ratio (`H : H_kv`)** | `2:1` (small) to `4:1` (125M+) | Cuts decode state & Ask/Val compute $2\text{–}4\times$ with negligible quality loss. |
| **Window Schedule (`W`)** | Progressive `(16, 16, 32, 32)` → `(64..128)` | Sharp local syntax in early layers, wider exact local reasoning in deep layers, strictly $O(N)$. |
| **Tie Embeddings** | `True` (with learnable `logit_scale`) | Saves ~25M+ params at BPE-50k while preserving quaternion real-part calibration. |
| **Spread Warmup `beta`** | Anneal `2.0 → 10.0` (or `100.0` hard ReLU) | Prevents dead spreads at step 0 while sharpening sparsity over training. |
| **Risk Loss (`alpha_ce`, `o`)** | `alpha_ce = 0.5–0.7`, `o = 2.5–4.0` | Guarantees non-vanishing LM gradients while calibrating abstention threshold at $p = 1/o$. |
| **Precision Hygiene** | `bf16` weights/projections, `fp32` Book $S_t, Z_t$ | Tensor-core throughput with zero long-context state drift. |
| **Artifact Format** | `.safetensors` + `config.json` + `tokenizer.json` | Zero-pickle security, instant `mmap` loading, HuggingFace-compatible bundle layout. |
