# QuatBook Benchmark Theory, Causal Mechanics & Interpretation Guide

This guide pairs with [`01_BENCHMARK_NUMBERS.md`](./01_BENCHMARK_NUMBERS.md), explaining **what each test evaluates**, **why each measured result occurred**, and **how to interpret the engineering tradeoffs honestly**.

---

## 1. Why `QuatBook-Pure` Beat `Standard-TF` on WikiText-2 (and the Speed Caveat)

- **What the Test Means:** Equal-token, equal-schedule language modeling on official WikiText-2 BPE-8k validation text (`3.974 bytes/token`), comparing `QuatBook-Pure` (`3.15M` total, `1.06M` backbone) against a properly initialized Llama-style `Standard-TF` (`4.12M` total, `2.55M` backbone, `std=0.02` tied embeddings).
- **How the Result Became the Result:** `QLinear` shares weights `4x` across quaternion components, allowing QuatBook to run a wider hidden state (`d_real = 256` vs `192`) with less than half the backbone parameters. Combined with `QRMSNorm` (modulus normalization), `logit_scale`, and `Q-DeltaLOB`'s spectral contraction, QuatBook converged faster and reached **143.1 PPL** vs **164.8 PPL** (`-0.141 nats`, `13.2%` lower PPL) with **7.8x smaller decode KV state** (`294 KB` vs `2,304 KB`).
- **How to Interpret the Tradeoff:** On raw wall-clock training throughput at short `N = 256`, `Standard-TF`'s Flash/SDPA kernel (`140k tok/s`) is still `7.5x` faster than QuatBook's first-gen Triton kernels (`18.7k tok/s`) because QuatBook does not yet tile intra-chunk matmuls with `tl.dot`. The architectural advantage is **quality-per-parameter**, **memory scaling (`O(1)` vs `O(N)`)**, and **calibrated risk signaling**.

---

## 2. Why `fp32` BCE Calibration Dropped ECE by 3.3x

- **What the Test Means:** Evaluates whether the Risk Head's scalar confidence `c_t` behaves as a true probability (`ECE` = Expected Calibration Error, lower is better; `AUROC` = ranking separation between correct and incorrect predictions).
- **How the Result Became the Result:** Pure Deep Gambler loss optimizes a sharp binary threshold at $p_\theta(y^*) = 1/o = 0.40$. On open-ended BPE-8k text where most next tokens have probability $< 0.40$, the Risk Head drove `c_t` toward a step function, yielding `ECE = 0.1760` and `AUROC = 0.6582`. Adding an autocast-safe `fp32` BCE term (`lambda_cal=0.5`) supervising `c_t` directly against $\mathbf{1}[\arg\max p_\theta = y^*]$ taught `c_t` smooth probability ranking: **AUROC jumped `0.6582 -> 0.8309`** and **ECE dropped `0.1760 -> 0.0539`**, beating `Standard-TF` on `Sel@0.5` (`95.0%` vs `93.6%`).

---

## 3. Why Zero-Seam Horizontal Stitching Beat Training From Scratch (`135.0` vs `143.1 PPL`)

- **What the Test Means:** Tests whether growing one model horizontally (`1.31M -> 2.15M -> 3.15M`) during training harms or helps final held-out perplexity compared to training `3.15M` from step 0.
- **How the Result Became the Result:** Because the `sqrt(old_D / new_D)` RMSNorm gain compensation, `new_D / old_D` volatility scaling, and zero-initialized new output projections preserve the learned function across every stitch boundary (`2.90e-05` in `fp32`), Stage 1 acts as a fast **low-rank curriculum**, locking in core syntactic structure quickly before Stages 2 and 3 expand head and FFN capacity without destroying Stage 1 representations. Result: **`135.0 PPL`** (`-8.1 PPL` better than scratch `QuatBook-Pure`, `-29.8 PPL` better than `Standard-TF`).
- **How to Verify a Stitched Model Is Actually Good:**
  1. Seam delta check (`eval_val` immediately before vs after stitch should be near `0.0`).
  2. Non-zero finite gradients in newly added `w_out[:, old:]` and `w_down[:, old:]` columns.
  3. Final held-out PPL/BPB beats or matches an equal-token scratch baseline at the final width.

---

## 4. Interpreting the `388.2M` (`253.0x`) VRAM Ladder's `1,008.5 PPL`

- A randomly initialized BPE-8k model has **`PPL = 8,192`** (uniform guess over all 8,192 tokens).
- The `bench_param_max_100x.py` ladder ran only **`2-25` steps per stage (~35,000 tokens total)** — roughly `1/50th` of a single WikiText-2 epoch — specifically to find the physical 8 GB VRAM ceiling (`7.26 / 7.62 GB`) and prove zero-seam stability on a `+99.4M`-parameter jump (`+0.16 PPL`).
- Even with 35k tokens, PPL fell `8x` (`8,192 -> 996.2`). Reproducing low WikiText PPL (`~135` at 3M or `~15-20` at 388M) requires millions to billions of training tokens.

---

## 5. Interpreting Clipped GRPO RLVR Tradeoffs

- **No exploration (`0%` `<|abstain|>`):** When SFT never shows a special action token, pure on-policy sampling almost never tries it to discover its positive reward.
- **Un-anchored exploration (`kl_beta=0.02`, `-0.2` bad-abstain):** When base task accuracy is low, the optimal reward hack is **100% abstention** (`mean_R = +0.300`).
- **Unclipped vs Clipped GRPO (`kl_beta=0.08`, `-0.5` bad-abstain):**
  - Unclipped GRPO drifted farther (`KL = 1.695`) to discover `11.33%` `<|abstain|>` and best mean reward (`-0.1209`).
  - Clipped GRPO (`eps=0.2`, 3 inner epochs/batch) kept KL **`2.4x` tighter (`0.694`)**, pushed solvable accuracy higher (**`55.08%`** vs `52.34%` SFT), and slashed high-confidence hallucinations **`25.5x` (`19.92% -> 0.78%`)**.
