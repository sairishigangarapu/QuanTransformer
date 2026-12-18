# QuatBook Technical Handbook: Quaternion Algebra, Limit-Order-Book Attention, Fused Triton Kernels, Zero-Seam Network Stitching, and Risk-Gated Agency

> **Scope of this Handbook:** This document serves as the complete mathematical, algorithmic, systems, and hardware-level reference for **QuatBook (`QuanTransformer` v0.2.0)**, covering every equation, proof, tensor shape, precision invariant, Triton GPU kernel, zero-seam horizontal network stitching derivation, Risk Engine calibration objective, multi-epoch clipped GRPO RLVR loop, and 3-way risk-gated inference routing (`QuatBook -> StoikovKV -> PolyStrata/Strata`).

---

## Table of Contents

1. [Algebraic Substrate: Quaternions ($\mathbb{H}$) & Geometric Invariants](#1-algebraic-substrate-quaternions-mathbbh--geometric-invariants)
2. [Core Building Blocks: `QLinear`, `QRMSNorm`, `QH-RoPE` & `QuatSwiGLU`](#2-core-building-blocks-qlinear-qrmsnorm-qh-rope--quatswiglu)
3. [Two-Tier Quaternion Delta-Rule Order Book (`Q-DeltaLOB`)](#3-two-tier-quaternion-delta-rule-order-book-q-deltalob)
4. [Optional 3:1 Hybrid Lossless Attention (`FullQAttn`) & State Rollback](#4-optional-31-hybrid-lossless-attention-fullqattn--state-rollback)
5. [Fused Triton GPU Kernel Engine (Tier-1 & Tier-2)](#5-fused-triton-gpu-kernel-engine-tier-1--tier-2)
6. [Zero-Seam Horizontal Network Stitching: Proofs, Verification & Training Protocol](#6-zero-seam-horizontal-network-stitching-proofs-verification--training-protocol)
7. [Hallucination Resistance: Entropy-Augmented Risk Engine & Calibration Loss](#7-hallucination-resistance-entropy-augmented-risk-engine--calibration-loss)
8. [Multi-Epoch Clipped GRPO RLVR with Honesty Rewards](#8-multi-epoch-clipped-grpo-rlvr-with-honesty-rewards)
9. [Risk-Gated Long-Horizon Agent Harness & 3-Way Serving Router](#9-risk-gated-long-horizon-agent-harness--3-way-serving-router)
10. [Precision Hygiene, Serialization & Empirical Ledger](#10-precision-hygiene-serialization--empirical-ledger)

---

## 1. Algebraic Substrate: Quaternions ($\mathbb{H}$) & Geometric Invariants

Implemented in `quatbook/algebra.py`.

### 1.1 Representation & Division-Algebra Decomposition

Every token hidden state is a vector of $D$ quaternions, stored contiguously as real tensor $x_t \in \mathbb{H}^D \cong \mathbb{R}^{D \times 4}$. Each component $q \in \mathbb{H}$ decomposes orthogonally into a scalar **real part** $q_r \in \mathbb{R}$ and a pure imaginary **3D vector part** $\mathbf{q}_v = (q_i, q_j, q_k) \in \mathbb{R}^3$:

- **Conjugate:** $q^* = (q_r, -\mathbf{q}_v)$
- **Euclidean Modulus:** $\|q\| = \sqrt{q_r^2 + \|\mathbf{q}_v\|_2^2} = \sqrt{q \otimes q^*}$
- **Multiplicative Inverse:** $q^{-1} = q^* / \|q\|^2$ (for unit versors $\|u\| = 1$, $u^{-1} = u^*$)

### 1.2 Hamilton Product & Hermitian Inner Product

For $p = (p_r, \mathbf{p}_v)$ and $q = (q_r, \mathbf{q}_v)$, the **Hamilton product** is:
$$p \otimes q = \big(p_r q_r - \mathbf{p}_v \cdot \mathbf{q}_v,\;\; p_r \mathbf{q}_v + q_r \mathbf{p}_v + \mathbf{p}_v \times \mathbf{q}_v\big)$$

Because of the cross product $\mathbf{p}_v \times \mathbf{q}_v$, multiplication is **associative** but **non-commutative** ($p \otimes q \neq q \otimes p$). Unlike real ($\mathbb{R}$) or complex ($\mathbb{C}$) algebras, $\mathbb{H}$ is the smallest normed division algebra that encodes directional order natively inside multiplication.

For vectors $p, q \in \mathbb{H}^d$, the **Quaternion Hermitian Inner Product** separates cleanly into two orthogonal signals:
$$\langle p, q \rangle_{\mathbb{H}} = \sum_{c=1}^{d} p_c \otimes q_c^* \in \mathbb{H}$$
1. **Symmetric Alignment (Real Scalar):** $\text{Re}\langle p, q \rangle_{\mathbb{H}} = \sum_{c=1}^{d}(p_{c,r} q_{c,r} + \mathbf{p}_{c,v} \cdot \mathbf{q}_{c,v})$, satisfying $\text{Re}\langle p, q \rangle_{\mathbb{H}} = \text{Re}\langle q, p \rangle_{\mathbb{H}}$.
2. **Skew-Symmetric Directional Torque (3D Imaginary Vector):** $\text{Im}\langle p, q \rangle_{\mathbb{H}} = \sum_{c=1}^{d}(q_{c,r}\mathbf{p}_{c,v} - p_{c,r}\mathbf{q}_{c,v} - \mathbf{p}_{c,v} \times \mathbf{q}_{c,v})$, satisfying $\text{Im}\langle q, p \rangle_{\mathbb{H}} = -\text{Im}\langle p, q \rangle_{\mathbb{H}}$.

### 1.3 Isometric Versor Rotation & Singularity-Free Exponential Map

Given unit versor $u \in \mathbb{S}^3$ ($\|u\| = 1$), the **sandwich rotation** is $\mathcal{R}_u(v) = u \otimes v \otimes u^*$.

**Proposition 1 (Isometry & Scalar Invariance):**
1. $\|\mathcal{R}_u(v)\| = \|u\|\,\|v\|\,\|u^*\| = \|v\|$ (exact $L_2$ norm preservation).
2. $(\mathcal{R}_u(v))_r = v_r$ (the real confidence scalar is algebraically invariant while $\mathbf{v}_v$ undergoes a 3D $SO(3)$ rotation).
3. Composition law: $\mathcal{R}_{u_2}(\mathcal{R}_{u_1}(v)) = \mathcal{R}_{u_2 \otimes u_1}(v)$.

To map any unbounded torque vector $\boldsymbol{\omega} \in \mathbb{R}^3$ smoothly to $\mathbb{S}^3$ with **finite $C^\infty$ autograd gradients at $\boldsymbol{\omega} = \mathbf{0}$**, `qexp_safe` parameterizes directly in $s = \|\boldsymbol{\omega}\|_2^2$ (guarding `safe_s = where(s < 1e-8, 1.0, s)` before `sqrt`):
$$u(\boldsymbol{\omega}) = \left(\cos\frac{\sqrt{s}}{2},\;\; \text{sinc}\!\left(\frac{\sqrt{s}}{2}\right)\frac{\boldsymbol{\omega}}{2}\right), \qquad \text{for } s < 10^{-8}: \;\; \cos\frac{\sqrt{s}}{2} \approx 1 - \frac{s}{8} + \frac{s^2}{384}, \;\; \text{sinc}\!\left(\frac{\sqrt{s}}{2}\right) \approx 1 - \frac{s}{24} + \frac{s^2}{1920}$$

---

## 2. Core Building Blocks: `QLinear`, `QRMSNorm`, `QH-RoPE` & `QuatSwiGLU`

- **`QLinear` (4x Parameter Sharing):** Maps $x \in \mathbb{H}^{D_{\text{in}}} \to y \in \mathbb{H}^{D_{\text{out}}}$ via $y_o = \sum_d W_{o,d} \otimes x_d + b_o$, requiring $4 D_{\text{out}} D_{\text{in}}$ real parameters versus $16 D_{\text{out}} D_{\text{in}}$ for a dense real layer of width $4D$. Isotropic variance-preserving initialization draws $W_{o,d} = \rho_{o,d}\hat{u}_{o,d}$ with $\hat{u}_{o,d} \sim \text{Uniform}(\mathbb{S}^3)$ and $\mathbb{E}[\rho_{o,d}^2] = 1 / D_{\text{in}}$ (so $\text{Var}(W_{o,d,c}) = 1 / (4 D_{\text{in}})$).
- **`QRMSNorm` (Rotation-Invariant Unit Variance):** Normalizes by the quaternion modulus across all $4D$ real scalars so component variance equals $1$:
  $$\text{RMS}_{\mathbb{H}}(x) = \sqrt{\frac{1}{4D}\sum_{d=1}^{D}\|x_d\|^2 + \varepsilon}, \qquad \text{QRMSNorm}(x)_d = g_d \cdot \frac{x_d}{\text{RMS}_{\mathbb{H}}(x)}$$
- **`QH-RoPE` (Relative-Position Invariance):** Assigns each head channel a deterministic unit axis $\hat{\mathbf{n}}_d \in \mathbb{S}^2$ (Fibonacci sphere) and frequency $\omega_d = \Theta^{-d/d_h}$. Rotating via $r_d(t) = \exp(0, \frac{t \omega_d}{2}\hat{\mathbf{n}}_d)$ guarantees:
  $$\text{Re}\!\left(\mathcal{R}_{r_d(t)}(b_d) \otimes \mathcal{R}_{r_d(s)}(a_d)^*\right) = \text{Re}\!\left(\mathcal{R}_{r_d(t-s)}(b_d) \otimes a_d^*\right)$$
  while **local torque** $\text{Im}\langle b_t, a_j \rangle_{\mathbb{H}}$ is computed from **un-rotated** vectors to prevent absolute position $j$ from leaking into the sandwich rotation.
- **`QuatSwiGLU` (Real-Only Gate Projection):** Computes only the scalar real part $g_r = \text{Re}(W_g \otimes \bar{x}_t) \in \mathbb{R}^{D_{\text{ffn}}}$ at $1/4$ the FLOPs of a full quaternion gate projection, multiplying all 4 components of $u = W_u \otimes \bar{x}_t$ uniformly by $\text{SiLU}(g_r)$.

---

## 3. Two-Tier Quaternion Delta-Rule Order Book (`Q-DeltaLOB`)

Implemented in `quatbook/qloba.py`.

Each head ($h \in \{1, \dots, H\}$ Bid heads sharing $H_{kv}$ Ask/Value books via Grouped-Book Attention, group ratio $G = H / H_{kv}$) operates a two-tier clearinghouse:

### 3.1 Tier 1: Global Cancel-and-Replace Order Book (`Q-DeltaLOB`)

Each KV head maintains an associative liquidity matrix $S_t \in \mathbb{H}^{d_h \times d_h}$ and cumulative depth $Z_t \in \mathbb{R}_{\ge 0}$, both stored strictly in **`fp32`**. Unit-normalized Bids $\hat{b}_t$ and Asks $\hat{a}_t$ ($\|\hat{a}_t\|_2 = \|\hat{b}_t\|_2 = 1$) satisfy:

1. **Strictly Causal Sweep (Read from $S_{t-1}$):**
   $$y^{\text{raw}}_t = S_{t-1} \otimes \hat{b}_t \in \mathbb{H}^{d_h}$$
   If $\hat{b}_t$ is orthogonal to all previously posted keys, $y^{\text{raw}}_t = \mathbf{0}$, naturally collapsing retrieved liquidity depth $L_t = \|y^{\text{raw}}_t\|_2 / \sqrt{4 d_h} \to 0$.
2. **HFT Cancel-and-Replace Update (Delta Rule):**
   $$v^{\text{old}}_t = S_{t-1} \otimes \hat{a}_t, \qquad S_t = \gamma_t S_{t-1} + \beta^{\text{w}}_t (v_t - \gamma_t v^{\text{old}}_t) \otimes \hat{a}_t^*, \qquad Z_t = \gamma_t Z_{t-1} + \beta^{\text{w}}_t$$
   with learned Hawkes cancellation decay $\gamma_t \in (0, 1)$ and maker write rate $\beta^{\text{w}}_t \in (0, 1)$.

**Proposition 2 (Spectral Contraction & Stability):**
Rewriting $S_t = \gamma_t S_{t-1}(I - \beta^{\text{w}}_t \hat{a}_t \hat{a}_t^*) + \beta^{\text{w}}_t v_t \hat{a}_t^*$: since $\|\hat{a}_t\|_2 = 1$ and $\beta^{\text{w}}_t \in (0, 1)$, the eigenvalues of $(I - \beta^{\text{w}}_t \hat{a}_t \hat{a}_t^*)$ lie in $\{1, 1 - \beta^{\text{w}}_t\} \subset (0, 1]$. Thus the transition operator has spectral norm $\le \gamma_t < 1$, preventing recurrent state explosion as $N \to \infty$.

### 3.2 Tier 2: Local Top-of-Book Window & Unified Clearinghouse

For causal window $j \in \mathcal{W}(t) = \{\max(1, t - W + 1), \dots, t\}$:
$$e_{t,j} = \text{ReLU}_\beta\!\left(\frac{\text{Re}\langle \tilde{b}_t, \tilde{a}_j \rangle_{\mathbb{H}}}{\sqrt{4 d_h}} - \tau^{\text{loc}}_t\right), \qquad s^{\text{glob}}_t = \text{ReLU}_\beta\!\left(g_{\text{glob}}\,L_t - \tau^{\text{bid}}_t\right)$$
with Avellaneda–Stoikov dynamic bid spread driven by scale-invariant normalized volatility $\sigma_t^2 = \frac{1}{4D}\sum_d \|\bar{x}_{t,d} - \bar{x}_{t-1,d}\|^2 \in [0, 4]$:
$$\tau^{\text{bid}}_t = \tau^{(0),\text{bid}}_t + \kappa^{\text{bid}}\,\sigma_t^2 + \eta^{\text{bid}}\,\sigma_t^2 \log(1 + Z_{t-1})$$

Both tiers clear against a shared **No-Fill Cash Reserve** $\epsilon_0 > 0$:
$$\Sigma_t = \epsilon_0 + \sum_{j \in \mathcal{W}(t)} e_{t,j} + s^{\text{glob}}_t, \qquad \mu_t = \frac{\epsilon_0}{\Sigma_t} \in (0, 1], \qquad \mu^{\text{glob}}_t = \frac{\epsilon_0}{\epsilon_0 + s^{\text{glob}}_t}$$
$$y_t = \sum_{j \in \mathcal{W}(t)} \frac{e_{t,j}}{\Sigma_t}\,\mathcal{R}_{\hat{u}^{\text{loc}}_{t,j}}(v_j) + \frac{s^{\text{glob}}_t}{\Sigma_t}\,y^{\text{raw}}_t$$

**Theorem 1 (Zero-Evidence Null Output):** Under hard ReLU ($\beta \to \infty$), if no local token and no global book sweep clears its spread, then $e_{t,j} = 0$, $s^{\text{glob}}_t = 0$, $\mu_t = 1$, and $y_t = \mathbf{0}$ identically.

---

## 4. Optional 3:1 Hybrid Lossless Attention (`FullQAttn`) & State Rollback

Implemented in `quatbook/full_qattn.py`.

A pure recurrent state $S_t \in \mathbb{H}^{d_h \times d_h}$ provides $4 d_h$ orthogonal associative slots per KV head. For long-horizon coding tasks requiring verbatim recall of exact line numbers, symbols, and diffs, setting `full_attn_every=4` replaces every 4th layer with `FullQAttn`: full-context causal spread-gated quaternion attention preserving `QLinear`, GBA, `QH-RoPE`, isometric torque rotation, and Theorem 1.

Both `QLOBAState` and `FullQAttnState` implement exact `.clone()`, exposed via `QuatBookLM.clone_states()`, giving bit-exact (`0.0` diff) hidden-state checkpointing and rollback for speculative agentic branches.

---

## 5. Fused Triton GPU Kernel Engine (Tier-1 & Tier-2)

Implemented in `quatbook/triton_qloba.py` and `quatbook/triton_local.py`.

- **Tier-1 (`triton_qdeltalob`):** Launches one program per `(batch, kv_head)`. The four `float32` register tiles `(Sr, Si, Sj, Sk)` of shape `(BD, BD)` stay resident in GPU registers/SRAM across all $N$ timesteps, eliminating Python loop overhead and HBM state round-trips. Exact reverse-mode backward kernel matches PyTorch autograd to `7.15e-07 - 7.63e-06`.
- **Tier-2 (`triton_qlocal_window`):** Eliminates all 6D HBM `unfold` tensors `(B, H, N, W, dh, 4)`. Uses separate query-parallel (`dB, dBrot, dTau`) and KV-parallel (`dA, dArot, dV`) backward kernels with **zero atomic operations**. Passing `beta` as a runtime scalar eliminates JIT recompilation during Softplus-to-ReLU annealing.
- **CPU / Large-`dh` Fallback:** Exact **Chunkwise WY-Representation** (`_chunkwise_wy_deltalob`) solves all chunks in parallel via batched `torch.linalg.solve_triangular`, propagating only chunk boundaries sequentially (`N / C` steps).

---

## 6. Zero-Seam Horizontal Network Stitching: Proofs, Verification & Training Protocol

Implemented in `quatbook/stitching.py`.

### 6.1 Mathematical Derivation of Zero-Seam Preservation

Given a trained model of width $D_{\text{old}} = H_{\text{old}} \cdot d_h$ and target width $D_{\text{new}} = H_{\text{new}} \cdot d_h$ (holding $d_h$ fixed so `QH-RoPE` axes and Triton register shapes remain invariant), define exact function-preserving embedding into the wider space by zero-padding newly added channels $x[D_{\text{old}}:] = \mathbf{0}$:

1. **Embeddings:** Copy `embed[:, :4*D_old]` verbatim; initialize `embed[:, 4*D_old:] = 0`.
2. **`QRMSNorm` Gain Compensation (Exact Proof):**
   For $x$ zero-padded on $[D_{\text{old}}:]$, the squared norm sum $\sum_{d}\|x_d\|^2$ is unchanged, while the RMS denominator increases from $4 D_{\text{old}}$ to $4 D_{\text{new}}$. Therefore:
   $$\text{RMS}_{\text{new}}(x) = \sqrt{\frac{D_{\text{old}}}{D_{\text{new}}}}\,\text{RMS}_{\text{old}}(x) \implies \frac{x_d}{\text{RMS}_{\text{new}}(x)} = \sqrt{\frac{D_{\text{new}}}{D_{\text{old}}}}\,\frac{x_d}{\text{RMS}_{\text{old}}(x)}$$
   Multiplying existing gains by the exact reciprocal cancels this factor identically:
   $$g^{\text{new}}_{:D_{\text{old}}} = \sqrt{\frac{D_{\text{old}}}{D_{\text{new}}}}\,g^{\text{old}}$$
3. **Volatility Scaling Compensation:**
   Because $\sigma_t^2 = \frac{1}{4D}\sum_d \|\Delta \bar{x}_{t,d}\|^2$ also divides by $4D$, zero-padded new channels scale $\sigma_t^2$ by $D_{\text{old}} / D_{\text{new}}$. Multiplying existing heads' Avellaneda–Stoikov sensitivities by the reciprocal restores exact dynamic spreads:
   $$\kappa^{\text{new}}_{:H_{\text{old}}} = \frac{D_{\text{new}}}{D_{\text{old}}}\,\kappa^{\text{old}}, \qquad \eta^{\text{new}}_{:H_{\text{old}}} = \frac{D_{\text{new}}}{D_{\text{old}}}\,\eta^{\text{old}}$$
4. **Zero-Seam Output Projections (`w_out`, `w_down`):**
   - Existing input projections (`w_bid`, `w_ask`, `w_val`, `w_gate`, `w_up`) are copied into the top-left block; newly added output rows receive fresh isotropic quaternion initialization to break symmetry immediately.
   - Output projections zero both new-head input columns (`weight[:old_out, old_in:] = 0`) and new output rows (`weight[old_out:] = 0`). Thus at stitch step 0, newly added heads and FFN channels contribute **exact `0.0`** to the residual stream, while $\partial \mathcal{L} / \partial W_{\text{out,new}} \neq 0$ flows immediately on the very first backward pass.

### 6.2 Why There Is No `int32` Overflow

QuatBook weights are **not `int32`** — they are stored as **`fp32` master weights** (IEEE-754 single precision, range $\pm 3.4 \times 10^{38}$) and computed under **`bf16` AMP** (same dynamic range as `fp32`, $\pm 3.4 \times 10^{38}$, unlike `fp16` which overflows at $65{,}504$). Because `QRMSNorm`, `Q-DeltaLOB` spectral contraction ($\le \gamma_t < 1$), and `sqrt(old_D / new_D)` gain compensation keep activations strictly $O(1)$ across every stitch boundary, values stay dozens of orders of magnitude away from overflow.

### 6.3 How to Verify a Stitch Actually Worked

Four deterministic checks confirm a valid stitch:
1. **Exact Parameter Jump:** Verify `sum(p.numel())` matches the analytical formula for `(new_d_quat, new_n_heads, new_n_kv_heads)`.
2. **Seam Continuity Test:** Compare logits before and after `stitch_grow_width()` on identical tokens (`test_stitching.py` verifies `max |diff| = 2.90e-05` in `fp32` across `32 -> 64 -> 96`, an `8.2x` expansion; in `bf16` live eval, rounding produces tiny deltas such as `+0.16 PPL` on a `+99.4M`-param stitch).
3. **Immediate Gradient Flow into New Capacity:** Run one backward pass and assert `p.grad is not None`, `isfinite(p.grad).all()`, and non-zero gradient norms on the newly added columns/rows.
4. **Equal-Token Quality Comparison:** Confirm the stitched model matches or beats an equal-token **from-scratch** model of the final width (on WikiText-2 BPE-8k, `QuatBook-Stitched` hit **`135.0 PPL`** vs `143.1 PPL` from scratch).

### 6.4 Production Training Loop for Stitched Growth

1. Train Stage $k$ at width $D_k$.
2. Drop the old `AdamW` optimizer and call `gc.collect(); torch.cuda.empty_cache()` (existing moment buffers have shape $D_k$ and cannot be reused for $D_{k+1}$).
3. Call `model = stitch_grow_width(model, D_{k+1}, H_{k+1}, H_{kv,k+1})`.
4. Assert seam continuity (`eval_val` delta near zero).
5. Instantiate a fresh `AdamW` optimizer with a **lower learning rate** (healing LR $\approx 0.5\times\text{–}0.6\times$ of previous stage) and run a short warmup + healing pass so new channels integrate smoothly into the residual stream.

---

## 7. Hallucination Resistance: Entropy-Augmented Risk Engine & Calibration Loss

Implemented in `quatbook/model.py`.

The Risk Head maps internal epistemic book signals and detached aleatoric output uncertainty to execution confidence $c_t \in [0.01, 0.99]$:
$$c_t = 0.01 + 0.98\,\sigma\!\left(\text{MLP}_{\text{risk}}\!\big([\boldsymbol{\mu}^{\text{tot}}_t,\; \boldsymbol{\mu}^{\text{glob}}_t,\; \log(1 + \bar{Z}_t),\; \bar{r}_t,\; H(p_t)/\ln|V|,\; \max p_t,\; f_{\text{sem}}(\bar{x}^{(L)}_t)]\big)\right)$$

Training minimizes the **anti-collapse hybrid objective** (with `fp32` autocast-guarded BCE calibration):
$$\mathcal{L} = \alpha_{\text{ce}}\,\mathcal{L}_{\text{CE}} + (1 - \alpha_{\text{ce}})\,\underbrace{\left[-\log\!\left(c_t p_\theta(y^*) + \frac{1 - c_t}{o}\right)\right]}_{\text{Deep Gambler Selective Risk Loss}} + \lambda_{\text{cal}}\,\underbrace{\text{BCE}\!\big(c_t,\; \mathbf{1}[\arg\max p_\theta = y^*]\big)}_{\text{fp32 Calibration Loss}}$$

- **`alpha_ce * L_CE`** prevents step-0 abstention collapse when $p_\theta \approx 1/|V| \ll 1/o$.
- **Deep Gambler Loss** aligns the optimal abstention boundary to $p_\theta(y^*) = 1/o$.
- **BCE Calibration Loss** prevents binary `0/1` step saturation on open-ended BPE text (cutting WikiText-2 ECE from `0.1760 -> 0.0539` and raising AUROC from `0.6582 -> 0.8309`).

---

## 8. Multi-Epoch Clipped GRPO RLVR with Honesty Rewards

Implemented in `benchmarks/bench_rlvr.py`.

For each prompt $x$, sample a group of $G$ rollouts $\{y_1, \dots, y_G\}$ from the frozen old policy $\pi_{\text{old}}$, score with a deterministic verifiable checker $r_i$ (e.g., correct answer `+1.0 + 0.2*c_t`, safe `<|abstain|>` on trap `+0.8`, unnecessary abstain `-0.5`, high-confidence wrong guess `-0.2 - 1.8*c_t`), and compute critic-free group-relative advantages:
$$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \varepsilon}$$

Reuse the rollout batch for $K$ inner epochs (`grpo_epochs = 3`, `clip_eps = 0.2`) under the clipped objective with KL anchor to frozen SFT reference $\pi_{\text{ref}}$:
$$\mathcal{L}_{\text{GRPO}} = -\frac{1}{G}\sum_{i=1}^{G}\min\!\Big(\rho_i A_i,\;\; \text{clip}(\rho_i,\, 1 - \epsilon,\, 1 + \epsilon)\,A_i\Big) + \beta_{\text{KL}}\,D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) + 0.5\,\text{BCE}(c_t, \bar{y}_{\text{ok}})$$
where $\rho_i = \pi_\theta(y_i \mid x) / \pi_{\text{old}}(y_i \mid x)$.

---

## 9. Risk-Gated Long-Horizon Agent Harness & 3-Way Serving Router

- **`quatbook/agent.py`:** `SkillRegistry` (progressive disclosure: 1-line summaries at turn 0, full instructions injected on demand via `load_skill`), `ToolRegistry` (sandboxed `read_file` blocking path traversal + extensible web/Python hooks), dual triggers (`<|tool_call|>` JSON or thin-book `c_t < c_low` override), and exact `snapshot()` / `rollback()`.
- **`quatbook/data.py`:** `build_agentic_labels()` masks `-100` across `<|tool_result|>...<|/tool_result|>` spans so SFT teaches tool calling and reasoning without memorizing external outputs.
- **`quatbook/stoikov_bridge.py` & `serve.py`:** OpenAI-compatible 3-way router (`QuatBook -> StoikovKV -> PolyStrata/Strata`) escalating automatically when `c_t < c_min` (with seamless failover and Prometheus `/metrics` export for StoikovKV's Grafana stack).

---

## 10. Precision Hygiene, Serialization & Empirical Ledger

- **Precision:** Master weights and `.safetensors` files are **`fp32`** (`float32`, zero quantization). Forward/backward matmuls run in **`bf16` AMP**. Order Book state `(S_t, Z_t)`, Triton kernels, and BCE calibration remain in **`fp32`**.
- **Serialization:** Zero-pickle `.safetensors` bundles (`model.safetensors` + `config.json` + `tokenizer.json`) handle weight-tied `embed`/`lm_head` without duplicating disk bytes (`0.0` bit-exact reload diff).
- **Consolidated Numbers:** See [`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](./benchmarks/01_BENCHMARK_NUMBERS.md) and [`docs/benchmarks/02_BENCHMARK_THEORY_AND_INTERPRETATION.md`](./benchmarks/02_BENCHMARK_THEORY_AND_INTERPRETATION.md).

---

## 11. Known Limitations, Training-Scale Caveats & Production Scaling Blueprint

All empirical runs in this repository were executed on a single **8 GB RTX 4060 Laptop GPU** to validate architecture, mathematical invariants, Triton kernels, stitching stability, and post-training mechanics. Users evaluating the shipped checkpoints should account for the following data and compute limits:

| Artifact / Run | Observed Behavior | Root Cause (Data / Compute) | Production Fix |
| :--- | :--- | :--- | :--- |
| `checkpoints/quatbook_bpe4k` (`1.19M`) | Emits Shakespearean subwords on physics/code/philosophy (`mean_c_t = 0.0106 - 0.0109`) | Trained `100` steps (`~200k` toks) on `1.1 MB` TinyShakespeare | Multi-domain web/code/math corpus (FineWeb-Edu + code) |
| `bench_param_max_100x.py` (`388.2M`) | `Val PPL = 1,008.5` (down from `8,192` random) | `2 - 25` steps/stage (`~35k` toks total) — VRAM/seam stress test only | `7.8B` toks (Chinchilla) to `39B - 116B` toks (overtrained) on `1x - 8x H100` |
| `train_instruct_scaled.py` (`9.53M`) | Coherent in-domain answers; overfit `c_t = 0.9890` on OOD Bitcoin-2039 (`mu_t` still highest at `0.1116`) | Only `12` SFT examples, zero `<|abstain|>` / negative refusal examples | `50k - 1M` diverse SFT traces + explicit refusal/tool data + Stage 3 RLVR |
| Short-`N` throughput (`N = 256`) | `18.7k tok/s` vs `140k tok/s` SDPA | First-gen Triton kernels lack `tl.dot` Tensor-Core chunk tiling | Tensor-Core `tl.dot` Chunkwise WY Triton kernel |
