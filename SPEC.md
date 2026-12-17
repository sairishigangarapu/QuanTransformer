# QuatBook Transformer — Mathematical Specification

> **Working Concept:** A general-purpose, linear-time Transformer architecture unifying **Quaternion Algebra ($\mathbb{H}$)** with **High-Frequency Trading (HFT) Limit Order Book (LOB) Microstructure** to address two core limitations of standard Transformers: **$O(N^2)$ quadratic attention** and **architectural hallucination drivers** (forced softmax normalization, norm inflation, and lack of epistemic abstention).

---

## 1. Algebraic Substrate: Quaternions ($\mathbb{H}$)

### 1.1 Representation & Isomorphism
Every token hidden state is a vector of $D$ quaternions:
$$x_t \in \mathbb{H}^D \cong \mathbb{R}^{D \times 4}$$
Each quaternion channel $q \in \mathbb{H}$ is written in scalar–vector form $q = (q_r, \mathbf{q}_v)$ where $q_r \in \mathbb{R}$ is the **real (scalar) part** and $\mathbf{q}_v = (q_i, q_j, q_k) \in \mathbb{R}^3$ is the **pure imaginary (3D vector) part**.

- **Conjugate:** $q^* = (q_r, -\mathbf{q}_v)$
- **Modulus (Norm):** $\|q\| = \sqrt{q_r^2 + \|\mathbf{q}_v\|_2^2} = \sqrt{q \otimes q^*}$
- **Inverse:** $q^{-1} = q^* / \|q\|^2$ (for unit quaternions $\|u\| = 1$, $u^{-1} = u^*$)

### 1.2 Hamilton Product & Hermitian Inner Product
For $p = (p_r, \mathbf{p}_v)$ and $q = (q_r, \mathbf{q}_v)$:
$$p \otimes q = \big(p_r q_r - \mathbf{p}_v \cdot \mathbf{q}_v,\;\; p_r \mathbf{q}_v + q_r \mathbf{p}_v + \mathbf{p}_v \times \mathbf{q}_v\big)$$
Because of the cross product $\mathbf{p}_v \times \mathbf{q}_v$, multiplication is **associative** but **non-commutative** ($p \otimes q \neq q \otimes p$).

For vectors $p, q \in \mathbb{H}^d$, the **Quaternion Hermitian Inner Product** is:
$$\langle p, q \rangle_{\mathbb{H}} = \sum_{c=1}^{d} p_c \otimes q_c^* \in \mathbb{H}$$
which cleanly decomposes into two orthogonal signals:
1. **Symmetric Alignment (Real Part):**
   $$\text{Re}\langle p, q \rangle_{\mathbb{H}} = \sum_{c=1}^{d} \big(p_{c,r} q_{c,r} + \mathbf{p}_{c,v} \cdot \mathbf{q}_{c,v}\big) \in \mathbb{R}$$
   Satisfies $\text{Re}\langle p, q \rangle_{\mathbb{H}} = \text{Re}\langle q, p \rangle_{\mathbb{H}}$.
2. **Skew-Symmetric Directional Torque (Imaginary Part):**
   $$\text{Im}\langle p, q \rangle_{\mathbb{H}} = \sum_{c=1}^{d} \big(q_{c,r}\mathbf{p}_{c,v} - p_{c,r}\mathbf{q}_{c,v} - \mathbf{p}_{c,v} \times \mathbf{q}_{c,v}\big) \in \mathbb{R}^3$$
   Satisfies $\text{Im}\langle q, p \rangle_{\mathbb{H}} = -\text{Im}\langle p, q \rangle_{\mathbb{H}}$.

### 1.3 Unit-Versor Sandwich Rotation & Singularity-Free Exponential Map
Given any unit quaternion (versor) $u \in \mathbb{S}^3$ ($\|u\| = 1$), the **sandwich rotation** on $v = (v_r, \mathbf{v}_v) \in \mathbb{H}$ is:
$$\mathcal{R}_u(v) = u \otimes v \otimes u^*$$

**Proposition 1 (Isometry & Scalar Invariance):**
1. $\|\mathcal{R}_u(v)\| = \|u\|\,\|v\|\,\|u^*\| = \|v\|$ (exact $L_2$ norm preservation).
2. $(\mathcal{R}_u(v))_r = v_r$ (the real scalar component is algebraically invariant under rotation, while $\mathbf{v}_v$ undergoes a 3D $SO(3)$ rotation).
3. Composition law: $\mathcal{R}_{u_2}(\mathcal{R}_{u_1}(v)) = \mathcal{R}_{u_2 \otimes u_1}(v)$.

To map any unbounded 3D torque vector $\boldsymbol{\omega} \in \mathbb{R}^3$ smoothly to a unit versor $u(\boldsymbol{\omega}) \in \mathbb{S}^3$ with **zero division-by-zero and finite autograd gradients at $\boldsymbol{\omega} = \mathbf{0}$**, we use the **Quaternion Exponential Map** parameterized in $s = \|\boldsymbol{\omega}\|_2^2$:
$$u(\boldsymbol{\omega}) = \exp\!\left(0, \frac{\boldsymbol{\omega}}{2}\right) = \left(\cos\frac{\sqrt{s}}{2},\;\; \text{sinc}\!\left(\frac{\sqrt{s}}{2}\right)\frac{\boldsymbol{\omega}}{2}\right), \qquad \text{sinc}(z) = \frac{\sin z}{z}$$
For $s < 10^{-8}$, evaluate both terms purely as polynomials in $s$ (never calling $\sqrt{0}$ on the active autograd path, guarding `safe_s = where(s < 1e-8, 1, s)` before `sqrt`):
$$\cos\frac{\sqrt{s}}{2} \approx 1 - \frac{s}{8} + \frac{s^2}{384}, \qquad \text{sinc}\!\left(\frac{\sqrt{s}}{2}\right) \approx 1 - \frac{s}{24} + \frac{s^2}{1920}$$
This map is $C^\infty$-smooth forward and backward everywhere, satisfies $\|u(\boldsymbol{\omega})\| = 1$ identically, and maps $\mathbf{0} \mapsto (1, \mathbf{0})$ (identity rotation).

---

## 2. Core Building Blocks

### 2.1 Quaternion Linear Layer (`QLinear`) & Initialization
A `QLinear` layer maps $x \in \mathbb{H}^{D_{\text{in}}} \to y \in \mathbb{H}^{D_{\text{out}}}$ with weight $W \in \mathbb{H}^{D_{\text{out}} \times D_{\text{in}}}$ and bias $b \in \mathbb{H}^{D_{\text{out}}}$:
$$y_o = \sum_{d=1}^{D_{\text{in}}} W_{o,d} \otimes x_d + b_o$$
- **Parameter efficiency:** $4 D_{\text{out}} D_{\text{in}}$ real parameters vs. $16 D_{\text{out}} D_{\text{in}}$ for a dense real layer $\mathbb{R}^{4D_{\text{in}}} \to \mathbb{R}^{4D_{\text{out}}}$ (**4× reduction**).
- **Variance-preserving isotropic initialization:** Sample each entry $W_{o,d} = \rho_{o,d}\,\hat{u}_{o,d}$ where $\hat{u}_{o,d} \sim \text{Uniform}(\mathbb{S}^3)$ and $\mathbb{E}[\rho_{o,d}^2] = \frac{1}{D_{\text{in}}}$ (or $\frac{2}{D_{\text{in}} + D_{\text{out}}}$ for Glorot). Because each output component sums $4 D_{\text{in}}$ terms with $\text{Var}(W_{o,d,c}) = \frac{1}{4 D_{\text{in}}}$, we obtain exact variance preservation: $\text{Var}(y_{o,c}) = \text{Var}(x_{d,c})$.

### 2.2 Rotation-Invariant Quaternion RMSNorm (`Q-RMSNorm`)
Component-wise normalization shears quaternion geometry. Instead, we normalize by the **quaternion modulus** scaled over all $4D$ real scalars so each real component has **exact unit variance $1$**:
$$\text{RMS}_{\mathbb{H}}(x) = \sqrt{\frac{1}{4D}\sum_{d=1}^{D} \|x_d\|^2 + \varepsilon}, \qquad \text{Q-RMSNorm}(x)_d = g_d \cdot \frac{x_d}{\text{RMS}_{\mathbb{H}}(x)}$$
where $g_d \in \mathbb{R}$ is a learned real gain per quaternion channel (initialized to $1$). Because $\|x_d\|$ is invariant under $\mathcal{R}_u$, `Q-RMSNorm` is strictly **$\mathbb{S}^3$-rotation invariant**.

### 2.3 Quaternion Rotary Position Encoding (`QH-RoPE`)
Each quaternion channel $d \in \{1, \dots, d_h\}$ is assigned a unit rotation axis $\hat{\mathbf{n}}_d \in \mathbb{S}^2$ and geometric frequency $\omega_d = \Theta^{-d/d_h}$ (e.g., $\Theta = 10^4$ or $5\times 10^5$). For position (or continuous timestamp) $t$:
$$r_d(t) = \exp\!\left(0, \frac{t\,\omega_d}{2}\hat{\mathbf{n}}_d\right), \qquad \text{QH-RoPE}(x_t)_d = \mathcal{R}_{r_d(t)}(x_{t,d})$$

**Proposition 2 (Exact Relative-Position Invariance):**
Since $r_d(s)^* \otimes r_d(t) = r_d(t - s)$ along the fixed axis $\hat{\mathbf{n}}_d$ and $\text{Re}(a \otimes b) = \text{Re}(b \otimes a)$ (cyclic invariance of the scalar part):
$$\text{Re}\!\left(\mathcal{R}_{r_d(t)}(b_d) \otimes \mathcal{R}_{r_d(s)}(a_d)^*\right) = \text{Re}\!\left(\mathcal{R}_{r_d(t-s)}(b_d) \otimes a_d^*\right)$$
Thus local matching depends **strictly on relative offset $t - s$**, while the real confidence component $x_{t,d,r}$ remains untouched by positional rotation.

---

## 3. Solving $O(N^2)$ Attention: Two-Tier Quaternion Delta-Rule Order Book (`Q-DeltaLOB`)

Rather than $O(N^2)$ all-to-all token matching, each attention head ($h \in \{1, \dots, H\}$, head dimension $d_h = D/H$) runs a **two-tier matching engine**:
1. **Tier 1 — Global Quaternion Cancel-and-Replace Order Book (`Q-DeltaLOB`, $O(N d_h^2)$):** A continuous associative order book $S_t \in \mathbb{H}^{d_h \times d_h}$ updated via HFT cancel-and-replace (Delta Rule), providing constant $O(d_h^2)$ decode memory and up to $4 d_h$ collision-free orthogonal key-value associations per head.
2. **Tier 2 — Local Top-of-Book Window ($O(N W d_h)$):** Exact causal quaternion matching over the most recent $W$ tokens (e.g., $W = 32$) for sharp local syntax and induction.

### 3.1 Projections (Order Generation)
From normalized input $\bar{x}_t = \text{Q-RMSNorm}(x_t)$, each head projects via `QLinear`:
- **Bid (Query):** $b_t = W_b \otimes \bar{x}_t \in \mathbb{H}^{d_h}$, unit-normalized $\hat{b}_t = b_t / (\|b_t\|_2 + \varepsilon)$ for book sweeps.
- **Ask (Key):** $a_t = W_a \otimes \bar{x}_t \in \mathbb{H}^{d_h}$, unit-normalized $\hat{a}_t = a_t / (\|a_t\|_2 + \varepsilon)$ for order placement.
- **Liquidity (Value):** $v_t = W_v \otimes \bar{x}_t \in \mathbb{H}^{d_h}$.
- **Hawkes Cancellation Decay & Maker Write Rate:** $\gamma_t = \sigma(w_\gamma^\top \text{vec}(\bar{x}_t) + c_\gamma) \in (0, 1)$, $\beta^{\text{w}}_t = \sigma(w_\beta^\top \text{vec}(\bar{x}_t) + c_\beta) \in (0, 1)$.
- **Local Volatility (Scale-Invariant & Causal):** $\sigma_t^2 = \frac{1}{4D}\sum_{d=1}^D \|\bar{x}_{t,d} - \bar{x}_{t-1,d}\|^2 \in [0, 4]$ (with $\bar{x}_0 = \bar{x}_1$).
- **Avellaneda-Stoikov Dynamic Bid Spread:**
  $$\tau^{\text{bid}}_t = \tau^{(0),\text{bid}}_t + \kappa^{\text{bid}}\,\sigma_t^2 + \eta^{\text{bid}}\,\sigma_t^2 \log(1 + Z_{t-1})$$

### 3.2 Tier 1: Global Quaternion Cancel-and-Replace Book (`Q-DeltaLOB`)
At step $t$, the resting order book consists of:
- **Associative Liquidity Matrix:** $S_t \in \mathbb{H}^{d_h \times d_h}$ (initialized $S_0 = \mathbf{0}$, stored in `float32`)
- **Cumulative Book Depth:** $Z_t \in \mathbb{R}_{\ge 0}$ (initialized $Z_0 = 0$)

**Step A — Strictly Causal Sweep (Read from $S_{t-1}$):**
$$(y^{\text{raw}}_t)_i = (S_{t-1} \otimes \hat{b}_t)_i = \sum_{j=1}^{d_h} S_{t-1, i, j} \otimes \hat{b}_{t, j}$$
- **Exact Orthogonal Recall:** If $S$ stores $v_s \otimes \hat{a}_s^*$ and $\hat{b}_t = \hat{a}_s$, then $S \otimes \hat{b}_t = v_s \otimes \|\hat{a}_s\|_2^2 = v_s$ exactly.
- **Native Thin-Book Signal on Unseen Keys:** If $\hat{b}_t$ is orthogonal to all posted keys $\hat{a}_s$, then $y^{\text{raw}}_t = \mathbf{0}$, naturally driving retrieved liquidity depth $L_t = \|y^{\text{raw}}_t\|_2 / \sqrt{4 d_h} \to 0$.

**Step B — HFT Cancel-and-Replace Update (Write to $S_t$):**
Compute the stale resting quote at price $\hat{a}_t$, $v^{\text{old}}_t = S_{t-1} \otimes \hat{a}_t$, and replace it via the quaternion Delta Rule:
$$S_t = \gamma_t\,S_{t-1} + \beta^{\text{w}}_t\,\big(v_t - \gamma_t\,v^{\text{old}}_t\big) \otimes \hat{a}_t^*, \qquad Z_t = \gamma_t\,Z_{t-1} + \beta^{\text{w}}_t$$

**Proposition 3 (Spectral Contraction & Chunkwise Parallelism):**
Rewriting the transition as $S_t = \gamma_t S_{t-1}\,(I - \beta^{\text{w}}_t \hat{a}_t \hat{a}_t^*) + \beta^{\text{w}}_t v_t \hat{a}_t^*$: since $\|\hat{a}_t\|_2 = 1$ and $\beta^{\text{w}}_t \in (0, 1)$, the Householder-like factor $(I - \beta^{\text{w}}_t \hat{a}_t \hat{a}_t^*)$ has eigenvalues $\{1, 1 - \beta^{\text{w}}_t\} \subset (0, 1]$, so the spectral norm of the transition operator is strictly $\le \gamma_t < 1$ (**unconditional stability as $N \to \infty$**). Furthermore, the recurrence admits standard WY-representation chunkwise parallelization in $O(N d_h^2)$ work.

### 3.3 Tier 2: Local Top-of-Book Window
For causal window $j \in \mathcal{W}(t) = \{\max(1, t - W + 1), \dots, t\}$, apply `QH-RoPE` ($\tilde{b}_t = \text{QH-RoPE}(b_t)$, $\tilde{a}_j = \text{QH-RoPE}(a_j)$) and compute spread-gated local fills (dividing by $\sqrt{4 d_h}$ for exact unit variance $1$):
$$e_{t,j} = \text{ReLU}_\beta\!\left(\frac{\text{Re}\langle \tilde{b}_t, \tilde{a}_j \rangle_{\mathbb{H}}}{\sqrt{4 d_h}} - \tau^{\text{loc}}_t\right)$$

### 3.4 Unified Clearinghouse (Spread-Gated No-Fill Execution)
Global fill score is driven by the retrieved liquidity depth $L_t = \|y^{\text{raw}}_t\|_2 / \sqrt{4 d_h}$ scaled by learned head gain $g_{\text{glob}}$:
$$s^{\text{glob}}_t = \text{ReLU}_\beta\!\left(g_{\text{glob}}\,L_t - \tau^{\text{bid}}_t\right)$$
Both tiers clear against a shared **No-Fill / Cash Reserve** $\epsilon_0 > 0$:
$$\Sigma_t = \epsilon_0 + \sum_{j \in \mathcal{W}(t)} e_{t,j} + s^{\text{glob}}_t$$
$$\alpha^{\text{loc}}_{t,j} = \frac{e_{t,j}}{\Sigma_t}, \qquad \alpha^{\text{glob}}_t = \frac{s^{\text{glob}}_t}{\Sigma_t}, \qquad \mu_t = \frac{\epsilon_0}{\Sigma_t}, \qquad \mu^{\text{glob}}_t = \frac{\epsilon_0}{\epsilon_0 + s^{\text{glob}}_t}$$
Notice that $\sum_j \alpha^{\text{loc}}_{t,j} + \alpha^{\text{glob}}_t + \mu_t = 1$ identically.

With the **position-invariant local torque** $\boldsymbol{\omega}^{\text{loc}}_{t,j} = \text{Im}\langle b_t, a_j \rangle_{\mathbb{H}} / \sqrt{4 d_h}$ forming unit versors $\hat{u}^{\text{loc}}_{t,j} = u(\boldsymbol{\omega}^{\text{loc}}_{t,j})$, the cleared head output is:
$$y_t = \sum_{j \in \mathcal{W}(t)} \alpha^{\text{loc}}_{t,j}\,\mathcal{R}_{\hat{u}^{\text{loc}}_{t,j}}(v_j) \;+\; \alpha^{\text{glob}}_t\,y^{\text{raw}}_t$$

---

## 4. Full QuatBook Transformer Block & Tensor Shapes

### 4.1 Quaternion Feed-Forward Block (`Q-SwiGLU`)
To preserve quaternion geometry in the FFN without shearing 3D orientations or wasting FLOPs on unused imaginary gate components, we compute only the scalar real part of the gate projection ($1/4$ the FLOPs of a full `QLinear`, while still using all 4 components of $W_g$):
$$g_r = \text{Re}(W_g \otimes \bar{x}_t) = W_{g,r}\bar{x}_r - W_{g,i}\bar{x}_i - W_{g,j}\bar{x}_j - W_{g,k}\bar{x}_k \in \mathbb{R}^{D_{\text{ffn}}}, \qquad u = W_u \otimes \bar{x}_t \in \mathbb{H}^{D_{\text{ffn}}}$$
$$\text{Q-SwiGLU}(\bar{x}_t) = W_{\text{down}} \otimes \Big(\text{SiLU}(g_r) \odot u\Big)$$
where $\text{SiLU}(g_{d,r}) \in \mathbb{R}$ multiplies all 4 components of $u_d$ uniformly.

### 4.2 Complete Pre-Norm Layer ($l = 1, \dots, L$)
With depth-scaled residual factor $\rho_L = 1 / \sqrt{2L}$ on output projections (`W_O`, `W_down`):
$$h^{(l)}_t = x^{(l-1)}_t + W^{(l)}_O \otimes \text{Concat}_{h=1}^{H}\!\left(y^{(l,h)}_t\right)$$
$$x^{(l)}_t = h^{(l)}_t + \text{Q-SwiGLU}^{(l)}\!\left(\text{Q-RMSNorm}\big(h^{(l)}_t\big)\right)$$
After layer $L$, final logits are $z_t = W_{\text{vocab}}\,\text{vec}\big(\text{Q-RMSNorm}(x^{(L)}_t)\big) \in \mathbb{R}^{|V|}$.

### 4.3 Canonical Tensor Shapes (Batch $B$, Seq $N$, Quat Dim $D = H \cdot d_h$)

| Tensor | Shape | Notes |
| :--- | :--- | :--- |
| Hidden state $x$ | `(B, N, D, 4)` | $D$ quaternions ($4D$ real scalars) |
| Bid / Ask / Liquidity $b, a, v$ | `(B, H, N, d_h, 4)` | Multi-head quaternion projections |
| Global Book $S_t, Z_t$ | `(B, H, d_h, d_h, 4)`, `(B, H)` | Kept in `float32`; $O(1)$ decode state |
| Unfilled ratio $\mu_t^{(l)}$ | `(B, H, N)` | Averaged over $H$ for Risk Head |
| Execution confidence $c_t$ | `(B, N)` | Output of Risk Engine $\in (0, 1)$ |

---

## 5. Mathematical Guarantees Against Hallucination Drivers

Architecture alone cannot remove label noise in training corpora, **but it can eliminate the three structural mechanisms by which standard Transformers manufacture overconfident hallucinations:**

### Theorem 1 (Zero-Evidence Null Output — Eliminating Forced Softmax)
If no local token $j \in \mathcal{W}(t)$ and no global price level $m \in \{1,\dots,M\}$ clears the bid-ask spread ($\text{Re}\langle \cdot, \cdot \rangle / \sqrt{4d_h} \le \tau$), then under hard ReLU ($\beta \to \infty$):
$$e_{t,j} = 0\;\forall j, \quad s_{t,m} = 0\;\forall m \implies \mu_t = 1 \quad\text{and}\quad y_t = \mathbf{0}$$
Unlike softmax (which forces $\sum_j \alpha_{t,j} = 1$ even when all keys are irrelevant), Q-LOB refuses to fabricate a blend of unrelated context and emits an explicit **thin-book uncertainty signal** $\mu_t = 1$.

### Theorem 2 (Unconditional State & Output Norm Bound — Eliminating Attention Sinks & Drift)
Let $V_{\max} = \max_{1 \le s \le t} \|v_s\|_2$. Then for all $t \ge 1$ and all slots $m$:
$$\frac{\|B_{t,m}\|_2}{Z_{t,m} + \varepsilon} \le V_{\max} \qquad\text{and}\qquad \|y_t\|_2 \le (1 - \mu_t)\,V_{\max}$$

**Proof (by induction on $t$):**
- *Base case ($t = 0$):* $B_{0,m} = \mathbf{0}, Z_{0,m} = 0$, so $\|B_{0,m}\|_2 \le Z_{0,m} V_{\max}$ holds trivially.
- *Inductive step:* Assume $\|B_{t-1,m}\|_2 \le Z_{t-1,m} V_{\max}$. By the triangle inequality and Proposition 1 ($\|\mathcal{R}_{u_m}(B)\| = \|B\|$), since $\gamma_{t,m}, w_{t,m} \ge 0$:
  $$\|B_{t,m}\|_2 \le \gamma_{t,m}\|B_{t-1,m}\|_2 + w_{t,m}\|v_t\|_2 \le (\gamma_{t,m} Z_{t-1,m} + w_{t,m}) V_{\max} = Z_{t,m} V_{\max}$$
  Dividing by $Z_{t,m} + \varepsilon > Z_{t,m}$ gives $\|B_{t,m}\|_2 / (Z_{t,m} + \varepsilon) \le V_{\max}$.
- *Output bound:* Applying the triangle inequality and Proposition 1 to $y_t$:
  $$\|y_t\|_2 \le \left(\sum_{j} \alpha^{\text{loc}}_{t,j} + \sum_{m} \alpha^{\text{glob}}_{t,m}\right) V_{\max} = (1 - \mu_t)\,V_{\max} \qquad \blacksquare$$

This holds for **arbitrarily long sequences ($N \to \infty$)**, preventing recurrent state explosion and depth-driven attention sinks.

### 5.3 The HFT Risk Engine: Selective Prediction / Abstention Objective
To incentivize the model to widen its spreads $\tau$ rather than guess when evidence is absent, we attach a lightweight **Risk Head** driven by both total and global-only unfilled ratios $(\boldsymbol{\mu}_t, \boldsymbol{\mu}^{\text{glob}}_t)$, summary book depth $\log(1 + \bar{Z}_t)$, mean real scalar $\bar{r}_t$, and a low-rank semantic bottleneck $f_{\text{sem}}(\bar{x}^{(L)}_t)$:
$$c_t = 0.01 + 0.98\,\sigma\!\left(\text{MLP}_{\text{risk}}\big([\boldsymbol{\mu}_t,\; \boldsymbol{\mu}^{\text{glob}}_t,\; \log(1 + \bar{Z}_t),\; \bar{r}_t,\; f_{\text{sem}}(\bar{x}^{(L)}_t)]\big)\right) \in [0.01, 0.99]$$
where $c_t$ is the **trade-execution confidence** (bounded away from $0$ and $1$ to prevent sigmoid gradient saturation during early training) and $1 - c_t$ is the **abstention / halt probability**.

We train with the **Deep Gambler / Selective Risk Loss**:
$$\mathcal{L}_{\text{risk}}(t) = -\log\!\left(c_t \cdot p_\theta(y_t^* \mid x_{<t}) + \frac{1 - c_t}{o}\right)$$
where $o > 1$ is the **risk-reward odds hyperparameter** (cost of abstaining vs. hallucinating).
- **Optimal decision boundary:** Differentiating with respect to $c_t$ shows that when $p_\theta(y_t^*) > 1/o$, the loss drives $c_t \to 1$ (output confidently); when $p_\theta(y_t^*) < 1/o$, it drives $c_t \to 0$ (abstain/flag uncertainty) instead of incurring an unbounded $-\log p_\theta$ penalty that forces wild guessing.

### 5.4 Total Training Objective & Regularizers (Anti-Collapse Hybrid)
At initialization ($p_\theta \approx 1/|V| \ll 1/o$), pure $\mathcal{L}_{\text{risk}}$ would drive $c_t \to 0$ everywhere and vanish LM gradients. We prevent abstention collapse by pairing $\mathcal{L}_{\text{risk}}$ with a guaranteed cross-entropy floor $\alpha_{\text{ce}} \in (0, 1)$:
$$\mathcal{L}_{\text{total}} = \frac{1}{N}\sum_{t=1}^{N}\Big[\alpha_{\text{ce}}\,\mathcal{L}_{\text{CE}}(t) + (1 - \alpha_{\text{ce}})\,\mathcal{L}_{\text{risk}}(t)\Big] \;+\; \lambda_{\text{div}} \sum_{l, h} \big\|\tilde{P}^{(l,h)} (\tilde{P}^{(l,h)})^\top - I_M\big\|_F^2$$
- **Guaranteed LM Gradient + Exact Abstention Threshold:** $\alpha_{\text{ce}} \mathcal{L}_{\text{CE}}$ ensures non-vanishing language-modeling gradients even if $c_t \approx 0$, while $\mathcal{L}_{\text{risk}}$ retains its exact $p_\theta(y_t^*) = 1/o$ optimal decision boundary for $c_t$ and flows direct supervision into the spreads $\tau_t$ via $\boldsymbol{\mu}_t$.
- **Anchor Diversity ($\lambda_{\text{div}}$):** Computed on flattened unit-norm anchors $\tilde{P}^{(l,h)} \in \mathbb{R}^{M \times 4 d_h}$. When $M \le 4 d_h$, this drives exact orthogonality; when $M > 4 d_h$, it drives a maximally separated Welch equiangular tight frame.
- **Spread Warmup ($\text{ReLU}_\beta$):** Use $\text{ReLU}_\beta(z) = \frac{1}{\beta}\log(1 + e^{\beta z})$ (Softplus) initialized at $\beta = 2$ and annealed to hard $\text{ReLU}$ ($\beta \to \infty$) over warmup, with $\tau^{(0)}$ initialized near $0$, preventing dead spreads early in training.
- **Mixed-Precision Safety:** Keep $B_t, Z_t$, and the associative scan in `float32`; projections and FFN run in `bfloat16`/`float16`.

---

## 6. Complexity Comparison

| Metric | Standard Transformer | QuatBook Transformer |
| :--- | :--- | :--- |
| **Attention Time** | $O(N^2 D)$ | $O\big(N(d_h + W)D\big)$ — **Linear in $N$** |
| **Inference KV Memory** | $O(N D)$ (grows linearly) | $O\big((d_h + W)D\big)$ — **Constant $O(1)$ in $N$** |
| **Linear Layer Params** | $16 D^2$ (for $\mathbb{R}^{4D}$) | $4 D^2$ (**4× fewer via Hamilton sharing**) |
| **Norm / State Stability** | Unbounded residual drift | Strictly bounded: $\|y_t\|_2 \le (1 - \mu_t) V_{\max}$ |
| **Zero-Evidence Behavior** | Forced softmax ($\sum \alpha = 1$) | Exact zero fill ($y_t = \mathbf{0}, \mu_t = 1$) |
