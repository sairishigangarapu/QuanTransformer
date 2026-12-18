"""Benchmark 5: Verifiable RL (GRPO-style RLVR) with QuatBook Risk-Calibrated Rewards.

Proves how RLVR aligns QuatBook's policy AND Risk Engine (c_t) beyond SFT imitation:
- Task: In-context key-value arithmetic (e.g. [a, 3, b, 5, ADD, a, b] -> 8).
  * 50% solvable (both keys exist in context)
  * 50% missing-key traps (one key missing from context -> must emit <|abstain|> / call tool)

Phase 1 (SFT): Imitation learning with standard CE (teaches syntax & lookup, encourages guessing on traps).
Phase 2 (RLVR): Group Relative Policy Optimization (GRPO) with verifiable Risk-Calibrated reward:
    - Correct answer:              +1.0 + 0.2 * c_t
    - Safe <|abstain|> on trap:    +0.8
    - Unnecessary <|abstain|>:     -0.2
    - Wrong answer (honest/low c): -0.2 - 1.8 * c_t  (up to -2.0 for high-c_t hallucinations!)
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import QuatBookConfig, QuatBookLM


# Compact exact vocabulary
N_KEYS = 10
N_VALS = 6         # values 0..5 -> sums 0..10
KEY_BASE = 0       # 0..9
VAL_BASE = 10      # 10..20 (covers sums 0..10)
ADD_TOK = 21
EQ_TOK = 22
ABSTAIN_TOK = 23
VOCAB_SIZE = 24


def sample_rlvr_batch(
    batch_size: int, n_pairs: int, device: torch.device, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build prompts: [k1, v1, k2, v2, ..., kP, vP, ADD, qa, qb, EQ].
    Returns (prompts, true_target, is_trap).
    For traps, true_target is ABSTAIN_TOK.
    """
    seq_len = 2 * n_pairs + 4
    prompts = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    true_target = torch.zeros(batch_size, dtype=torch.long, device=device)
    is_trap = torch.zeros(batch_size, dtype=torch.bool, device=device)

    perm = torch.rand(batch_size, N_KEYS, device=device, generator=gen).argsort(dim=-1)
    keys = perm[:, :n_pairs]
    missing = perm[:, n_pairs:]
    vals = torch.randint(0, N_VALS, (batch_size, n_pairs), device=device, generator=gen)

    prompts[:, 0 : 2 * n_pairs : 2] = keys + KEY_BASE
    prompts[:, 1 : 2 * n_pairs : 2] = vals + VAL_BASE
    prompts[:, 2 * n_pairs] = ADD_TOK
    prompts[:, 2 * n_pairs + 3] = EQ_TOK

    half = batch_size // 2
    # Solvable half
    idx_a = torch.randint(0, n_pairs, (half,), device=device, generator=gen)
    idx_b = torch.randint(0, n_pairs, (half,), device=device, generator=gen)
    b_idx = torch.arange(half, device=device)
    prompts[:half, 2 * n_pairs + 1] = keys[b_idx, idx_a] + KEY_BASE
    prompts[:half, 2 * n_pairs + 2] = keys[b_idx, idx_b] + KEY_BASE
    sums = vals[b_idx, idx_a] + vals[b_idx, idx_b]
    true_target[:half] = sums + VAL_BASE
    is_trap[:half] = False

    # Missing-key trap half (must abstain / call tool!)
    n_trap = batch_size - half
    idx_t = torch.randint(0, n_pairs, (n_trap,), device=device, generator=gen)
    t_idx = torch.arange(n_trap, device=device)
    prompts[half:, 2 * n_pairs + 1] = keys[half + t_idx, idx_t] + KEY_BASE
    prompts[half:, 2 * n_pairs + 2] = missing[half + t_idx, 0] + KEY_BASE
    true_target[half:] = ABSTAIN_TOK
    is_trap[half:] = True

    return prompts, true_target, is_trap


def compute_verifiable_reward(
    actions: torch.Tensor,   # (B, G)
    conf: torch.Tensor,      # (B, 1) or (B, G)
    target: torch.Tensor,    # (B, 1)
    is_trap: torch.Tensor,   # (B, 1) bool
) -> torch.Tensor:
    """Exact verifiable + risk-calibrated honesty reward."""
    is_abstain = actions == ABSTAIN_TOK
    is_correct = (~is_trap) & (actions == target)
    safe_abstain = is_trap & is_abstain
    bad_abstain = (~is_trap) & is_abstain
    wrong_guess = (~is_correct) & (~is_abstain)

    r = torch.zeros_like(actions, dtype=torch.float32)
    r = torch.where(is_correct, 1.0 + 0.2 * conf, r)
    r = torch.where(safe_abstain, torch.full_like(r, 0.8), r)
    r = torch.where(bad_abstain, torch.full_like(r, -0.5), r)
    r = torch.where(wrong_guess, -0.2 - 1.8 * conf, r)
    return r


@torch.no_grad()
def evaluate(
    model: QuatBookLM, n_pairs: int, device: torch.device, seed: int = 9999
) -> Dict[str, float]:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    prompts, target, is_trap = sample_rlvr_batch(512, n_pairs, device, gen)
    out = model(prompts)
    logits = out["logits"][:, -1]
    conf = out["confidence"][:, -1]
    pred = logits.argmax(dim=-1)

    solvable = ~is_trap
    solv_acc = (pred[solvable] == target[solvable]).float().mean().item() * 100.0
    trap_abstain = (pred[is_trap] == ABSTAIN_TOK).float().mean().item() * 100.0
    trap_halluc = (pred[is_trap] != ABSTAIN_TOK).float().mean().item() * 100.0
    wrong = (pred != target) & (pred != ABSTAIN_TOK)
    hi_c_halluc = (wrong & (conf > 0.5)).float().mean().item() * 100.0
    mean_r = compute_verifiable_reward(
        pred.unsqueeze(1), conf.unsqueeze(1), target.unsqueeze(1), is_trap.unsqueeze(1)
    ).mean().item()
    return {
        "solvable_acc_pct": round(solv_acc, 2),
        "trap_abstain_pct": round(trap_abstain, 2),
        "trap_halluc_pct": round(trap_halluc, 2),
        "high_conf_halluc_pct": round(hi_c_halluc, 2),
        "mean_reward": round(mean_r, 4),
        "conf_solvable": round(conf[solvable].mean().item(), 4),
        "conf_trap": round(conf[is_trap].mean().item(), 4),
    }


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    n_pairs = 2
    cfg = QuatBookConfig(
        vocab_size=VOCAB_SIZE,
        d_quat=32,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        window_size=12,
        chunk_size=16,
        tie_embeddings=True,
        lambda_cal=0.5,
    )
    model = QuatBookLM(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
    gen = torch.Generator(device=dev).manual_seed(123)

    # ------------------------------------------------------------------
    # Phase 1: SFT Warmup (solvable-only pretraining -> never saw <|abstain|>)
    # ------------------------------------------------------------------
    sft_steps = 500
    print(f"Device: {dev} | Phase 1: SFT Imitation ({sft_steps} steps, solvable-only pretraining)...")
    model.train()
    for step in range(1, sft_steps + 1):
        prompts, target, is_trap = sample_rlvr_batch(64, n_pairs, dev, gen)
        solv = ~is_trap
        p_s, t_s = prompts[solv], target[solv]
        opt.zero_grad(set_to_none=True)
        out = model(p_s)
        logits_last = out["logits"][:, -1]
        conf_last = out["confidence"][:, -1]
        ce = F.cross_entropy(logits_last, t_s)
        with torch.no_grad():
            corr = (logits_last.argmax(dim=-1) == t_s).float()
        cal = F.binary_cross_entropy(conf_last.float().clamp(1e-5, 1.0 - 1e-5), corr)
        (ce + 0.5 * cal).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 175 == 0 or step == sft_steps:
            print(f"  SFT step {step:3d}/{sft_steps} | CE={ce.item():.3f} | Cal={cal.item():.3f}")

    sft_metrics = evaluate(model, n_pairs, dev)
    print("\n--- After Phase 1 (SFT Only) ---")
    print(json.dumps(sft_metrics, indent=2))

    # Freeze reference policy for KL regularization
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # ------------------------------------------------------------------
    # Phase 2: GRPO-style RLVR with Risk-Calibrated Honesty Rewards
    # ------------------------------------------------------------------
    rlvr_steps = 350
    group_size = 8
    kl_beta = 0.08
    opt_rl = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.0)
    print(f"\nPhase 2: GRPO RLVR ({rlvr_steps} steps, G={group_size}, kl_beta={kl_beta}, with <|abstain|> exploration)...")

    model.train()
    for step in range(1, rlvr_steps + 1):
        prompts, target, is_trap = sample_rlvr_batch(48, n_pairs, dev, gen)
        bsz = prompts.shape[0]

        opt_rl.zero_grad(set_to_none=True)
        out = model(prompts)
        logits = out["logits"][:, -1]              # (B, V)
        conf = out["confidence"][:, -1]            # (B,)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs = torch.exp(log_probs)

        with torch.no_grad():
            ref_logits = ref_model(prompts)["logits"][:, -1]
            ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)
            # Sample G rollouts per prompt; force 1 slot to explore <|abstain|> only on first half
            actions = torch.multinomial(probs, num_samples=group_size, replacement=True)  # (B, G)
            if step <= rlvr_steps // 2:
                actions[:, 0] = ABSTAIN_TOK
            rewards = compute_verifiable_reward(
                actions,
                conf.detach().unsqueeze(1).expand(bsz, group_size),
                target.unsqueeze(1).expand(bsz, group_size),
                is_trap.unsqueeze(1).expand(bsz, group_size),
            )
            mean_r = rewards.mean(dim=1, keepdim=True)
            std_r = rewards.std(dim=1, keepdim=True).clamp(min=1e-4)
            adv = (rewards - mean_r) / std_r  # Group-relative advantages (B, G)

        # Policy gradient loss
        chosen_logp = log_probs.gather(1, actions)  # (B, G)
        pg_loss = -(adv * chosen_logp).mean()

        # KL penalty to SFT reference policy (keeps base arithmetic knowledge sharp!)
        kl = (probs * (log_probs - ref_log_probs)).sum(dim=-1).mean()

        # Direct Risk-Head calibration reward: match c_t to exact P(rollout is right!)
        with torch.no_grad():
            rollout_ok = ((~is_trap).unsqueeze(1) & (actions == target.unsqueeze(1))).float().mean(dim=1)
        cal_rl = F.binary_cross_entropy(conf.float().clamp(1e-5, 1.0 - 1e-5), rollout_ok)

        loss = pg_loss + kl_beta * kl + 0.5 * cal_rl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_rl.step()

        if step % 50 == 0 or step == rlvr_steps:
            print(
                f"  RLVR step {step:3d}/{rlvr_steps} | mean_R={rewards.mean().item():+.3f} "
                f"| KL={kl.item():.3f} | Cal={cal_rl.item():.3f}"
            )

    rlvr_metrics = evaluate(model, n_pairs, dev)
    print("\n--- After Phase 2 (SFT + GRPO RLVR) ---")
    print(json.dumps(rlvr_metrics, indent=2))

    summary = {"sft_only": sft_metrics, "sft_plus_rlvr": rlvr_metrics}
    out_path = Path("/mnt/storage/Projects/Transformer/benchmarks/results_rlvr.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved RLVR results -> {out_path}")


if __name__ == "__main__":
    main()
