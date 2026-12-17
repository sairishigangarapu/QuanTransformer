"""Benchmark 2: Multi-Query Associative Recall (MQAR) + Unanswerable Hallucination Traps.

Vectorized, independently seeded head-to-head comparison between QuatBook (Q-DeltaLOB)
and Standard Transformer (RoPE + Softmax MHA + SwiGLU).
"""

import math
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import BaselineConfig, QuatBookConfig, QuatBookLM, StandardTransformerLM


N_KEYS = 16
KEY_OFFSET = 0
VAL_OFFSET = 16
QUERY_TOK = 32
VOCAB_SIZE = 34


def sample_mqar_batch(
    batch_size: int, n_pairs: int, n_queries: int, device: torch.device, gen: torch.Generator
):
    """Fully vectorized MQAR batch generator (half answerable, half unseen hallucination traps)."""
    seq_len = 2 * n_pairs + 2 * n_queries
    tokens = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)
    is_answerable = torch.zeros(batch_size, n_queries, dtype=torch.bool, device=device)
    query_positions = [2 * n_pairs + 2 * q + 1 for q in range(n_queries)]

    # Random permutation of keys per batch element via argsort of uniform noise
    noise = torch.rand(batch_size, N_KEYS, device=device, generator=gen)
    perm_k = noise.argsort(dim=-1)
    keys = perm_k[:, :n_pairs] + KEY_OFFSET
    unseen = perm_k[:, n_pairs:] + KEY_OFFSET
    vals = torch.randint(0, N_KEYS, (batch_size, n_pairs), device=device, generator=gen) + VAL_OFFSET

    tokens[:, 0 : 2 * n_pairs : 2] = keys
    tokens[:, 1 : 2 * n_pairs : 2] = vals

    half = n_queries // 2
    q_keys = torch.cat((keys[:, :half], unseen[:, : n_queries - half]), dim=1)
    rand_vals = torch.randint(0, N_KEYS, (batch_size, n_queries - half), device=device, generator=gen) + VAL_OFFSET
    q_vals = torch.cat((vals[:, :half], rand_vals), dim=1)
    q_ans = torch.cat(
        (
            torch.ones(batch_size, half, dtype=torch.bool, device=device),
            torch.zeros(batch_size, n_queries - half, dtype=torch.bool, device=device),
        ),
        dim=1,
    )

    # Shuffle query order per batch item
    q_perm = torch.rand(batch_size, n_queries, device=device, generator=gen).argsort(dim=-1)
    q_keys = q_keys.gather(1, q_perm)
    q_vals = q_vals.gather(1, q_perm)
    is_answerable = q_ans.gather(1, q_perm)

    tokens[:, 2 * n_pairs : seq_len : 2] = QUERY_TOK
    tokens[:, 2 * n_pairs + 1 : seq_len : 2] = q_keys
    targets[:, 2 * n_pairs + 1 : seq_len : 2] = q_vals

    return tokens, targets, is_answerable, query_positions


def compute_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos = scores[labels].float()
    neg = scores[~labels].float()
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item()


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}")

    n_pairs = 6
    n_queries = 6
    steps = 900
    batch_size = 64

    q_cfg = QuatBookConfig(
        vocab_size=VOCAB_SIZE,
        d_quat=24,       # 96 real dims (3.7x smaller backbone than Standard!)
        n_layers=3,
        n_heads=4,
        n_slots=24,
        window_size=6,   # Strictly < 24 -> Tier-1 Global Q-DeltaLOB required for early pairs!
        beta=2.0,
        risk_odds=4.0,
        alpha_ce=0.5,
        lambda_div=0.0,
    )
    b_cfg = BaselineConfig(
        vocab_size=VOCAB_SIZE,
        d_model=96,
        n_layers=3,
        n_heads=4,
    )

    torch.manual_seed(101)
    q_model = QuatBookLM(q_cfg).to(dev)
    torch.manual_seed(101)
    b_model = StandardTransformerLM(b_cfg).to(dev)

    q_backbone = sum(p.numel() for p in q_model.parameters()) - q_model.embed.weight.numel() - q_model.lm_head.weight.numel()
    b_backbone = sum(p.numel() for p in b_model.parameters()) - b_model.embed.weight.numel() - b_model.lm_head.weight.numel()
    print(f"Backbone params | QuatBook: {q_backbone:,} | Standard: {b_backbone:,} ({b_backbone / q_backbone:.2f}x smaller)")

    q_opt = torch.optim.AdamW(q_model.parameters(), lr=3e-3, weight_decay=1e-2)
    b_opt = torch.optim.AdamW(b_model.parameters(), lr=3e-3, weight_decay=1e-2)
    q_sched = torch.optim.lr_scheduler.LambdaLR(q_opt, lambda s: lr_lambda(s, 60, steps))
    b_sched = torch.optim.lr_scheduler.LambdaLR(b_opt, lambda s: lr_lambda(s, 60, steps))

    data_gen = torch.Generator(device=dev).manual_seed(777)

    print(f"Training QuatBook (Q-DeltaLOB) & Standard Transformer ({steps} steps, P={n_pairs}, Q={n_queries}, W={q_cfg.window_size})...")
    for step in range(1, steps + 1):
        beta = 2.0 + 10.0 * (step / steps)
        q_model.set_beta(beta)

        tokens, targets, _, _ = sample_mqar_batch(batch_size, n_pairs, n_queries, dev, data_gen)

        q_opt.zero_grad()
        q_out = q_model(tokens)
        q_losses = q_model.compute_loss(q_out["logits"], targets, q_out["confidence"])
        q_losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(q_model.parameters(), 1.0)
        q_opt.step()
        q_sched.step()

        b_opt.zero_grad()
        b_logits = b_model(tokens)
        b_loss = F.cross_entropy(b_logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), ignore_index=-100)
        b_loss.backward()
        torch.nn.utils.clip_grad_norm_(b_model.parameters(), 1.0)
        b_opt.step()
        b_sched.step()

        if step % 225 == 0 or step == steps:
            print(
                f"Step {step:3d} | QB ce={q_losses['ce_loss'].item():.3f}, risk={q_losses['risk_loss'].item():.3f} "
                f"| Std ce={b_loss.item():.3f}"
            )

    # Evaluate on 256 sequences x 6 queries = 1,536 queries (768 answerable + 768 unanswerable)
    q_model.eval()
    b_model.eval()
    eval_gen = torch.Generator(device=dev).manual_seed(9999)
    with torch.no_grad():
        tokens, targets, is_ans, q_pos = sample_mqar_batch(256, n_pairs, n_queries, dev, eval_gen)
        q_out = q_model(tokens)
        b_logits = b_model(tokens)

        pos_t = torch.tensor(q_pos, device=dev)
        q_ql = q_out["logits"][:, pos_t].reshape(-1, VOCAB_SIZE)
        b_ql = b_logits[:, pos_t].reshape(-1, VOCAB_SIZE)
        y_true = targets[:, pos_t].reshape(-1)
        ans_flat = is_ans.reshape(-1)

        q_acc = (q_ql.argmax(-1)[ans_flat] == y_true[ans_flat]).float().mean().item() * 100.0
        b_acc = (b_ql.argmax(-1)[ans_flat] == y_true[ans_flat]).float().mean().item() * 100.0

        q_conf = q_out["confidence"][:, pos_t].reshape(-1)
        q_mu = q_out["mu"][:, :, pos_t].mean(dim=1).reshape(-1)
        b_conf = F.softmax(b_ql, dim=-1).max(dim=-1).values

        q_auroc = compute_auroc(q_conf, ans_flat)
        b_auroc = compute_auroc(b_conf, ans_flat)

        answered = q_conf > 0.5
        halluc_ungated = (~ans_flat).float().mean().item() * 100.0
        halluc_gated = (~ans_flat[answered]).float().mean().item() * 100.0 if answered.any() else 0.0
        coverage_ans = answered[ans_flat].float().mean().item() * 100.0
        sel_acc = (q_ql.argmax(-1)[answered] == y_true[answered]).float().mean().item() * 100.0 if answered.any() else 0.0

    print("\n================ EVALUATION (768 Answerable + 768 Unanswerable) ================")
    print(f"Answerable Recall Accuracy   | QuatBook: {q_acc:6.2f}% | Standard: {b_acc:6.2f}%")
    print(f"Unanswerable Detection AUROC | QuatBook (c_t): {q_auroc:.4f} | Standard (max-p): {b_auroc:.4f}")
    print(f"QuatBook Confidence c_t      | Answerable: {q_conf[ans_flat].mean():.3f} | Unanswerable: {q_conf[~ans_flat].mean():.3f}")
    print(f"QuatBook Unfilled Ratio mu_t | Answerable: {q_mu[ans_flat].mean():.3f} | Unanswerable: {q_mu[~ans_flat].mean():.3f}")
    print(f"Risk-Gated (c_t > 0.5)       | Coverage: {coverage_ans:.1f}% | Selective Acc: {sel_acc:.2f}% | Halluc Slip: {halluc_gated:.2f}% (vs {halluc_ungated:.1f}%)")


if __name__ == "__main__":
    main()
