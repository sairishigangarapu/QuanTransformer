"""Benchmark 3: Real-Text Language Modeling (TinyShakespeare) — Iso-Parameter Battle.

Compares QuatBook (Q-DeltaLOB) vs Standard Transformer at matched parameter count on:
1. Held-out Validation Cross-Entropy & Perplexity (PPL)
2. Real-text Risk Engine Calibration (AUROC of c_t predicting top-1 correctness)
3. O(1) Streaming Generation sample with average execution confidence
"""

import math
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import BaselineConfig, QuatBookConfig, QuatBookLM, StandardTransformerLM


def compute_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    # Subsample up to 4096 points for fast exact AUROC
    if scores.numel() > 4096:
        idx = torch.randperm(scores.numel(), device=scores.device)[:4096]
        scores, labels = scores[idx], labels[idx]
    pos = scores[labels].float()
    neg = scores[~labels].float()
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item()


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device, gen: torch.Generator):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
    return x, y


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_path = Path(__file__).resolve().parents[1] / "data" / "tinyshakespeare.txt"
    text = text_path.read_text(encoding="utf-8")

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    n_split = int(0.9 * len(data))
    train_data, val_data = data[:n_split], data[n_split:]

    seq_len = 64
    batch_size = 64
    steps = 500

    # Iso-parameter comparison with ALL 6 v2 upgrades:
    # Chunkwise WY (C=32), GBA (4:2), Progressive Windows (16,16,32,32),
    # Weight-Tied Embeddings, and Entropy-Augmented Risk Engine!
    q_cfg = QuatBookConfig(
        vocab_size=vocab_size,
        d_quat=48,       # 192 real dims
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,    # Grouped-Book Attention (2x smaller KV state!)
        window_sizes=(16, 16, 32, 32),
        chunk_size=32,
        tie_embeddings=True,
        beta=2.0,
        risk_odds=2.5,
        alpha_ce=0.7,
        lambda_div=0.0,
    )
    b_cfg = BaselineConfig(
        vocab_size=vocab_size,
        d_model=104,     # Iso-parameter baseline (~500k params)
        n_layers=4,
        n_heads=4,
    )

    torch.manual_seed(42)
    q_model = QuatBookLM(q_cfg).to(dev)
    torch.manual_seed(42)
    b_model = StandardTransformerLM(b_cfg).to(dev)

    q_params = sum(p.numel() for p in q_model.parameters())
    b_params = sum(p.numel() for p in b_model.parameters())
    print(f"Device: {dev} | Vocab: {vocab_size} | SeqLen: {seq_len} (QuatBook W={q_cfg.window_size})")
    print(f"Total params | QuatBook (d_real=192): {q_params:,} | Standard (d_real=104): {b_params:,}")

    q_opt = torch.optim.AdamW(q_model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    b_opt = torch.optim.AdamW(b_model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    q_sched = torch.optim.lr_scheduler.LambdaLR(q_opt, lambda s: lr_lambda(s, 40, steps))
    b_sched = torch.optim.lr_scheduler.LambdaLR(b_opt, lambda s: lr_lambda(s, 40, steps))

    gen = torch.Generator().manual_seed(1234)
    print(f"\nTraining both models on TinyShakespeare for {steps} steps...")
    for step in range(1, steps + 1):
        q_model.set_beta(2.0 + 8.0 * (step / steps))
        x, y = get_batch(train_data, batch_size, seq_len, dev, gen)

        q_opt.zero_grad()
        q_out = q_model(x)
        q_losses = q_model.compute_loss(q_out["logits"], y, q_out["confidence"])
        q_losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(q_model.parameters(), 1.0)
        q_opt.step()
        q_sched.step()

        b_opt.zero_grad()
        b_logits = b_model(x)
        b_loss = F.cross_entropy(b_logits.reshape(-1, vocab_size), y.reshape(-1))
        b_loss.backward()
        torch.nn.utils.clip_grad_norm_(b_model.parameters(), 1.0)
        b_opt.step()
        b_sched.step()

        if step % 125 == 0 or step == steps:
            print(
                f"Step {step:3d} | QB train CE={q_losses['ce_loss'].item():.3f} (risk={q_losses['risk_loss'].item():.3f}) "
                f"| Std train CE={b_loss.item():.3f}"
            )

    # Held-out Validation Evaluation
    q_model.eval()
    b_model.eval()
    val_gen = torch.Generator().manual_seed(9999)
    q_ce_sum, b_ce_sum, n_batches = 0.0, 0.0, 20
    q_confs, q_correct, b_confs, b_correct = [], [], [], []

    with torch.no_grad():
        for _ in range(n_batches):
            x, y = get_batch(val_data, batch_size, seq_len, dev, val_gen)
            q_out = q_model(x)
            b_logits = b_model(x)

            q_ce_sum += F.cross_entropy(q_out["logits"].reshape(-1, vocab_size), y.reshape(-1)).item()
            b_ce_sum += F.cross_entropy(b_logits.reshape(-1, vocab_size), y.reshape(-1)).item()

            q_confs.append(q_out["confidence"].reshape(-1))
            q_correct.append((q_out["logits"].argmax(-1) == y).reshape(-1))
            b_confs.append(F.softmax(b_logits, dim=-1).max(dim=-1).values.reshape(-1))
            b_correct.append((b_logits.argmax(-1) == y).reshape(-1))

    q_val_ce = q_ce_sum / n_batches
    b_val_ce = b_ce_sum / n_batches
    q_confs_t = torch.cat(q_confs)
    q_corr_t = torch.cat(q_correct)
    b_confs_t = torch.cat(b_confs)
    b_corr_t = torch.cat(b_correct)

    q_auroc = compute_auroc(q_confs_t, q_corr_t)
    b_auroc = compute_auroc(b_confs_t, b_corr_t)
    q_top1 = q_corr_t.float().mean().item() * 100.0
    b_top1 = b_corr_t.float().mean().item() * 100.0

    # Selective accuracy when c_t > 0.5
    high_c = q_confs_t > 0.5
    sel_acc = q_corr_t[high_c].float().mean().item() * 100.0 if high_c.any() else 0.0
    sel_cov = high_c.float().mean().item() * 100.0

    print("\n================ HELD-OUT VALIDATION (TinyShakespeare) ================")
    print(f"Val Cross-Entropy | QuatBook: {q_val_ce:.4f} (PPL {math.exp(q_val_ce):.2f}) | Standard: {b_val_ce:.4f} (PPL {math.exp(b_val_ce):.2f})")
    print(f"Top-1 Next-Char   | QuatBook: {q_top1:5.2f}% | Standard: {b_top1:5.2f}%")
    print(f"Error-Detect AUROC| QuatBook (c_t): {q_auroc:.4f} | Standard (max-p): {b_auroc:.4f}")
    print(f"Risk-Gated (c>0.5)| Coverage: {sel_cov:5.1f}% | Selective Top-1 Acc: {sel_acc:5.2f}% (vs {q_top1:5.2f}% ungated)")

    # O(1) Streaming Generation Sample
    prompt = "ROMEO:\n"
    prompt_ids = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=dev)
    with torch.no_grad():
        pre = q_model(prompt_ids, return_state=True)
        st = pre["states"]
        next_tok = pre["logits"][:, -1].argmax(dim=-1)
        gen_chars = [itos[next_tok.item()]]
        gen_confs = [pre["confidence"][0, -1].item()]
        for _ in range(240):
            step_out = q_model.decode_step(next_tok, st)
            st = step_out["states"]
            probs = F.softmax(step_out["logits"] / 0.8, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            gen_chars.append(itos[next_tok.item()])
            gen_confs.append(step_out["confidence"][0].item())

    print(f"\n--- QuatBook O(1) Streaming Sample (mean c_t={sum(gen_confs)/len(gen_confs):.2f}) ---")
    print(prompt + "".join(gen_chars))


if __name__ == "__main__":
    main()
