"""Unit tests for Zero-Seam Horizontal Network Stitching (stitch_grow_width)."""

from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import QuatBookConfig, QuatBookLM, stitch_grow_width


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_zero_seam_horizontal_stitch() -> None:
    torch.manual_seed(42)
    dev = get_device()
    cfg = QuatBookConfig(
        vocab_size=128,
        d_quat=32,      # dh = 16
        n_layers=3,
        n_heads=2,
        n_kv_heads=1,
        window_size=8,
        chunk_size=16,
        tie_embeddings=True,
    )
    m0 = QuatBookLM(cfg).to(dev).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 20), device=dev)

    with torch.no_grad():
        out0 = m0(tokens)["logits"]

    # Stitch 1: 32 (H=2, Hkv=1) -> 64 (H=4, Hkv=2)
    m1 = stitch_grow_width(m0, new_d_quat=64, new_n_heads=4, new_n_kv_heads=2).eval()
    with torch.no_grad():
        out1 = m1(tokens)["logits"]
    err1 = (out0 - out1).abs().max().item()
    assert err1 < 1e-4, f"Stitch 1 (32->64) logit jump too large: {err1}"

    # Stitch 2: 64 (H=4, Hkv=2) -> 96 (H=6, Hkv=3)
    m2 = stitch_grow_width(m1, new_d_quat=96, new_n_heads=6, new_n_kv_heads=3).eval()
    with torch.no_grad():
        out2 = m2(tokens)["logits"]
    err2 = (out0 - out2).abs().max().item()
    assert err2 < 2e-4, f"Stitch 2 (64->96) logit jump too large: {err2}"

    # Verify gradients flow immediately into newly stitched output projections & params
    m2.train()
    targets = torch.randint(0, cfg.vocab_size, (2, 20), device=dev)
    res = m2(tokens)
    losses = m2.compute_loss(res["logits"], targets, res["confidence"])
    losses["loss"].backward()
    bad = [n for n, p in m2.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, f"Missing/non-finite grads after stitch: {bad}"

    p0 = sum(p.numel() for p in m0.parameters())
    p1 = sum(p.numel() for p in m1.parameters())
    p2 = sum(p.numel() for p in m2.parameters())
    print(
        f"[PASS] Zero-Seam Horizontal Stitch 32->64->96 ({p0:,} -> {p1:,} -> {p2:,} params) | "
        f"diff1={err1:.2e}, diff2={err2:.2e}, all {len(list(m2.parameters()))} grads finite"
    )


if __name__ == "__main__":
    test_zero_seam_horizontal_stitch()
    print("\nALL STITCHING TESTS PASSED!")
