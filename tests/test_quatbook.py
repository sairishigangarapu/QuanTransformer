"""Unit & equivalence tests for QuatBook Transformer."""

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import QLinear, QuatBookConfig, QuatBookLM


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_qlinear_param_efficiency() -> None:
    qlin = QLinear(32, 32, bias=False)
    rlin = torch.nn.Linear(128, 128, bias=False)
    q_params = sum(p.numel() for p in qlin.parameters())
    r_params = sum(p.numel() for p in rlin.parameters())
    assert r_params == 4 * q_params, f"Expected 4x reduction, got {r_params} vs {q_params}"
    print(f"[PASS] QLinear 4x param efficiency: {q_params:,} vs {r_params:,}")


def test_prefill_vs_streaming_decode_equivalence() -> None:
    torch.manual_seed(0)
    dev = get_device()
    # Test Grouped-Book Attention (n_heads=4, n_kv_heads=2), progressive windows,
    # tied embeddings, and non-multiple chunk size (N=37 with chunk_size=16)!
    cfg = QuatBookConfig(
        vocab_size=64,
        d_quat=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        window_sizes=(6, 10),
        chunk_size=16,
        tie_embeddings=True,
    )
    model = QuatBookLM(cfg).to(dev).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 37), device=dev)

    with torch.no_grad():
        # 1. Full parallel chunkwise WY prefill
        full_out = model(tokens, return_state=False)

        # 2. Pure token-by-token streaming decode from t = 0
        states = model.init_states(tokens.shape[0], dev, torch.float32)
        step_logits, step_conf = [], []
        for t in range(tokens.shape[1]):
            res = model.decode_step(tokens[:, t], states)
            step_logits.append(res["logits"])
            step_conf.append(res["confidence"])
            states = res["states"]
        step_logits = torch.stack(step_logits, dim=1)
        step_conf = torch.stack(step_conf, dim=1)

        logit_err = (full_out["logits"] - step_logits).abs().max().item()
        conf_err = (full_out["confidence"] - step_conf).abs().max().item()
        assert logit_err < 1e-4, f"Stream decode logit mismatch: {logit_err}"
        assert conf_err < 1e-4, f"Stream decode conf mismatch: {conf_err}"

        # 3. Prefill first 21 tokens (non-multiple of chunk_size=16!) -> hand off -> decode remaining 16
        pre = model(tokens[:, :21], return_state=True)
        st = pre["states"]
        tail_logits, tail_conf = [], []
        for t in range(21, 37):
            res = model.decode_step(tokens[:, t], st)
            tail_logits.append(res["logits"])
            tail_conf.append(res["confidence"])
            st = res["states"]
        tail_logits = torch.stack(tail_logits, dim=1)
        tail_conf = torch.stack(tail_conf, dim=1)

        handoff_logit_err = (full_out["logits"][:, 21:] - tail_logits).abs().max().item()
        handoff_conf_err = (full_out["confidence"][:, 21:] - tail_conf).abs().max().item()
        assert handoff_logit_err < 1e-4, f"Handoff logit mismatch: {handoff_logit_err}"
        assert handoff_conf_err < 1e-4, f"Handoff conf mismatch: {handoff_conf_err}"

    print(
        f"[PASS] Chunkwise WY (C=16, GBA 4:2, N=37) == Streaming Decode | "
        f"full_err={logit_err:.2e}, handoff_err={handoff_logit_err:.2e}, conf_err={conf_err:.2e}"
    )


def test_strict_causality() -> None:
    torch.manual_seed(1)
    dev = get_device()
    cfg = QuatBookConfig(vocab_size=64, d_quat=16, n_layers=2, n_heads=4, n_slots=8, window_size=6)
    model = QuatBookLM(cfg).to(dev).eval()
    tokens1 = torch.randint(0, cfg.vocab_size, (2, 20), device=dev)
    tokens2 = tokens1.clone()
    tokens2[:, 10:] = (tokens2[:, 10:] + 7) % cfg.vocab_size

    with torch.no_grad():
        out1 = model(tokens1)
        out2 = model(tokens2)
        err_l = (out1["logits"][:, :10] - out2["logits"][:, :10]).abs().max().item()
        err_c = (out1["confidence"][:, :10] - out2["confidence"][:, :10]).abs().max().item()
    assert err_l == 0.0 and err_c == 0.0, f"Causality leak: logits={err_l}, conf={err_c}"
    print(f"[PASS] Strict causality verified (0.00e+00 future leakage)")


def test_full_gradient_flow() -> None:
    torch.manual_seed(2)
    dev = get_device()
    cfg = QuatBookConfig(vocab_size=64, d_quat=16, n_layers=2, n_heads=4, n_slots=8, window_size=6)
    model = QuatBookLM(cfg).to(dev)
    tokens = torch.randint(0, cfg.vocab_size, (2, 16), device=dev)
    targets = torch.randint(0, cfg.vocab_size, (2, 16), device=dev)

    out = model(tokens)
    losses = model.compute_loss(out["logits"], targets, out["confidence"])
    losses["loss"].backward()

    bad = [
        n for n, p in model.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all()
    ]
    assert not bad, f"Missing or non-finite gradients: {bad}"
    print(
        f"[PASS] Full gradient flow: all {len(list(model.parameters()))} params finite "
        f"(loss={losses['loss'].item():.3f}, ce={losses['ce_loss'].item():.3f})"
    )


def test_theorem1_zero_evidence_null() -> None:
    torch.manual_seed(3)
    dev = get_device()
    cfg = QuatBookConfig(
        vocab_size=64, d_quat=16, n_layers=1, n_heads=4, n_slots=8, window_size=6, beta=200.0
    )
    model = QuatBookLM(cfg).to(dev).eval()
    # Raise bid & local spreads high -> no order clears spread -> exact zero attn output & mu=1
    attn = model.blocks[0].attn
    with torch.no_grad():
        attn.tau_bid_proj.bias.fill_(100.0)
        attn.tau_loc_proj.bias.fill_(100.0)
        xbar = torch.randn(2, 12, 16, 4, device=dev)
        out, mu, _, _ = attn(xbar)
    assert out.abs().max().item() == 0.0, f"Expected exact zero output, got {out.abs().max().item()}"
    assert torch.allclose(mu, torch.ones_like(mu)), f"Expected mu=1, got min={mu.min().item()}"
    print("[PASS] Theorem 1 (Zero-Evidence Null Output): y_t == 0.0, mu_t == 1.0")


def test_qlinear_howell_lafon_lossless() -> None:
    torch.manual_seed(7)
    dev = get_device()
    x_ref = torch.randn(2, 16, 32, 4, device=dev, dtype=torch.float32, requires_grad=True)
    layer_ref = QLinear(32, 48, bias=True, mode="naive16").to(dev)
    y_ref = layer_ref(x_ref)
    loss_ref = (y_ref * y_ref).sum()
    loss_ref.backward()

    for mode in ("xleft", "block4x4", "howell_lafon8", "triton_hl8", "auto"):
        x_m = x_ref.detach().clone().requires_grad_(True)
        layer_m = QLinear(32, 48, bias=True, mode=mode).to(dev)
        assert list(layer_m.state_dict().keys()) == ["weight", "bias"], "No extra state_dict weights allowed"
        layer_m.load_state_dict(layer_ref.state_dict())
        y_m = layer_m(x_m)
        (y_m * y_m).sum().backward()
        fwd_err = (y_m - y_ref).abs().max().item()
        gx_err = (x_m.grad - x_ref.grad).abs().max().item()
        gw_err = (layer_m.weight.grad - layer_ref.weight.grad).abs().max().item()
        assert fwd_err < 1e-4, f"{mode} fwd_err={fwd_err}"
        assert gx_err < 5e-4, f"{mode} gx_err={gx_err}"
        assert gw_err < 5e-4, f"{mode} gw_err={gw_err}"
    print(f"[PASS] QLinear lossless modes (block4x4 / howell_lafon8 / triton_hl8 / auto): fwd_err={fwd_err:.2e}, gw_err={gw_err:.2e}")


def test_quantized_qlinear_w4_w8() -> None:
    from quatbook.quant import QuantizedQLinear

    torch.manual_seed(11)
    dev = get_device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    ref = QLinear(64, 96, bias=True).to(device=dev, dtype=dtype)
    for bits, min_cos in ((8, 0.9995), (4, 0.985)):
        ql = QuantizedQLinear.from_qlinear(ref, bits=bits, group_size=16)
        for m_sz in (1, 32):
            x = torch.randn(1, m_sz, 64, 4, device=dev, dtype=dtype)
            with torch.no_grad():
                y_ref = ref(x).float()
                y_q = ql(x).float()
                cos = torch.nn.functional.cosine_similarity(y_ref.reshape(-1), y_q.reshape(-1), dim=0).item()
                assert cos >= min_cos, f"W{bits} M={m_sz} cos={cos:.5f} < {min_cos}"
                # Also verify forward_real_only
                yr_ref = ref.forward_real_only(x).float()
                yr_q = ql.forward_real_only(x).float()
                cos_r = torch.nn.functional.cosine_similarity(yr_ref.reshape(-1), yr_q.reshape(-1), dim=0).item()
                assert cos_r >= min_cos, f"W{bits} real_only M={m_sz} cos={cos_r:.5f} < {min_cos}"
    print(f"[PASS] QuantizedQLinear W8A16 & packed W4A16 (M=1 Triton + M=32 cuBLAS): cos_sim verified")


if __name__ == "__main__":
    test_qlinear_param_efficiency()
    test_qlinear_howell_lafon_lossless()
    test_quantized_qlinear_w4_w8()
    test_prefill_vs_streaming_decode_equivalence()
    test_strict_causality()
    test_full_gradient_flow()
    test_theorem1_zero_evidence_null()
    print("\nALL QUATBOOK UNIT TESTS PASSED!")
