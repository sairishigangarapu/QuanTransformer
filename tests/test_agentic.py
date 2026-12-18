"""Tests for 3:1 Hybrid FullQAttn, state rollback, agentic tokens & QuatBookAgent."""

from pathlib import Path
import sys
import tempfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import FullQAttn, QuatBookConfig, QuatBookLM
from quatbook.agent import QuatBookAgent, SkillRegistry, ToolRegistry, parse_tool_call
from quatbook.data import QuatBookTokenizer, build_agentic_labels


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_hybrid_3to1_equivalence_causality_and_grads() -> None:
    torch.manual_seed(7)
    dev = get_device()
    cfg = QuatBookConfig(
        vocab_size=64,
        d_quat=16,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        window_size=6,
        chunk_size=16,
        full_attn_every=4,  # 3 Q-DeltaLOB layers + 1 FullQAttn layer
        tie_embeddings=True,
    )
    model = QuatBookLM(cfg).to(dev)
    assert sum(b.is_full_attn for b in model.blocks) == 1
    assert isinstance(model.blocks[3].attn, FullQAttn)

    # 1. Full gradient flow across hybrid model
    tokens = torch.randint(0, cfg.vocab_size, (2, 29), device=dev)
    targets = torch.randint(0, cfg.vocab_size, (2, 29), device=dev)
    out = model(tokens)
    losses = model.compute_loss(out["logits"], targets, out["confidence"])
    losses["loss"].backward()
    bad = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, f"Missing/non-finite grads in hybrid model: {bad}"

    # 2. Prefill == Streaming Decode == Mid-Sequence Handoff
    model.eval()
    with torch.no_grad():
        full = model(tokens, return_state=False)
        states = model.init_states(2, dev, torch.float32)
        step_logits, step_conf = [], []
        for t in range(29):
            r = model.decode_step(tokens[:, t], states)
            step_logits.append(r["logits"])
            step_conf.append(r["confidence"])
            states = r["states"]
        logit_err = (full["logits"] - torch.stack(step_logits, 1)).abs().max().item()
        conf_err = (full["confidence"] - torch.stack(step_conf, 1)).abs().max().item()
        assert logit_err < 1e-4 and conf_err < 1e-4, f"Hybrid mismatch: {logit_err}, {conf_err}"

        pre = model(tokens[:, :17], return_state=True)
        st = pre["states"]
        tail = [model.decode_step(tokens[:, t], st) for t in range(17, 18)]
        # Proper loop for handoff
        st = pre["states"]
        tail_l = []
        for t in range(17, 29):
            r = model.decode_step(tokens[:, t], st)
            tail_l.append(r["logits"])
            st = r["states"]
        handoff_err = (full["logits"][:, 17:] - torch.stack(tail_l, 1)).abs().max().item()
        assert handoff_err < 1e-4, f"Hybrid handoff mismatch: {handoff_err}"

        # 3. Strict causality
        t2 = tokens.clone()
        t2[:, 14:] = (t2[:, 14:] + 5) % cfg.vocab_size
        f2 = model(t2)
        caus_err = (full["logits"][:, :14] - f2["logits"][:, :14]).abs().max().item()
        assert caus_err == 0.0, f"Hybrid causality leak: {caus_err}"

    print(
        f"[PASS] 3:1 Hybrid FullQAttn | full_err={logit_err:.2e}, handoff_err={handoff_err:.2e}, "
        f"caus_err={caus_err:.2e}, all {len(list(model.parameters()))} grads finite"
    )


def test_full_qattn_theorem1() -> None:
    torch.manual_seed(9)
    dev = get_device()
    attn = FullQAttn(d_quat=16, n_heads=4, n_kv_heads=2, beta=200.0).to(dev).eval()
    with torch.no_grad():
        attn.tau_proj.bias.fill_(100.0)
        xbar = torch.randn(2, 10, 16, 4, device=dev)
        out, mu, _, _ = attn(xbar)
    assert out.abs().max().item() == 0.0
    assert torch.allclose(mu, torch.ones_like(mu))
    print("[PASS] FullQAttn Theorem 1 (Zero-Evidence Null): y_t == 0.0, mu_t == 1.0")


def test_agentic_tokens_and_loss_masking() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "sample.txt"
        p.write_text("def add(a, b): return a + b\n" * 50, encoding="utf-8")
        tok = QuatBookTokenizer.train([p], vocab_size=300)

        for attr in ("think_id", "end_think_id", "tool_call_id", "end_tool_call_id",
                     "tool_result_id", "end_tool_result_id", "skill_id", "end_skill_id"):
            assert getattr(tok, attr) is not None, f"Missing special token: {attr}"

        seq = (
            "<|think|>plan<|/think|>"
            '<|tool_call|>{"name":"read_file","args":{"path":"a.py"}}<|/tool_call|>'
            "<|tool_result|>SECRET_TOOL_OUTPUT<|/tool_result|>"
            "done"
        )
        ids = tok.encode(seq)
        labels = build_agentic_labels(ids, tok, ignore_index=-100)

        r_start = ids.index(tok.tool_result_id)
        r_end = ids.index(tok.end_tool_result_id)
        assert all(l == -100 for l in labels[r_start : r_end + 1])
        assert labels[0] == ids[0] and labels[-1] == ids[-1]
        print(f"[PASS] Agentic tokens & <|tool_result|> loss masking ({r_end - r_start + 1} tokens masked)")


def test_agent_rollback_skills_and_tools() -> None:
    torch.manual_seed(11)
    dev = get_device()
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / "demo.py").write_text("def greet():\n    return 'hello quatbook'\n", encoding="utf-8")

        tok = QuatBookTokenizer.train([ws / "demo.py"], vocab_size=300)
        cfg = QuatBookConfig(
            vocab_size=tok.vocab_size, d_quat=16, n_layers=4, n_heads=4, n_kv_heads=2,
            window_size=6, chunk_size=16, full_attn_every=4,
        )
        model = QuatBookLM(cfg).to(dev).eval()

        skills = SkillRegistry()
        skills.register("triton-opt", "Profile Triton kernels", "Use tl.dot and keep state in SRAM.")
        tools = ToolRegistry(skills=skills)
        tools.register_workspace_reader(ws)
        tools.register("web_search", lambda query: f"Result for: {query}")

        # Verify tool call parser
        parsed = parse_tool_call('<|tool_call|>{"name":"read_file","args":{"path":"demo.py"}}<|/tool_call|>')
        assert parsed == ("read_file", {"path": "demo.py"})
        # Verify workspace sandbox blocks traversal
        assert "ERROR" in tools.dispatch("read_file", {"path": "../../etc/passwd"})

        agent = QuatBookAgent(model, tok, tools=tools, device=dev, c_low=0.99, risk_streak=2)
        res = agent.run(
            "Inspect demo.py and optimize kernel.",
            max_new_tokens=10,
            temperature=0.0,
            risk_fallback_tool=("load_skill", {"name": "triton-opt"}),
        )
        assert res.risk_triggered is True
        assert len(res.tool_events) == 1 and res.tool_events[0]["tool"] == "load_skill"
        assert "Use tl.dot" in res.tool_events[0]["result"]

        # Exact rollback check (0.0 diff after diverging)
        agent.snapshot("cp1")
        logits_before = agent._last_logits.clone()
        conf_before = agent._last_conf
        agent.call_tool_and_observe("read_file", {"path": "demo.py"})
        agent.rollback("cp1")
        diff_l = (agent._last_logits - logits_before).abs().max().item()
        assert diff_l == 0.0 and agent._last_conf == conf_before

        # Check hybrid 15m preset instantiates cleanly
        hcfg = QuatBookConfig.preset("hybrid_15m", vocab_size=50257)
        assert hcfg.full_attn_every == 4
        print(f"[PASS] QuatBookAgent | skills+tools ok, risk_override ok, rollback_diff={diff_l:.1f}")


if __name__ == "__main__":
    test_hybrid_3to1_equivalence_causality_and_grads()
    test_full_qattn_theorem1()
    test_agentic_tokens_and_loss_masking()
    test_agent_rollback_skills_and_tools()
    print("\nALL AGENTIC & HYBRID QUATBOOK TESTS PASSED!")
