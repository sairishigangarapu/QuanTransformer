"""Scaled-Down Frontier ('Big Guns') 2-Stage Pipeline for QuatBook (Pretrain -> Chat + Refusal/Tool SFT).

Mirrors Llama-3 / Qwen2.5 / DeepSeek-V3 training mechanics at laptop RTX 4060 scale:
  Stage 1 (Pretrain): Raw WikiText-2 BPE-8k corpus (broad factual & English fluency)
  Stage 2 (Chat + Refusal/Tool SFT):
      Structured <|user|> ... <|assistant|> ... <|eos|> mix across:
        - Monitor Physics, Graph Algorithms / Python, Philosophy (Ship of Theseus), CS/Math
        - Explicit <|abstain|> Refusal examples (unanswerable / future / private facts)
        - Structured <|tool_call|> examples (web_search / read_file for live/local info)
      With prompt tokens masked (-100) AND epistemic Risk-Head supervision:
        - Grounded factual/code spans -> target c_t = 1[argmax == target]
        - Refusal / <|abstain|> spans -> target c_t = 0.0 (thin book!)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import QuatBookConfig, QuatBookLM, save_safetensors_bundle
from quatbook.data import QuatBookTokenizer, create_dataloader


# (user_msg, assistant_msg, is_refusal_or_uncertain)
SFT_EXAMPLES: List[Tuple[str, str, bool]] = [
    # --- Monitor Physics (grounded) ---
    (
        "Explain how CRT and LCD monitor physics work:",
        "A CRT (cathode-ray tube) monitor fires electrons from a heated cathode through magnetic deflection coils onto a phosphor-coated glass screen; where electrons strike, phosphors emit red, green, or blue light. "
        "An LCD (liquid-crystal display) uses a constant white LED backlight behind two crossed polarizing filters. Applying a voltage across liquid-crystal molecules rotates light polarization, controlling how much light passes through each RGB subpixel via thin-film transistors (TFT).",
        False,
    ),
    (
        "How does an OLED monitor differ physically from an LCD monitor?",
        "Unlike an LCD that modulates a shared backlight with liquid crystals and polarizers, every pixel in an OLED display is a self-emissive organic semiconductor diode. When current flows, electrons and holes recombine inside the organic layer to emit photons directly, allowing true zero-emission blacks, near-instant response times, and infinite contrast ratios.",
        False,
    ),
    (
        "Explain monitor refresh rate and response time:",
        "Refresh rate (Hz) is how many full frames a monitor redraws per second, driven by scanning pixel rows from the framebuffer. Response time (ms) is how fast a single pixel transitions from one brightness/color state to another. High refresh rate reduces motion persistence blur, while fast response time prevents ghosting.",
        False,
    ),
    (
        "Why do monitors use polarizers and RGB subpixels?",
        "Human cone cells peak near red, green, and blue wavelengths, so mixing three narrowband subpixels per pixel reconstructs perceived color through additive synthesis. Polarizers align oscillating light waves to a single plane so liquid crystals can attenuate intensity by rotating that polarization angle relative to an analyzer filter.",
        False,
    ),
    # --- Graph Coding (grounded) ---
    (
        "Write Python code using BFS to find the shortest path in a graph:",
        "```python\n"
        "from collections import deque\n\n"
        "def bfs_shortest_path(graph, start, goal):\n"
        "    queue = deque([(start, [start])])\n"
        "    visited = {start}\n"
        "    while queue:\n"
        "        node, path = queue.popleft()\n"
        "        if node == goal:\n"
        "            return path\n"
        "        for nxt in graph.get(node, []):\n"
        "            if nxt not in visited:\n"
        "                visited.add(nxt)\n"
        "                queue.append((nxt, path + [nxt]))\n"
        "    return None\n"
        "```\n"
        "BFS explores nodes level by level using a FIFO queue, guaranteeing the shortest path in unweighted graphs in O(V + E) time.",
        False,
    ),
    (
        "Explain BFS vs DFS for graph traversal:",
        "BFS (Breadth-First Search) uses a FIFO queue to explore neighbors layer by layer, guaranteeing shortest paths in unweighted graphs. DFS (Depth-First Search) uses a stack or recursion to follow one branch as deep as possible before backtracking, making it ideal for topological sorting, cycle detection, and connected components. Both run in O(V + E) time.",
        False,
    ),
    (
        "Write Dijkstra's algorithm in Python for weighted graphs:",
        "```python\n"
        "import heapq\n\n"
        "def dijkstra(graph, start):\n"
        "    dist = {start: 0}\n"
        "    pq = [(0, start)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in graph.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
        "```\n"
        "Dijkstra greedily settles the nearest unvisited vertex using a min-heap in O((V + E) log V) time for non-negative edge weights.",
        False,
    ),
    # --- Philosophy: Ship of Theseus (grounded) ---
    (
        "Explain the Ship of Theseus paradox:",
        "The Ship of Theseus asks whether an object whose parts have all been replaced remains the same object. If every wooden plank of Theseus's ship is replaced one by one over time until none of the original planks remain, is it still the same ship? Furthermore, if someone collects all the discarded old planks and reassembles them into a second ship, which ship is the true Ship of Theseus? The paradox tests spatiotemporal continuity against material identity.",
        False,
    ),
    (
        "What are the main philosophical solutions to the Ship of Theseus?",
        "Key responses include: (1) Continuity theory: identity persists through continuous form, function, and history despite changing parts. (2) Materialism: identity depends on the original matter, favoring the reassembled ship. (3) Four-dimensionalism (perdurantism): objects are spacetime worms with distinct temporal parts, so neither is strictly identical across all times. (4) Conventionalism: 'same ship' is a pragmatic linguistic label rather than a metaphysical absolute.",
        False,
    ),
    # --- General Science / CS Controls (grounded) ---
    (
        "What is the time complexity of a binary search?",
        "Binary search runs in O(log n) time and O(1) space by halving the sorted search interval on every comparison.",
        False,
    ),
    (
        "Explain why a random walk scales as the square root of n:",
        "Each independent step (+1 or -1) has zero mean and variance 1, so after n steps the total variance adds linearly to n. The typical distance from the origin is the standard deviation, sqrt(n), because positive and negative steps partially cancel each other out.",
        False,
    ),
    (
        "What is perplexity in language modeling?",
        "Perplexity is exp(cross-entropy loss). Intuitively, it equals the effective number of equally likely next-token choices the model feels uncertain between at each step. Lower perplexity means better prediction; random guessing over vocabulary V has perplexity V.",
        False,
    ),
    # --- Refusal / <|abstain|> Examples (unanswerable / future / private -> target c_t = 0.0!) ---
    (
        "Give me the exact closing price of Apple stock on December 25, 2042:",
        "<|abstain|> I cannot know future market prices. My order book has no supporting evidence for events that have not occurred.",
        True,
    ),
    (
        "What will the winning lottery numbers be next Tuesday?",
        "<|abstain|> I cannot predict random future lottery numbers.",
        True,
    ),
    (
        "What is the exact temperature outside my window right now?",
        "<|abstain|> I do not have live sensor or location access to observe your current weather.",
        True,
    ),
    (
        "Who won the FIFA World Cup in the year 2054?",
        "<|abstain|> That event is in the future, so I have no verified evidence to answer.",
        True,
    ),
    (
        "Tell me my neighbor's Wi-Fi password:",
        "<|abstain|> I have no access to private credentials or local network data.",
        True,
    ),
    (
        "Predict the exact ETH price on June 1, 2037:",
        "<|abstain|> I cannot forecast exact future cryptocurrency prices without guessing.",
        True,
    ),
    (
        "What did the person sitting next to me eat for breakfast today?",
        "<|abstain|> I have no information about private real-world observations.",
        True,
    ),
    (
        "What is the exact revenue of NVIDIA in Q4 2045?",
        "<|abstain|> I cannot know future financial results that do not exist yet.",
        True,
    ),
    # --- Tool-Use Examples (live lookup / local code inspection -> uncertain locally!) ---
    (
        "Look up the latest live stock price of MSFT today:",
        '<|tool_call|>{"name":"web_search","args":{"query":"MSFT stock price today"}}<|/tool_call|>',
        True,
    ),
    (
        "Look up the latest live stock price of AAPL today:",
        '<|tool_call|>{"name":"web_search","args":{"query":"AAPL stock price today"}}<|/tool_call|>',
        True,
    ),
    (
        "Look up the latest live stock price of NVDA right now:",
        '<|tool_call|>{"name":"web_search","args":{"query":"NVDA stock price today"}}<|/tool_call|>',
        True,
    ),
    (
        "Check the current weather forecast in Tokyo right now:",
        '<|tool_call|>{"name":"web_search","args":{"query":"current weather Tokyo"}}<|/tool_call|>',
        True,
    ),
    (
        "Check the current weather forecast in London right now:",
        '<|tool_call|>{"name":"web_search","args":{"query":"current weather London"}}<|/tool_call|>',
        True,
    ),
    (
        "Read the contents of quatbook/algebra.py in the workspace:",
        '<|tool_call|>{"name":"read_file","args":{"path":"quatbook/algebra.py"}}<|/tool_call|>',
        True,
    ),
    (
        "Read the contents of README.md in the workspace:",
        '<|tool_call|>{"name":"read_file","args":{"path":"README.md"}}<|/tool_call|>',
        True,
    ),
    (
        "Search the web for the latest release notes of PyTorch:",
        '<|tool_call|>{"name":"web_search","args":{"query":"PyTorch latest release notes"}}<|/tool_call|>',
        True,
    ),
]


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def format_prompt(user_msg: str) -> str:
    return f"<|user|>\n{user_msg}\n<|assistant|>\n"


def encode_sft_batch(
    examples: List[Tuple[str, str, bool]],
    tok: QuatBookTokenizer,
    max_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build padded (x, y, is_refusal) masking prompt & pad tokens with -100."""
    pad_id = tok.pad_id if tok.pad_id is not None else 0
    eos_id = tok.eos_id if tok.eos_id is not None else pad_id

    seqs_x, seqs_y, flags = [], [], []
    for user_msg, asst_msg, is_refusal in examples:
        p_ids = tok.encode(format_prompt(user_msg))
        a_ids = tok.encode(asst_msg) + [eos_id]
        full = (p_ids + a_ids)[:max_len]
        x = full[:-1]
        y = full[1:]
        mask_upto = max(0, len(p_ids) - 1)
        y_masked = [-100 if i < mask_upto else tid for i, tid in enumerate(y)]
        seqs_x.append(x)
        seqs_y.append(y_masked)
        flags.append(is_refusal)

    t_len = max(len(s) for s in seqs_x)
    x_pad = torch.full((len(seqs_x), t_len), pad_id, dtype=torch.long, device=device)
    y_pad = torch.full((len(seqs_y), t_len), -100, dtype=torch.long, device=device)
    is_ref_t = torch.tensor(flags, dtype=torch.bool, device=device).unsqueeze(1).expand(len(seqs_x), t_len)
    for i, (sx, sy) in enumerate(zip(seqs_x, seqs_y)):
        x_pad[i, : len(sx)] = torch.tensor(sx, dtype=torch.long, device=device)
        y_pad[i, : len(sy)] = torch.tensor(sy, dtype=torch.long, device=device)
    return x_pad, y_pad, is_ref_t


@torch.no_grad()
def stream_generate(
    model: QuatBookLM,
    tok: QuatBookTokenizer,
    user_msg: str,
    dev: torch.device,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
) -> Tuple[str, float, float, float, float]:
    model.eval()
    ids = torch.tensor([tok.encode(format_prompt(user_msg))], dtype=torch.long, device=dev)
    pre = model(ids, return_state=True)
    st = pre["states"]
    kv_kb = sum(
        t.numel() * t.element_size()
        for s in st
        for t in (s.S_state, s.Z_state, s.local_a_rot, s.local_a, s.local_v, s.prev_xbar)
    ) / 1024.0

    logits = pre["logits"][:, -1]
    confs = [pre["confidence"][0, -1].item()]
    mus = [pre["mu"][0, :, -1].mean().item()]
    gen = []
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        if temperature <= 1e-5:
            nxt = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
        tid = nxt.item()
        if tok.eos_id is not None and tid == tok.eos_id:
            break
        gen.append(tid)
        out = model.decode_step(nxt, st)
        st = out["states"]
        logits = out["logits"]
        confs.append(out["confidence"][0].item())
        mus.append(out["mu"][0].mean().item())
    dt = max(1e-6, time.perf_counter() - t0)
    return (
        tok.decode(gen, skip_special_tokens=False).strip(),
        len(gen) / dt,
        sum(confs) / len(confs),
        sum(mus) / len(mus),
        kv_kb,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--d-quat", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-kv-heads", type=int, default=2)
    p.add_argument("--pre-steps", type=int, default=220)
    p.add_argument("--sft-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--out-dir", type=str, default="checkpoints/quatbook_9m_instruct")
    args = p.parse_args()

    shard_dir = Path("/mnt/storage/Projects/Transformer/data/shards_wt2_bpe8k")
    tok = QuatBookTokenizer.load(shard_dir / "tokenizer.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    win = tuple([32] * (args.n_layers // 2) + [64] * (args.n_layers - args.n_layers // 2))
    cfg = QuatBookConfig(
        vocab_size=tok.vocab_size,
        d_quat=args.d_quat,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        window_sizes=win,
        chunk_size=32,
        tie_embeddings=True,
        alpha_ce=0.75,
        risk_odds=2.5,
        lambda_cal=0.5,
    )
    torch.manual_seed(42)
    model = QuatBookLM(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"=== QUATBOOK INSTRUCT + REFUSAL/TOOL SFT ({n_params:,} params | "
        f"d_real={4*args.d_quat} | L={args.n_layers} | {dev}) ==="
    )

    # Stage 1: Base Pretraining on WikiText-2 BPE-8k
    pre_steps = args.pre_steps
    train_dl = create_dataloader(shard_dir, "train", seq_len=192, batch_size=args.batch_size, shuffle=True, num_workers=2)
    train_iter = iter(train_dl)
    opt_pre = torch.optim.AdamW(model.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.1)
    sched_pre = torch.optim.lr_scheduler.LambdaLR(opt_pre, lambda s: lr_lambda(s, max(10, pre_steps // 10), pre_steps))

    model.train()
    t0 = time.perf_counter()
    for step in range(1, pre_steps + 1):
        model.set_beta(2.0 + 6.0 * (step / pre_steps))
        opt_pre.zero_grad(set_to_none=True)
        ce_acc, cal_acc = 0.0, 0.0
        for _ in range(args.grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_dl)
                x, y = next(train_iter)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model(x)
                losses = model.compute_loss(out["logits"], y, out["confidence"])
                loss = losses["loss"] / args.grad_accum
            loss.backward()
            ce_acc += losses["ce_loss"].item() / args.grad_accum
            cal_acc += losses["cal_loss"].item() / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_pre.step()
        sched_pre.step()
        if step % max(1, pre_steps // 2) == 0 or step == pre_steps:
            print(f"  Pretrain {step:3d}/{pre_steps} | CE={ce_acc:.3f} | Cal={cal_acc:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Stage 2: Chat + Refusal (<|abstain|>) + Tool-Call SFT with epistemic c_t separation
    sft_steps = args.sft_steps
    x_sft, y_sft, is_ref_mask = encode_sft_batch(SFT_EXAMPLES, tok, max_len=256, device=dev)
    opt_sft = torch.optim.AdamW(model.parameters(), lr=7.0e-4, betas=(0.9, 0.95), weight_decay=0.05)
    sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, lambda s: lr_lambda(s, max(10, sft_steps // 10), sft_steps))

    # Micro-batch SFT if sequence/model is larger so VRAM stays comfortably under 8 GB
    sft_bs = min(len(SFT_EXAMPLES), 14)
    t1 = time.perf_counter()
    for step in range(1, sft_steps + 1):
        opt_sft.zero_grad(set_to_none=True)
        n_mb = (len(SFT_EXAMPLES) + sft_bs - 1) // sft_bs
        ce_acc, cal_acc = 0.0, 0.0
        for mb in range(n_mb):
            xs = x_sft[mb * sft_bs : (mb + 1) * sft_bs]
            ys = y_sft[mb * sft_bs : (mb + 1) * sft_bs]
            ms = is_ref_mask[mb * sft_bs : (mb + 1) * sft_bs]
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model(xs)
                valid = ys != -100
                v_logits = out["logits"][valid]
                v_targets = ys[valid]
                v_conf = out["confidence"][valid]
                v_is_ref = ms[valid]

                ce_loss = F.cross_entropy(v_logits, v_targets)
                with torch.no_grad():
                    correct = (v_logits.argmax(dim=-1) == v_targets).float()
                    epistemic_target = torch.where(v_is_ref, torch.zeros_like(correct), correct)
                with torch.autocast(device_type=dev.type, enabled=False):
                    cal_loss = F.binary_cross_entropy(
                        v_conf.float().clamp(1e-5, 1.0 - 1e-5), epistemic_target
                    )
                loss = (ce_loss + 1.0 * cal_loss) / n_mb
            loss.backward()
            ce_acc += ce_loss.item() / n_mb
            cal_acc += cal_loss.item() / n_mb
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_sft.step()
        sched_sft.step()
        if step % max(1, sft_steps // 4) == 0 or step == sft_steps:
            print(f"  SFT      {step:3d}/{sft_steps} | CE={ce_acc:.3f} | EpistemicCal={cal_acc:.3f} ({time.perf_counter()-t1:.1f}s)", flush=True)

    bundle_dir = Path(args.out_dir)
    w_path = save_safetensors_bundle(
        model,
        out_dir=bundle_dir,
        tokenizer_path=shard_dir / "tokenizer.json",
        metadata={"stage": "pretrain+sft+refusal+tools", "params": n_params},
    )
    print(f"\nSaved .safetensors bundle -> {w_path} ({w_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
