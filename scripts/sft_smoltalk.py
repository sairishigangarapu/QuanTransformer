"""Masked Chat / Instruction SFT on HuggingFaceTB/smoltalk for QuatBookLM.

Formats multi-turn conversations with the transplanted SmolLM2 chat template
(<|im_start|>user ... <|im_end|><|im_start|>assistant ... <|im_end|>), masks all
non-assistant tokens with -100 so loss and Risk Calibration focus strictly on
assistant responses, and runs live CUDA-Graph multi-turn chat & coding demos.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook import QuatBookCUDAGraphDecoder, QuatBookLM
from quatbook.checkpoint import load_safetensors_bundle, save_safetensors_bundle


def fetch_smoltalk_conversations(cache_dir: Path, max_examples: int = 12000) -> List[List[Dict[str, str]]]:
    """Download 1-2 clean Parquet shards from HuggingFaceTB/smoltalk and return message lists."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_jsonl = cache_dir / f"smoltalk_{max_examples}.jsonl"
    if cached_jsonl.exists():
        convs = [json.loads(line) for line in cached_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"Loaded {len(convs):,} cached SmolTalk conversations from {cached_jsonl}")
        return convs

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files("HuggingFaceTB/smoltalk", repo_type="dataset")
    # Prefer everyday-conversations + default/all train parquet shards for balanced chat + coding
    preferred = [f for f in files if f.endswith(".parquet") and "train" in f and "everyday-conversations" in f]
    general = [f for f in files if f.endswith(".parquet") and "train" in f and "all/" in f]
    if not general:
        general = [f for f in files if f.endswith(".parquet") and "train" in f and f not in preferred]
    shard_list = (preferred[:1] + general[:1]) if (preferred or general) else [f for f in files if f.endswith(".parquet")][:1]
    assert shard_list, "No Parquet shards found in HuggingFaceTB/smoltalk"

    convs: List[List[Dict[str, str]]] = []
    for rel_path in shard_list:
        print(f"Downloading HuggingFaceTB/smoltalk :: {rel_path} ...")
        local_pq = hf_hub_download(
            repo_id="HuggingFaceTB/smoltalk",
            filename=rel_path,
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
        table = pq.read_table(local_pq, columns=["messages"])
        for msg_list in table["messages"].to_pylist():
            if not isinstance(msg_list, list) or len(msg_list) < 2:
                continue
            cleaned = []
            for m in msg_list:
                role = m.get("role", "")
                content = m.get("content", "")
                if role in ("system", "user", "assistant") and isinstance(content, str) and content.strip():
                    cleaned.append({"role": role, "content": content.strip()})
            if any(m["role"] == "assistant" for m in cleaned):
                convs.append(cleaned)
            if len(convs) >= max_examples:
                break
        if len(convs) >= max_examples:
            break

    random.Random(42).shuffle(convs)
    cached_jsonl.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in convs), encoding="utf-8")
    print(f"Cached {len(convs):,} SmolTalk conversations to {cached_jsonl}")
    return convs


def encode_masked_conversation(
    tokenizer, messages: List[Dict[str, str]], max_len: int
) -> Tuple[List[int], List[int]] | None:
    """Encode a multi-turn conversation with -100 labels on all non-assistant tokens."""
    input_ids: List[int] = []
    labels: List[int] = []

    for m in messages:
        role = m["role"]
        content = m["content"]
        header = f"<|im_start|>{role}\n"
        body = f"{content}<|im_end|>\n"
        h_ids = tokenizer.encode(header, add_special_tokens=False)
        b_ids = tokenizer.encode(body, add_special_tokens=False)

        input_ids.extend(h_ids)
        labels.extend([-100] * len(h_ids))
        input_ids.extend(b_ids)
        if role == "assistant":
            labels.extend(b_ids)
        else:
            labels.extend([-100] * len(b_ids))

        if len(input_ids) >= max_len + 1:
            break

    input_ids = input_ids[: max_len + 1]
    labels = labels[: max_len + 1]
    if len(input_ids) < 16:
        return None
    # Ensure at least 8 unmasked assistant target tokens
    if sum(1 for v in labels[1:] if v != -100) < 8:
        return None
    return input_ids, labels


def compute_auroc(scores: torch.Tensor, labels: torch.Tensor, max_pts: int = 8192) -> float:
    if scores.numel() > max_pts:
        idx = torch.randperm(scores.numel(), device=scores.device)[:max_pts]
        scores, labels = scores[idx], labels[idx]
    pos = scores[labels].float()
    neg = scores[~labels].float()
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item()


@torch.no_grad()
def evaluate_chat(
    model: QuatBookLM, val_samples: List[Tuple[List[int], List[int]]], dev: torch.device, max_eval: int = 64
) -> Dict[str, float]:
    model.eval()
    ce_sum = 0.0
    toks = 0
    confs, corrs = [], []
    for ids, lbls in val_samples[:max_eval]:
        x = torch.tensor(ids[:-1], dtype=torch.long, device=dev).unsqueeze(0)
        y = torch.tensor(lbls[1:], dtype=torch.long, device=dev).unsqueeze(0)
        mask = y != -100
        if not mask.any():
            continue
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x)
            logits = out["logits"].float()
        ce_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100, reduction="sum").item()
        toks += int(mask.sum().item())
        preds = logits.argmax(dim=-1)
        corrs.append((preds[mask] == y[mask]))
        confs.append(out["confidence"].float()[mask])
    val_ce = ce_sum / max(1, toks)
    c_all = torch.cat(confs) if confs else torch.zeros(1, device=dev)
    y_all = torch.cat(corrs) if corrs else torch.zeros(1, dtype=torch.bool, device=dev)
    return {
        "val_ce": round(val_ce, 4),
        "val_ppl": round(math.exp(min(20.0, val_ce)), 2),
        "acc": round(y_all.float().mean().item(), 4),
        "auroc": round(compute_auroc(c_all, y_all), 4),
    }


@torch.no_grad()
def chat_generate(
    model: QuatBookLM,
    cg: QuatBookCUDAGraphDecoder,
    tokenizer,
    user_prompt: str,
    dev: torch.device,
    max_new: int = 128,
    temperature: float = 0.6,
    top_p: float = 0.9,
    rep_penalty: float = 1.12,
) -> Tuple[str, float, float]:
    """Generate an assistant reply via static CUDA Graph with nucleus sampling + rep penalty."""
    formatted = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    ids = tokenizer.encode(formatted, add_special_tokens=False)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = {tokenizer.eos_token_id, im_end_id}

    x = torch.tensor([ids], dtype=torch.long, device=dev)
    pre = model(x, return_state=True)
    cg.load_states(pre["states"])
    logits = pre["logits"][:, -1].float()

    def sample_next(lg: torch.Tensor, history: List[int]) -> int:
        lg = lg.squeeze(0).clone()
        if rep_penalty > 1.0 and history:
            for tid in set(history[-64:]):
                if lg[tid] > 0:
                    lg[tid] /= rep_penalty
                else:
                    lg[tid] *= rep_penalty
        if temperature <= 1e-4:
            return int(lg.argmax().item())
        probs = F.softmax(lg / temperature, dim=-1)
        sorted_p, sorted_i = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        remove = cdf > top_p
        remove[0] = False
        sorted_p[remove] = 0.0
        sorted_p /= sorted_p.sum()
        pick = torch.multinomial(sorted_p, 1).item()
        return int(sorted_i[pick].item())

    gen: List[int] = []
    confs: List[float] = []
    tok_id = sample_next(logits, gen)
    t0 = time.perf_counter()
    for _ in range(max_new):
        if tok_id in eos_ids:
            break
        gen.append(tok_id)
        lg, cf = cg.step(torch.tensor([tok_id], dtype=torch.long, device=dev))
        confs.append(float(cf.item()))
        tok_id = sample_next(lg.float(), gen)
    torch.cuda.synchronize()
    sec = max(1e-6, time.perf_counter() - t0)
    txt = tokenizer.decode(gen, skip_special_tokens=True).strip()
    avg_c = sum(confs) / max(1, len(confs))
    return txt, len(gen) / sec, avg_c


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", type=str, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-examples", type=int, default=12000)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--out-dir", type=str, default="checkpoints/quatbook_hybrid_12l_chat")
    parser.add_argument("--results-json", type=str, default="benchmarks/results_sft_smoltalk.json")
    args = parser.parse_args()

    dev = torch.device("cuda")
    print(f"=== Loading Base QuatBook Checkpoint: {args.base_ckpt} ===")
    tokenizer = AutoTokenizer.from_pretrained(args.base_ckpt, local_files_only=True)
    model, cfg = load_safetensors_bundle(args.base_ckpt, device=str(dev))
    model = model.to(device=dev, dtype=torch.bfloat16)

    convs = fetch_smoltalk_conversations(Path("data/smoltalk"), max_examples=args.max_examples)
    encoded: List[Tuple[List[int], List[int]]] = []
    for c in convs:
        item = encode_masked_conversation(tokenizer, c, max_len=args.seq_len)
        if item is not None:
            encoded.append(item)
    print(f"Encoded {len(encoded):,} valid masked chat conversations (seq_len <= {args.seq_len})")

    val_samples = encoded[:128]
    train_samples = encoded[128:]

    pre_eval = evaluate_chat(model, val_samples, dev)
    print(f"Chat Val BEFORE SFT: {pre_eval}")

    # Freeze embeddings during AdamW SFT to fit comfortably inside 8 GB VRAM
    model.embed.weight.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)

    def lr_fn(step: int) -> float:
        warm = max(20, args.steps // 10)
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, args.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    print(f"\n=== Masked Chat SFT ({args.steps} steps, eff_bs={args.grad_accum}, lr={args.lr}) ===")
    t0 = time.perf_counter()
    toks_seen = 0
    best_ppl = pre_eval["val_ppl"]
    out_dir = Path(args.out_dir)
    rng = random.Random(1337)

    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        cal_acc = 0.0
        for _ in range(args.grad_accum):
            ids, lbls = rng.choice(train_samples)
            x = torch.tensor(ids[:-1], dtype=torch.long, device=dev).unsqueeze(0)
            y = torch.tensor(lbls[1:], dtype=torch.long, device=dev).unsqueeze(0)
            mask = y != -100

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                h = model._embed_tokens(x)
                mu_list, z_list = [], []
                for blk in model.blocks:
                    if args.grad_checkpoint:
                        h, mu, z_sum, _ = grad_ckpt(blk, h, False, use_reentrant=False)
                    else:
                        h, mu, z_sum, _ = blk(h, return_state=False)
                    mu_list.append(mu.mean(dim=1))
                    z_list.append(z_sum)
                x_final = model.final_norm(h)
                s_hid = x_final.reshape(x.shape[0], x.shape[1], -1)
                s_logits = model._compute_logits(s_hid)
                s_conf, _ = model._compute_risk_confidence(s_logits, x_final, s_hid, mu_list, z_list)

                ce_loss = F.cross_entropy(
                    s_logits.float().reshape(-1, s_logits.shape[-1]), y.reshape(-1), ignore_index=-100
                )
                with torch.no_grad():
                    is_corr = (s_logits.argmax(dim=-1)[mask] == y[mask]).float()
                with torch.autocast(device_type="cuda", enabled=False):
                    cal_loss = F.binary_cross_entropy(s_conf.float()[mask].clamp(1e-5, 1.0 - 1e-5), is_corr)
                loss = (ce_loss + 0.15 * cal_loss) / args.grad_accum

            loss.backward()
            ce_acc += ce_loss.item() / args.grad_accum
            cal_acc += cal_loss.item() / args.grad_accum
            toks_seen += int(mask.sum().item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step in (1, 50) or step % 100 == 0 or step == args.steps:
            ev = evaluate_chat(model, val_samples, dev)
            model.train()
            vram = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            print(
                f"  step {step:4d}/{args.steps} | CE={ce_acc:5.3f} | cal={cal_acc:4.3f} | "
                f"chat_val_PPL={ev['val_ppl']:6.2f} (acc={ev['acc']*100:4.1f}%, auroc={ev['auroc']:.3f}) | "
                f"{toks_seen/(time.perf_counter()-t0):5.0f} asst_tok/s | VRAM={vram:.2f}GB"
            )
            if ev["val_ppl"] < best_ppl:
                best_ppl = ev["val_ppl"]
                save_safetensors_bundle(
                    model,
                    out_dir,
                    metadata={"stage": "smoltalk_sft", "step": str(step), "chat_val_ppl": str(best_ppl)},
                )
                tokenizer.save_pretrained(str(out_dir))

    del opt
    gc.collect()
    torch.cuda.empty_cache()

    model = model.to(dtype=torch.bfloat16).eval()
    post_eval = evaluate_chat(model, val_samples, dev)
    print(f"\n=== Chat SFT Complete ({toks_seen:,} assistant tokens) ===")
    print(f"  BEFORE: {pre_eval}")
    print(f"  AFTER:  {post_eval}")

    if not (out_dir / "model.safetensors").exists():
        save_safetensors_bundle(
            model,
            out_dir,
            metadata={"stage": "smoltalk_sft", "chat_val_ppl": str(post_eval["val_ppl"])},
        )
        tokenizer.save_pretrained(str(out_dir))

    # Live CUDA-Graph Chat & Coding Demos!
    print("\n=== Live Chat & Coding Demos (CUDA Graph Decode) ===")
    cg = QuatBookCUDAGraphDecoder(model, batch_size=1, max_seq_len=768)
    demo_prompts = [
        "Explain how a computer monitor displays colors in simple terms.",
        "Write a Python function to perform breadth-first search (BFS) on a graph.",
        "What is the Ship of Theseus paradox?",
    ]
    demos = []
    for p in demo_prompts:
        reply, tps, conf = chat_generate(model, cg, tokenizer, p, dev, max_new=120)
        print(f"\nUser: {p}\nAssistant ({tps:.1f} tok/s, avg_conf={conf:.2f}):\n{reply}")
        demos.append({"prompt": p, "reply": reply, "tok_s": round(tps, 1), "avg_conf": round(conf, 3)})

    summary = {
        "base_ckpt": args.base_ckpt,
        "steps": args.steps,
        "assistant_tokens": toks_seen,
        "pre_eval": pre_eval,
        "post_eval": post_eval,
        "demos": demos,
    }
    Path(args.results_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved SFT summary to {args.results_json}")


if __name__ == "__main__":
    main()
