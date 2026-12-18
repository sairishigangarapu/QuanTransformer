"""Production-grade ingestion, Byte-Level BPE tokenization, and memmap sharding.

Pipeline:
    Raw (.txt / .jsonl / dir) -> UTF-8 NFC & Doc Framing -> Rust Byte-Level BPE
    -> Binary uint16/uint32 Shards (.bin + manifest.json) -> Zero-Copy MemmapDataset
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple, Union
import unicodedata

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers


SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|abstain|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|think|>",
    "<|/think|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_result|>",
    "<|/tool_result|>",
    "<|skill|>",
    "<|/skill|>",
]


def iter_documents(
    sources: Sequence[Union[str, Path]],
    text_key: str = "text",
    min_chars: int = 1,
) -> Iterator[str]:
    """Stream normalized UTF-8 documents from .txt, .jsonl, or directories."""
    paths: List[Path] = []
    for src in sources:
        p = Path(src)
        if p.is_dir():
            paths.extend(sorted(p.rglob("*.txt")))
            paths.extend(sorted(p.rglob("*.jsonl")))
        else:
            paths.append(p)

    for path in paths:
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    txt = obj.get(text_key, "")
                    if isinstance(txt, str) and len(txt) >= min_chars:
                        yield unicodedata.normalize("NFC", txt)
        else:
            # Split plain text into paragraph/chunk documents so Rust BPE batches cleanly
            with path.open("r", encoding="utf-8", errors="replace") as f:
                buf: List[str] = []
                buf_len = 0
                for line in f:
                    buf.append(line)
                    buf_len += len(line)
                    if buf_len >= 4096:
                        doc = unicodedata.normalize("NFC", "".join(buf))
                        if len(doc) >= min_chars:
                            yield doc
                        buf, buf_len = [], 0
                if buf:
                    doc = unicodedata.normalize("NFC", "".join(buf))
                    if len(doc) >= min_chars:
                        yield doc


class QuatBookTokenizer:
    """Rust-backed Byte-Level BPE tokenizer with native <|abstain|> & role tokens."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.vocab_size = tokenizer.get_vocab_size()
        self.pad_id = tokenizer.token_to_id("<|pad|>")
        self.bos_id = tokenizer.token_to_id("<|bos|>")
        self.eos_id = tokenizer.token_to_id("<|eos|>")
        self.abstain_id = tokenizer.token_to_id("<|abstain|>")
        self.think_id = tokenizer.token_to_id("<|think|>")
        self.end_think_id = tokenizer.token_to_id("<|/think|>")
        self.tool_call_id = tokenizer.token_to_id("<|tool_call|>")
        self.end_tool_call_id = tokenizer.token_to_id("<|/tool_call|>")
        self.tool_result_id = tokenizer.token_to_id("<|tool_result|>")
        self.end_tool_result_id = tokenizer.token_to_id("<|/tool_result|>")
        self.skill_id = tokenizer.token_to_id("<|skill|>")
        self.end_skill_id = tokenizer.token_to_id("<|/skill|>")

    @classmethod
    def train(
        cls,
        sources: Sequence[Union[str, Path]],
        vocab_size: int = 4096,
        min_frequency: int = 2,
        save_path: Optional[Union[str, Path]] = None,
    ) -> "QuatBookTokenizer":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.post_processor = processors.ByteLevel(trim_offsets=False)

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(iter_documents(sources), trainer=trainer)
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            tok.save(str(save_path))
        return cls(tok)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "QuatBookTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        ids = self._tok.encode(text).ids
        if add_eos and self.eos_id is not None:
            ids.append(self.eos_id)
        return ids

    def encode_batch(self, texts: List[str], add_eos: bool = True) -> List[List[int]]:
        encs = self._tok.encode_batch(texts)
        if add_eos and self.eos_id is not None:
            return [e.ids + [self.eos_id] for e in encs]
        return [e.ids for e in encs]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


def build_memmap_shards(
    sources: Sequence[Union[str, Path]],
    tokenizer: QuatBookTokenizer,
    out_dir: Union[str, Path],
    val_ratio: float = 0.1,
    shard_tokens: int = 1_000_000,
    batch_docs: int = 256,
) -> Path:
    """Stream-tokenize corpus into zero-copy uint16/uint32 binary shards + manifest.json."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    np_dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32
    dtype_name = "uint16" if np_dtype == np.uint16 else "uint32"

    all_tokens: List[np.ndarray] = []
    doc_batch: List[str] = []

    for doc in iter_documents(sources):
        doc_batch.append(doc)
        if len(doc_batch) >= batch_docs:
            for ids in tokenizer.encode_batch(doc_batch, add_eos=True):
                all_tokens.append(np.asarray(ids, dtype=np_dtype))
            doc_batch = []
    if doc_batch:
        for ids in tokenizer.encode_batch(doc_batch, add_eos=True):
            all_tokens.append(np.asarray(ids, dtype=np_dtype))

    flat = np.concatenate(all_tokens) if all_tokens else np.empty((0,), dtype=np_dtype)
    n_total = len(flat)
    n_val = max(1, int(n_total * val_ratio))
    splits = {
        "train": flat[: n_total - n_val],
        "val": flat[n_total - n_val :],
    }

    manifest = {
        "vocab_size": tokenizer.vocab_size,
        "dtype": dtype_name,
        "total_tokens": int(n_total),
        "splits": {},
    }

    for split_name, arr in splits.items():
        shard_infos = []
        n_split = len(arr)
        n_shards = max(1, (n_split + shard_tokens - 1) // shard_tokens)
        for s_idx in range(n_shards):
            start = s_idx * shard_tokens
            end = min(n_split, start + shard_tokens)
            shard_file = f"{split_name}_{s_idx:04d}.bin"
            mm = np.memmap(out_path / shard_file, dtype=np_dtype, mode="w+", shape=(end - start,))
            mm[:] = arr[start:end]
            mm.flush()
            shard_infos.append({"file": shard_file, "tokens": int(end - start)})
        manifest["splits"][split_name] = {
            "total_tokens": int(n_split),
            "shards": shard_infos,
        }

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


class MemmapTokenDataset(Dataset):
    """Zero-copy packed token dataset over sharded .bin files."""

    def __init__(self, shard_dir: Union[str, Path], split: str, seq_len: int) -> None:
        self.shard_dir = Path(shard_dir)
        self.seq_len = seq_len
        manifest = json.loads((self.shard_dir / "manifest.json").read_text(encoding="utf-8"))
        self.vocab_size = int(manifest["vocab_size"])
        self.np_dtype = np.uint16 if manifest["dtype"] == "uint16" else np.uint32

        split_info = manifest["splits"][split]
        self.shards: List[np.memmap] = []
        self.cum_windows: List[int] = []
        total_windows = 0

        for s in split_info["shards"]:
            n_tok = s["tokens"]
            if n_tok <= seq_len:
                continue
            mm = np.memmap(self.shard_dir / s["file"], dtype=self.np_dtype, mode="r", shape=(n_tok,))
            self.shards.append(mm)
            # Non-overlapping packed windows (with 1-token target shift)
            n_win = (n_tok - 1) // seq_len
            total_windows += n_win
            self.cum_windows.append(total_windows)

        self.total_windows = total_windows

    def __len__(self) -> int:
        return self.total_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Binary search shard
        lo, hi = 0, len(self.cum_windows) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if idx < self.cum_windows[mid]:
                hi = mid
            else:
                lo = mid + 1
        prev_cum = self.cum_windows[lo - 1] if lo > 0 else 0
        local_idx = idx - prev_cum
        start = local_idx * self.seq_len
        chunk = np.asarray(self.shards[lo][start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


def create_dataloader(
    shard_dir: Union[str, Path],
    split: str,
    seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 2,
) -> DataLoader:
    ds = MemmapTokenDataset(shard_dir, split=split, seq_len=seq_len)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def build_agentic_labels(
    token_ids: Sequence[int],
    tokenizer: QuatBookTokenizer,
    ignore_index: int = -100,
) -> List[int]:
    """Build shifted SFT target labels masking <|tool_result|>...<|/tool_result|> spans.

    Ensures the model learns to emit <|think|>, <|tool_call|>, and final answers,
    while never incurring loss for predicting external tool outputs.
    """
    labels = list(token_ids)
    start_id = tokenizer.tool_result_id
    end_id = tokenizer.end_tool_result_id
    if start_id is None or end_id is None:
        return labels

    in_tool_result = False
    for idx, tid in enumerate(token_ids):
        if tid == start_id:
            in_tool_result = True
            labels[idx] = ignore_index
        elif tid == end_id:
            labels[idx] = ignore_index
            in_tool_result = False
        elif in_tool_result:
            labels[idx] = ignore_index
    return labels
