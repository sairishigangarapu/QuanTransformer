"""Download 1 FineWeb-Edu (sample/10BT) Parquet shard and tokenize 100M+ tokens
into zero-copy uint16 memmap files using SmolLM2-1.7B-Instruct's Rust tokenizer.

Outputs:
  - data/fineweb_edu_100m_smollm2.bin  (~100M train tokens, ~200 MB on disk)
  - data/fineweb_edu_val_smollm2.bin   (~500k held-out FineWeb-Edu val tokens)
"""

from __future__ import annotations

from pathlib import Path
import time

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def main() -> None:
    t0 = time.perf_counter()
    print("=== Downloading FineWeb-Edu sample/10BT/000_00000.parquet ===")
    parquet_path = hf_hub_download(
        repo_id="HuggingFaceFW/fineweb-edu",
        filename="sample/10BT/000_00000.parquet",
        repo_type="dataset",
    )
    print(f"Downloaded to {parquet_path} in {time.perf_counter() - t0:.1f}s")

    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-1.7B-Instruct", local_files_only=True)
    eos_id = int(tokenizer.eos_token_id)

    target_train = 100_000_000
    target_val = 500_000
    total_target = target_train + target_val

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "fineweb_edu_100m_smollm2.bin"
    val_path = out_dir / "fineweb_edu_val_smollm2.bin"

    pf = pq.ParquetFile(parquet_path)
    print(f"Parquet rows: {pf.metadata.num_rows:,}, row_groups: {pf.num_row_groups}")

    buf = np.empty(total_target + 200_000, dtype=np.uint16)
    pos = 0
    docs = 0
    t_tok = time.perf_counter()

    # Mix in Python-Stdlib code first (~1.2M tokens) so code quality stays sharp
    py_path = Path("data/pycode_stdlib.txt")
    if py_path.exists():
        py_txt = py_path.read_text(encoding="utf-8", errors="ignore")
        py_ids = tokenizer.encode(py_txt, add_special_tokens=False)
        arr = np.asarray(py_ids, dtype=np.uint16)
        buf[pos : pos + len(arr)] = arr
        pos += len(arr)
        print(f"Added Python-Stdlib: {len(arr):,} tokens")

    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        texts = [t for t in batch.column(0).to_pylist() if isinstance(t, str) and len(t) >= 200]
        if not texts:
            continue
        encs = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        for ids in encs:
            n = len(ids) + 1
            if pos + n > len(buf):
                break
            buf[pos : pos + len(ids)] = ids
            buf[pos + len(ids)] = eos_id
            pos += n
            docs += 1
        if pos >= total_target:
            break
        if docs % 10000 < 512:
            el = time.perf_counter() - t_tok
            print(f"  tokenized {docs:,} docs -> {pos/1e6:6.2f}M / {total_target/1e6:.1f}M tokens ({pos/el/1e6:.2f}M tok/s)")

    val_arr = buf[pos - target_val : pos]
    train_arr = buf[: pos - target_val]
    train_arr.tofile(train_path)
    val_arr.tofile(val_path)
    print(
        f"DONE in {time.perf_counter() - t0:.1f}s | "
        f"train={len(train_arr):,} tokens ({train_path}) | val={len(val_arr):,} tokens ({val_path})"
    )


if __name__ == "__main__":
    main()
