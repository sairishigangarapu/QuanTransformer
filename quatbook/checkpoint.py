"""Production .safetensors serialization for QuatBookLM (zero-pickle, HF-style bundles)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import shutil
from typing import Optional, Tuple, Union

from safetensors.torch import load_file, save_file
import torch

from .model import QuatBookConfig, QuatBookLM


def save_safetensors_bundle(
    model: QuatBookLM,
    out_dir: Union[str, Path],
    tokenizer_path: Optional[Union[str, Path]] = None,
    metadata: Optional[dict] = None,
) -> Path:
    """Save model.safetensors + config.json (+ optional tokenizer.json).

    Cleanly handles weight-tied embeddings without duplicating storage on disk.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    state = {}
    for k, v in model.state_dict().items():
        if model.cfg.tie_embeddings and k == "lm_head.weight":
            continue  # Re-tied to embed.weight on load (avoids shared-memory error & saves disk)
        state[k] = v.detach().cpu().contiguous()

    meta = {"architecture": "QuatBookLM", "format": "safetensors"}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    weights_path = out_path / "model.safetensors"
    save_file(state, str(weights_path), metadata=meta)

    cfg_dict = asdict(model.cfg)
    if cfg_dict.get("window_sizes") is not None:
        cfg_dict["window_sizes"] = list(cfg_dict["window_sizes"])
    (out_path / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    if tokenizer_path is not None and Path(tokenizer_path).exists():
        shutil.copy2(tokenizer_path, out_path / "tokenizer.json")

    return weights_path


def load_safetensors_bundle(
    bundle_dir: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[QuatBookLM, QuatBookConfig]:
    """Load QuatBookLM + QuatBookConfig from a .safetensors bundle directory."""
    b_path = Path(bundle_dir)
    cfg_dict = json.loads((b_path / "config.json").read_text(encoding="utf-8"))
    if cfg_dict.get("window_sizes") is not None:
        cfg_dict["window_sizes"] = tuple(cfg_dict["window_sizes"])
    cfg = QuatBookConfig(**cfg_dict)

    model = QuatBookLM(cfg)
    state = load_file(str(b_path / "model.safetensors"), device=str(device))
    if cfg.tie_embeddings and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["embed.weight"]

    missing, unexpected = model.load_state_dict(state, strict=True)
    assert not missing and not unexpected, f"State mismatch: missing={missing}, unexpected={unexpected}"
    return model.to(device), cfg
