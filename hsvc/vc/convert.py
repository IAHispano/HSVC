"""Convert and inspect HSVC checkpoints across sample rates and precisions.

Because HSVC operates at constant 100 Hz / 200 Hz frame rates and constant 23.4375 Hz STFT
bin spacing, a single 48 kHz checkpoint can be converted losslessly to 44.1 kHz, 40 kHz,
32 kHz, or 24 kHz (and optionally quantized to compact ~41 MB FP16) without retraining.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import torch

from hsvc.hub import resolve_model_path
from hsvc.vc.index import inspect_embedded_index
from hsvc.vc.model import HSVCConfig, HSVCGenerator, is_hsvc_checkpoint


def inspect_checkpoint(path: str, cache_dir: Optional[str] = None) -> Dict[str, Any]:
    """Return a structured summary of an HSVC ``.pth`` checkpoint file."""
    resolved = resolve_model_path(path, cache_dir=cache_dir)
    pkg = torch.load(resolved, map_location="cpu", weights_only=True)
    if not is_hsvc_checkpoint(pkg):
        raise ValueError(f"'{resolved}' is not an HSVC checkpoint.")

    cfg = HSVCConfig.from_dict(pkg["config"])
    weights = pkg.get("weight", {})
    num_params = sum(int(v.numel()) for v in weights.values() if isinstance(v, torch.Tensor))
    dtypes = sorted({str(v.dtype).replace("torch.", "") for v in weights.values() if isinstance(v, torch.Tensor) and v.is_floating_point()})
    speaker_map = pkg.get("speaker_map", {}) or {}
    size_mb = os.path.getsize(resolved) / 1e6

    info: Dict[str, Any] = {
        "path": os.path.abspath(resolved),
        "size_mb": round(size_mb, 2),
        "architecture": pkg.get("architecture", "hsvc"),
        "version": pkg.get("version", "v1"),
        "sample_rate": cfg.sample_rate,
        "ref_sample_rate": cfg.ref_sample_rate,
        "sr_label": pkg.get("sr", f"{cfg.sample_rate // 1000}k"),
        "embedder_model": pkg.get("embedder_model", "spin-v2"),
        "num_params": num_params,
        "params_m": round(num_params / 1e6, 2),
        "dtypes": dtypes,
        "use_spec_res": cfg.use_spec_res,
        "num_speaker_slots": cfg.num_speakers,
        "num_named_speakers": len(speaker_map),
        "speakers_preview": [k for k, _ in sorted(speaker_map.items(), key=lambda kv: kv[1])[:20]],
    }
    for k in ("model_name", "epoch", "step", "creation_date", "dataset_length", "author", "info"):
        if k in pkg:
            info[k] = pkg[k]
    emb_idx = inspect_embedded_index(pkg)
    if emb_idx is not None:
        info["embedded_index"] = emb_idx
    return info


def convert_hsvc_checkpoint(
    input_path: str,
    output_path: str,
    target_sr: int,
    fp16: bool = False,
    cache_dir: Optional[str] = None,
) -> str:
    """Convert an HSVC ``.pth`` checkpoint to ``target_sr`` and/or FP16 precision.

    Preserves all learned weights, ``speaker_map``, and checkpoint metadata while
    updating the model's STFT synthesis buffers to match ``target_sr``.
    """
    resolved = resolve_model_path(input_path, cache_dir=cache_dir)
    pkg = torch.load(resolved, map_location="cpu", weights_only=True)
    if not is_hsvc_checkpoint(pkg):
        raise ValueError(f"'{resolved}' is not an HSVC checkpoint.")

    model, speaker_map = HSVCGenerator.from_checkpoint_dict(
        pkg, device="cpu", target_sr=int(target_sr)
    )

    preserve_keys = (
        "model_name",
        "epoch",
        "step",
        "creation_date",
        "dataset_length",
        "author",
        "info",
    )
    metadata = {k: pkg[k] for k in preserve_keys if k in pkg}

    feature_index = pkg.get("feature_index") if isinstance(pkg.get("feature_index"), dict) else None
    out_abs = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    model.export_package(
        out_abs,
        speaker_map=speaker_map,
        fp16=fp16,
        metadata=metadata,
        feature_index=feature_index,
    )
    return out_abs


def batch_convert_hsvc_checkpoint(
    input_path: str,
    out_dir: str,
    rates: List[int],
    prefix: Optional[str] = None,
    fp16: bool = False,
    cache_dir: Optional[str] = None,
) -> List[str]:
    """Export multiple sample-rate variants of an HSVC checkpoint into ``out_dir``."""
    resolved = resolve_model_path(input_path, cache_dir=cache_dir)
    if prefix is None:
        stem = os.path.splitext(os.path.basename(resolved))[0]
        for suf in ("_48k", "_44k", "_44.1k", "_40k", "_32k", "_24k"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        prefix = stem

    os.makedirs(out_dir, exist_ok=True)
    outputs = []
    for sr in rates:
        sr_tag = "44.1k" if int(sr) == 44100 else f"{int(sr) // 1000}k"
        out_path = os.path.join(out_dir, f"{prefix}_{sr_tag}.pth")
        saved = convert_hsvc_checkpoint(resolved, out_path, target_sr=int(sr), fp16=fp16)
        size_mb = os.path.getsize(saved) / 1e6
        print(f"[HSVC Convert] {sr} Hz ({'FP16' if fp16 else 'FP32'}, {size_mb:.1f} MB) -> {saved}", flush=True)
        outputs.append(saved)
    return outputs
