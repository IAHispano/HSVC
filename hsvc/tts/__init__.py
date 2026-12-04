"""HSVC-TTS: Multilingual Flow-Matching TTS & One-Shot Voice Cloning Frontend for HSVC."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from hsvc.hub import default_tts_model_path, download_tts_base
from hsvc.tts.catalog import get_tts_options
from hsvc.tts.lora import (
    LoRALinear,
    extract_style_lora_state,
    inject_style_lora,
    load_style_lora_state,
    style_lora_parameters,
)
from hsvc.tts.mas import (
    build_alignment_from_durations,
    monotonic_alignment_search,
    sequence_mask,
)
from hsvc.tts.model import HSVCTTS, HSVCTTSConfig
from hsvc.tts.normalizer import normalize_for_tts
from hsvc.tts.pipeline import HSVCTTSPipeline, pack_hsvc_targets, unpack_latents_to_100hz
from hsvc.tts.text import LANG_TO_ID, SUPPORTED_LANGUAGES, MultilingualTextFrontend

# Concise Harmonic-Spectral family aliases (HSVC / HSTTS)
HSTTS = HSVCTTS
HSTTSConfig = HSVCTTSConfig
HSTTSPipeline = HSVCTTSPipeline

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_tts_config(name_or_path: Union[str, Path]) -> HSVCTTSConfig:
    """Load an HSVC-TTS preset (``tts_medium``, ``tts_base``, ``tts_small``) or JSON file path."""
    p = Path(name_or_path)
    if p.is_file():
        return HSVCTTSConfig.from_json(p)
    name = str(name_or_path)
    for cand in (name, f"tts_{name}"):
        preset = _CONFIG_DIR / f"{cand}.json"
        if preset.is_file():
            return HSVCTTSConfig.from_json(preset)
    available = sorted(f.stem for f in _CONFIG_DIR.glob("tts_*.json"))
    raise FileNotFoundError(f"Unknown TTS config '{name_or_path}'. Available presets: {available}")


__all__ = [
    "HSTTS",
    "HSTTSConfig",
    "HSTTSPipeline",
    "HSVCTTS",
    "HSVCTTSConfig",
    "HSVCTTSPipeline",
    "MultilingualTextFrontend",
    "normalize_for_tts",
    "SUPPORTED_LANGUAGES",
    "LANG_TO_ID",
    "LoRALinear",
    "inject_style_lora",
    "style_lora_parameters",
    "extract_style_lora_state",
    "load_style_lora_state",
    "monotonic_alignment_search",
    "build_alignment_from_durations",
    "sequence_mask",
    "pack_hsvc_targets",
    "unpack_latents_to_100hz",
    "load_tts_config",
    "default_tts_model_path",
    "download_tts_base",
    "get_tts_options",
]
