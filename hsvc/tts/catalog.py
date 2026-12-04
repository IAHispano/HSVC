"""Discover TTS checkpoints and decoder voices without starting synthesis."""

import json
from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError

import torch

from hsvc.hub import (
    PRETRAINED_ALIASES,
    PRETRAINED_MODELS,
    default_tts_model_path,
    download_tts_base,
    is_pretrained_variant,
    resolve_model_path,
)
from hsvc.tts.text import SUPPORTED_LANGUAGES


def resolve_tts_model_path(tts_model=None, cache_dir=None):
    """Use an explicit HSTTS checkpoint, or download the official base."""
    if not tts_model:
        return download_tts_base(cache_dir)
    path = Path(tts_model).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"HSTTS checkpoint not found: {path}")
    return path


def _variant(value):
    key = str(value).strip().lower()
    return PRETRAINED_ALIASES.get(key, key)


def paired_tts_decoder(metadata, hsvc_checkpoint=None):
    """Select the decoder used to train the package, with optional voice override."""
    trained = metadata.get("hsvc_variant")
    if hsvc_checkpoint is None:
        if trained:
            return trained
        if metadata.get("hsvc_sha256"):
            raise ValueError("This TTS package uses a local HSVC checkpoint. Pass its path as hsvc_checkpoint.")
        return "v2"
    if trained and is_pretrained_variant(str(hsvc_checkpoint)):
        trained_family = _variant(trained).removesuffix("-fp16")
        requested_family = _variant(hsvc_checkpoint).removesuffix("-fp16")
        if trained_family != requested_family:
            raise ValueError(f"This TTS package expects HSVC {trained}. Choose a compatible voice checkpoint.")
    return hsvc_checkpoint


@lru_cache(maxsize=1)
def _v3_catalog():
    path = Path(__file__).resolve().parents[1] / "configs" / "hsvc_v3_voices.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog["checkpoint_sha256"] != PRETRAINED_MODELS["v3"][2]:
        raise RuntimeError("The V3 voice catalog does not match the paired checkpoint.")
    return catalog


def _uses_builtin_v3(decoder):
    return _variant(decoder) in ("v3", "v3-fp16") and not Path(decoder).is_file()


def _mapped_speaker_id(speaker, speaker_map, num_speakers):
    if isinstance(speaker, str) and speaker in speaker_map:
        sid = int(speaker_map[speaker])
    elif isinstance(speaker, int) or (isinstance(speaker, str) and speaker.isdecimal()):
        sid = int(speaker)
    else:
        return None
    return sid if 0 <= sid < num_speakers else None


def default_tts_speaker(metadata, lang, decoder, speaker_map, num_speakers):
    preset = metadata.get("speaker_presets", {}).get(lang, {})
    speaker = preset.get("speaker")
    if _mapped_speaker_id(speaker, speaker_map, num_speakers) is not None:
        return speaker
    if _uses_builtin_v3(decoder):
        speaker = _v3_catalog()["default_speakers"].get(lang)
        if speaker in speaker_map:
            return speaker
    return min(speaker_map.values(), default=0)


def default_tts_pitch(metadata, lang, speaker_map, num_speakers, sid, builtin_pitch):
    preset = metadata.get("speaker_presets", {}).get(lang, {})
    if _mapped_speaker_id(preset.get("speaker"), speaker_map, num_speakers) == sid:
        return float(preset.get("target_f0_hz", builtin_pitch.get(sid, 180.0)))
    return builtin_pitch.get(sid, 180.0)


def _read_checkpoint_metadata(path):
    try:
        return torch.load(path, map_location="meta", weights_only=True)
    except (UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(f"Could not read checkpoint metadata: {path}") from error


def _tts_metadata(path):
    package = _read_checkpoint_metadata(path)
    if not isinstance(package, dict) or package.get("architecture") != "hsvc_tts":
        raise ValueError(f"Expected an HSTTS checkpoint: {path}")
    metadata = package.get("metadata") or {}
    count = int(package.get("config", {}).get("num_languages", len(SUPPORTED_LANGUAGES)))
    advertised = metadata.get("languages") or SUPPORTED_LANGUAGES
    languages = [lang for lang in SUPPORTED_LANGUAGES[:count] if lang in advertised]
    return metadata, languages


def _decoder_voices(decoder, cache_dir):
    if _uses_builtin_v3(decoder):
        speakers = [dict(voice, languages=list(voice["languages"])) for voice in _v3_catalog()["speakers"]]
        return speakers, max(voice["id"] for voice in speakers) + 1
    from hsvc.vc.model import is_hsvc_checkpoint

    path = resolve_model_path(str(decoder), cache_dir=cache_dir)
    package = _read_checkpoint_metadata(path)
    if not is_hsvc_checkpoint(package):
        raise ValueError(f"Expected a compatible HSVC voice checkpoint: {path}")
    config = package.get("hsvc_config") or package.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"Missing HSVC voice configuration: {path}")
    count = int(config.get("num_speakers", 1))
    speaker_map = package.get("speaker_map") or {str(sid): sid for sid in range(count)}
    speakers = [
        {"id": int(sid), "name": name, "languages": []}
        for name, sid in sorted(speaker_map.items(), key=lambda entry: (int(entry[1]), entry[0]))
    ]
    return speakers, count


def get_tts_options(tts_model=None, hsvc_checkpoint=None, cache_dir=None):
    """Read advertised languages, default speakers and named decoder voices.

    Discovery for the official V3 base uses bundled metadata and works before
    the checkpoint is downloaded.
    """
    if tts_model:
        path = resolve_tts_model_path(tts_model, cache_dir)
        metadata, languages = _tts_metadata(path)
    else:
        path = default_tts_model_path(cache_dir)
        metadata = {"hsvc_variant": "v3"}
        languages = [lang for lang in SUPPORTED_LANGUAGES if lang in _v3_catalog()["default_speakers"]]
    decoder = paired_tts_decoder(metadata, hsvc_checkpoint)
    speakers, count = _decoder_voices(decoder, cache_dir)
    speaker_map = {voice["name"]: voice["id"] for voice in speakers}
    defaults = {
        lang: default_tts_speaker(metadata, lang, decoder, speaker_map, count)
        for lang in languages
    }
    return {
        "tts_model": str(path) if path.is_file() else None,
        "hsvc_decoder": str(decoder),
        "languages": languages,
        "speakers": speakers,
        "default_speakers": defaults,
    }


def builtin_voice_pitch(decoder):
    """Return the pitch priors of the bundled V3 speaker IDs."""
    if not _uses_builtin_v3(decoder):
        return {}
    return {entry["id"]: entry["pitch_hz"] for entry in _v3_catalog()["speakers"] if "pitch_hz" in entry}
