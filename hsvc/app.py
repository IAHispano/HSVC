"""Minimal standalone Gradio web interface for HSVC (Voice Conversion, One-Shot, Multilingual TTS, Training, and Model Tools).

Launch via any of:
    python app.py
    python -m hsvc.app
    hsvc ui --port 7860

Requires the optional ``ui`` extra: ``pip install "hsvc[ui]"`` (or ``pip install gradio``).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

from hsvc import __version__
from hsvc.hub import (
    EMBEDDER_SUBDIRS,
    PRETRAINED_MODELS,
    default_tts_model_path,
    download_hspe,
    download_pretrained,
    download_rmvpe,
    download_swiftf0,
    download_tts_base,
    get_cache_dir,
    load_embedder,
    resolve_model_path,
)
from hsvc.runtime import detect_gpu_environment
from hsvc.tts.catalog import get_tts_options
from hsvc.vc.convert import (
    batch_convert_hsvc_checkpoint,
    convert_hsvc_checkpoint,
    inspect_checkpoint,
)
from hsvc.vc.index import embed_index_into_checkpoint
from hsvc.vc.prepare import F0_METHODS as PREPARE_F0_METHODS

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover - guarded for minimal headless installs
    gr = None  # type: ignore[assignment]
    _GRADIO_IMPORT_ERROR: Optional[Exception] = exc
else:
    _GRADIO_IMPORT_ERROR = None


PRETRAINED_VC_CHOICES = ["v5", "v5-fp16"]
REF_ENCODER_CHOICES = ["v5-ref-encoder-fp16", "v5-ref-encoder", "none"]
SAMPLE_RATE_CHOICES = ["Auto / Native", "48000", "44100", "40000", "32000", "24000", "16000"]
TRAIN_SR_CHOICES = ["auto", "0 (keep base)", "48000", "44100", "40000", "32000", "24000", "16000"]
EMBEDDER_CHOICES = ["auto", *EMBEDDER_SUBDIRS.keys()]
VC_F0_CHOICES = ["hspe", "hspe_fast", "rmvpe"]
TTS_SAMPLE_TEXTS: Dict[str, str] = {
    "en": "Hello! This is HSVC speaking at forty-eight kilohertz with harmonic-spectral synthesis.",
    "es": "¡Hola! Esta es una prueba de síntesis de voz multilingüe con HSVC a cuarenta y ocho kilohercios.",
    "fr": "Bonjour ! Voici un essai de synthèse vocale multilingue avec HSVC en quarante-huit kilohertz.",
    "de": "Hallo! Dies ist ein mehrsprachiger Sprachtest mit HSVC in achtundvierzig Kilohertz.",
    "it": "Ciao! Questa è una prova di sintesi vocale multilingue con HSVC a quarantotto chilohertz.",
    "pt": "Olá! Este é um teste de síntese de voz multilíngue com HSVC em quarenta e oito quilohertz.",
    "zh": "你好，这是使用 HSVC 进行的四十八千赫兹多语言语音合成测试。",
    "ja": "こんにちは。これは四十八キロヘルツの HSVC 多言語音声合成のテストです。",
    "ko": "안녕하세요. 사십팔 킬로헤르츠 HSVC 다국어 음성 합성 테스트입니다.",
}

CUSTOM_CSS = """
.hsvc-shell {
    max-width: 1220px;
    margin: 0 auto;
    gap: 12px !important;
}
.hsvc-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px 20px;
    padding: 16px 20px;
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    background: var(--block-background-fill);
}
.hsvc-brand {
    display: flex;
    align-items: baseline;
    gap: 10px;
    flex-wrap: wrap;
}
.hsvc-title {
    margin: 0;
    font-size: 1.42rem;
    font-weight: 700;
    letter-spacing: -0.025em;
}
.hsvc-ver {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.74rem;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    opacity: 0.9;
}
.hsvc-sub {
    margin: 4px 0 0 0;
    font-size: 0.86rem;
    opacity: 0.72;
}
.hsvc-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
}
.hsvc-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.75rem;
    padding: 5px 10px;
    border-radius: 8px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    white-space: nowrap;
}
.hsvc-topbar {
    padding: 10px 14px !important;
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 10px !important;
    background: var(--block-background-fill) !important;
    align-items: center !important;
}
.hsvc-card {
    padding: 14px 16px !important;
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 12px !important;
    background: var(--block-background-fill) !important;
    gap: 10px !important;
}
.hsvc-sec-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin: 0 0 2px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border-color-primary);
}
.hsvc-sec-title {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.86;
}
.hsvc-sec-hint {
    font-size: 0.78rem;
    opacity: 0.62;
}
.hsvc-subhead {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    opacity: 0.66;
    margin: 6px 0 0 0;
}
.hsvc-guide {
    font-size: 0.82rem;
    line-height: 1.5;
    opacity: 0.78;
}
.hsvc-guide ul {
    margin: 4px 0 0 0;
    padding-left: 18px;
}
.hsvc-guide li {
    margin-bottom: 4px;
}
.hsvc-cta button {
    min-height: 46px !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
}
.hsvc-meta textarea, .hsvc-meta input {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important;
    font-size: 0.80rem !important;
}
.hsvc-inline-note {
    font-size: 0.80rem !important;
    opacity: 0.75 !important;
    margin: 0 !important;
}
"""


def _require_gradio() -> None:
    if gr is None:
        raise ImportError(
            "The HSVC web UI requires Gradio. Install it with:\n"
            "    pip install 'hsvc[ui]'\n"
            "or: pip install gradio"
        ) from _GRADIO_IMPORT_ERROR


def _gradio_major() -> int:
    _require_gradio()
    try:
        return int(str(gr.__version__).split(".", 1)[0])
    except Exception:
        return 4


def _section_header(title: str, hint: str = "") -> str:
    hint_html = f'<span class="hsvc-sec-hint">{hint}</span>' if hint else ""
    return f'<div class="hsvc-sec-head"><span class="hsvc-sec-title">{title}</span>{hint_html}</div>'


def _sub_header(title: str) -> str:
    return f'<div class="hsvc-subhead">{title}</div>'


def _resolve_device_choice(choice: str) -> Optional[str]:
    clean = (choice or "auto").strip().lower()
    return None if clean in ("", "auto") else clean


def _parse_optional_sr(choice: Any) -> Optional[int]:
    if choice is None:
        return None
    s = str(choice).strip()
    if not s or not s[0].isdigit():
        return None
    val = int(s.split()[0])
    return val if val > 0 else None


def _parse_train_sr(choice: Any) -> str:
    s = str(choice or "auto").strip().lower()
    if s.startswith("auto"):
        return "auto"
    if s.startswith("0"):
        return "0"
    return s.split()[0]


def _pick_path(upload_file: Optional[str], text_path: str, default: str = "") -> str:
    if upload_file and str(upload_file).strip():
        return str(upload_file).strip()
    if text_path and str(text_path).strip():
        return str(text_path).strip()
    return default


def _discover_local_checkpoints(search_roots: Tuple[str, ...] = ("logs", "models", "checkpoints", ".")) -> List[str]:
    found: List[str] = []
    seen = set()
    for root in search_roots:
        root_p = Path(root)
        if not root_p.is_dir():
            continue
        max_depth = 1 if root == "." else 3
        for dirpath, dirnames, filenames in os.walk(root_p):
            rel_depth = len(Path(dirpath).relative_to(root_p).parts)
            if rel_depth >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("__pycache__", "venv", ".venv")]
            for fn in sorted(filenames):
                low = fn.lower()
                if not low.endswith(".pth"):
                    continue
                if low.endswith(("_d.pth", "_ref_encoder.pth", "_ref_encoder_fp16.pth")):
                    continue
                p = str(Path(dirpath) / fn)
                if p not in seen:
                    seen.add(p)
                    found.append(p)
    return found[:40]


def _format_speaker_choice(name: str, sid: int, langs: Optional[List[str]] = None) -> str:
    if langs:
        return f"{name} [id={sid}] ({', '.join(langs)})"
    return f"{name} [id={sid}]"


def _parse_speaker_choice(raw: Any) -> str:
    s = str(raw or "0").strip()
    if " [id=" in s:
        return s.split(" [id=", 1)[0].strip()
    return s or "0"


def _hardware_banner_html(cache_dir: Optional[str]) -> str:
    env = detect_gpu_environment()
    cache = get_cache_dir(cache_dir)
    compat = " · AMD compat" if env.is_amd else ""
    return (
        f'<div class="hsvc-header">'
        f'<div>'
        f'<div class="hsvc-brand">'
        f'<p class="hsvc-title">HSVC Studio</p>'
        f'<span class="hsvc-ver">v{__version__}</span>'
        f'</div>'
        f'<p class="hsvc-sub">48 kHz Harmonic-Spectral Voice Conversion · One-Shot Cloning · Multilingual TTS · Standalone Training</p>'
        f'</div>'
        f'<div class="hsvc-pills">'
        f'<span class="hsvc-pill">{env.device_name} · {env.backend_label()}{compat}</span>'
        f'<span class="hsvc-pill">cache: {cache}</span>'
        f'</div>'
        f'</div>'
    )


def _read_audio_any(path: str) -> Tuple[np.ndarray, int]:
    """Read WAV/FLAC/OGG/MP3/M4A via soundfile with torchaudio fallback."""
    try:
        wav, sr = sf.read(path, dtype="float32")
        return np.asarray(wav, dtype=np.float32), int(sr)
    except Exception:
        import torchaudio

        t_wav, sr = torchaudio.load(path)
        wav = t_wav.float().numpy()
        if wav.ndim == 2:
            wav = wav.mean(axis=0)
        return np.ascontiguousarray(wav, dtype=np.float32), int(sr)


def _write_temp_wav(wav: np.ndarray, sr: int, prefix: str = "hsvc_") -> str:
    out_dir = Path(tempfile.gettempdir()) / "hsvc_ui_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=".wav", dir=str(out_dir))
    os.close(fd)
    pcm = np.clip(np.rint(np.asarray(wav, dtype=np.float32) * 32768.0), -32768, 32767).astype(np.int16)
    sf.write(path, pcm, int(sr), subtype="PCM_16")
    return path


class _RuntimeManager:
    """Thread-safe cache for active VC/TTS pipelines and background training subprocesses."""

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._vc_key: Optional[Tuple[Any, ...]] = None
        self._vc_pipe: Any = None
        self._vc_mutated: bool = False
        self._oneshot_sig: Optional[Tuple[Any, ...]] = None
        self._tts_key: Optional[Tuple[Any, ...]] = None
        self._tts_pipe: Any = None
        self._proc_lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen[str]] = None

    def clear_models(self) -> str:
        with self._lock:
            self._vc_pipe = None
            self._vc_key = None
            self._vc_mutated = False
            self._oneshot_sig = None
            self._tts_pipe = None
            self._tts_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return "Cleared cached VC/TTS models and released GPU memory."

    def get_vc_pipeline(
        self,
        model_path: str,
        *,
        device: Optional[str],
        embedder_name: str,
        f0_method: str,
        target_sr: Optional[int],
        ref_encoder: str,
        index_path: str,
    ):
        from hsvc.vc.pipeline import HSVCPipeline

        resolved_ref_enc: Optional[str] = None
        ref_clean = (ref_encoder or "").strip()
        if ref_clean and ref_clean.lower() != "none":
            if os.path.isfile(ref_clean):
                resolved_ref_enc = ref_clean
            elif ref_clean in PRETRAINED_MODELS:
                resolved_ref_enc = download_pretrained(ref_clean, cache_dir=self.cache_dir)
            else:
                raise FileNotFoundError(f"Reference encoder not found: '{ref_clean}'")

        idx_clean = (index_path or "").strip()
        if idx_clean and not os.path.isfile(idx_clean):
            raise FileNotFoundError(f"External FAISS index not found: '{idx_clean}'")

        key = (
            model_path,
            device or "auto",
            embedder_name,
            f0_method,
            target_sr,
            resolved_ref_enc or "",
            idx_clean,
        )
        with self._lock:
            if self._vc_pipe is not None and self._vc_key == key and not self._vc_mutated:
                return self._vc_pipe
            self._tts_pipe = None
            self._tts_key = None
            self._vc_pipe = None
            self._vc_key = None
            self._vc_mutated = False
            self._oneshot_sig = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            pipe = HSVCPipeline(
                model_path=model_path,
                device=device,
                embedder_name=embedder_name,
                f0_method=f0_method,
                index_path=idx_clean or None,
                target_sr=target_sr,
                ref_encoder_path=resolved_ref_enc,
                cache_dir=self.cache_dir,
            )
            self._vc_pipe = pipe
            self._vc_key = key
            self._vc_mutated = False
            return pipe

    def ensure_oneshot(
        self,
        pipe: Any,
        ref_audio: str,
        *,
        streaming: bool,
        adapt_steps: int,
        use_film_lora: bool,
        lora_rank: int,
    ) -> float:
        st = os.stat(ref_audio)
        sig = (
            self._vc_key,
            os.path.abspath(ref_audio),
            st.st_size,
            st.st_mtime_ns,
            bool(streaming),
            int(adapt_steps),
            bool(use_film_lora),
            int(lora_rank),
        )
        t0 = time.perf_counter()
        with self._lock:
            if self._oneshot_sig == sig and pipe._cached_ref_timbre is not None:
                return 0.0
            ref_wav, ref_sr = _read_audio_any(ref_audio)
            pipe.set_oneshot_reference(
                (ref_wav, ref_sr),
                inject_sid=(0 if streaming else None),
                adapt_steps=int(adapt_steps),
                use_film_lora=bool(use_film_lora),
                lora_rank=int(lora_rank),
            )
            self._oneshot_sig = sig
            if int(adapt_steps) > 0 and bool(use_film_lora):
                self._vc_mutated = True
        return time.perf_counter() - t0

    def get_tts_pipeline(
        self,
        *,
        tts_model: Optional[str],
        hsvc_checkpoint: Optional[str],
        device: Optional[str],
        target_sr: Optional[int],
        use_phonemizer: Optional[bool],
        ref_encoder: str,
        style_lora: str,
        embedder_name: str,
    ):
        from hsvc.tts import HSVCTTSPipeline

        resolved_ref_enc: Optional[str] = None
        ref_clean = (ref_encoder or "").strip()
        if ref_clean and ref_clean.lower() != "none":
            if os.path.isfile(ref_clean):
                resolved_ref_enc = ref_clean
            elif ref_clean in PRETRAINED_MODELS:
                resolved_ref_enc = download_pretrained(ref_clean, cache_dir=self.cache_dir)
            else:
                raise FileNotFoundError(f"Reference encoder not found: '{ref_clean}'")

        lora_clean = (style_lora or "").strip()
        if lora_clean and not os.path.isfile(lora_clean):
            raise FileNotFoundError(f"Style LoRA checkpoint not found: '{lora_clean}'")

        key = (
            tts_model or "",
            hsvc_checkpoint or "",
            device or "auto",
            target_sr,
            use_phonemizer,
            resolved_ref_enc or "",
            lora_clean,
            embedder_name,
        )
        with self._lock:
            if self._tts_pipe is not None and self._tts_key == key:
                return self._tts_pipe
            self._vc_pipe = None
            self._vc_key = None
            self._vc_mutated = False
            self._oneshot_sig = None
            self._tts_pipe = None
            self._tts_key = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            pipe = HSVCTTSPipeline(
                tts_model=tts_model or None,
                hsvc_checkpoint=hsvc_checkpoint or None,
                device=device,
                target_sr=target_sr,
                use_phonemizer=use_phonemizer,
                ref_encoder_path=resolved_ref_enc,
                embedder_name=embedder_name,
                cache_dir=self.cache_dir,
            )
            if lora_clean:
                pipe.load_style_lora(lora_clean)
            self._tts_pipe = pipe
            self._tts_key = key
            return pipe

    def run_cli_stream(self, argv: List[str], extra_env: Optional[Dict[str, str]] = None) -> Generator[str, None, None]:
        with self._proc_lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                yield "Another prepare/training process is already running. Stop it first before starting a new job."
                return

        self.clear_models()

        cmd = [sys.executable, "-m", "hsvc.cli", *argv]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if self.cache_dir:
            env["HSVC_CACHE_DIR"] = self.cache_dir
        if extra_env:
            env.update(extra_env)

        lines: List[str] = [f"$ {' '.join(cmd)}", ""]
        yield "\n".join(lines)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        with self._proc_lock:
            self._active_proc = proc

        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                lines.append(raw.rstrip("\r\n"))
                if len(lines) > 400:
                    lines = lines[:2] + ["... (earlier lines trimmed) ..."] + lines[-350:]
                yield "\n".join(lines)
            code = proc.wait()
            lines.append("")
            lines.append(f"[Process exited with code {code}]")
            yield "\n".join(lines)
        finally:
            with self._proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None

    def stop_active_process(self) -> str:
        with self._proc_lock:
            proc = self._active_proc
        if proc is None or proc.poll() is not None:
            return "No active background job."
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        return "Stopped active prepare/training process."


def _load_speaker_choices(model_spec: str, cache_dir: Optional[str]) -> Tuple[List[str], str, str]:
    """Return ``(choices, default_choice, status_note)`` for a checkpoint without loading full weights onto GPU."""
    spec = (model_spec or "v5").strip()
    try:
        if spec in ("v5", "v5-fp16"):
            opts = get_tts_options(hsvc_checkpoint=spec, cache_dir=cache_dir)
            choices = [
                _format_speaker_choice(v["name"], int(v["id"]), v.get("languages"))
                for v in opts["speakers"]
            ]
            default = choices[0] if choices else "0"
            return choices, default, f"Loaded {len(choices)} built-in V5 speakers (weights download automatically on first run)."
        info = inspect_checkpoint(spec, cache_dir=cache_dir)
        resolved = resolve_model_path(spec, cache_dir=cache_dir)
        pkg = torch.load(resolved, map_location="cpu", weights_only=True)
        smap = pkg.get("speaker_map") or {str(i): i for i in range(max(1, info["num_speaker_slots"]))}
        choices = [
            _format_speaker_choice(name, int(sid))
            for name, sid in sorted(smap.items(), key=lambda kv: (int(kv[1]), str(kv[0])))
        ]
        idx_note = ""
        if "embedded_index" in info:
            ei = info["embedded_index"]
            idx_note = f" · embedded index: {ei['num_vectors']:,} {ei['quant'].upper()} centroids ({ei['size_mb']:.2f} MB)"
        note = (
            f"{info['architecture']} ({info['version']}) · {info['sample_rate']} Hz · "
            f"{info['params_m']:.2f}M · embedder={info['embedder_model']} · "
            f"{len(choices)} speaker(s){idx_note}"
        )
        return choices, (choices[0] if choices else "0"), note
    except Exception as exc:
        return ["0"], "0", f"Could not inspect '{spec}': {exc}"


def _format_checkpoint_markdown(info: Dict[str, Any]) -> str:
    rows = [
        ("Path", f"`{info['path']}`"),
        ("Architecture / Version", f"`{info['architecture']}` (`{info['version']}`)"),
        ("Sample Rate", f"`{info['sample_rate']} Hz` (ref `{info['ref_sample_rate']} Hz`, label `{info['sr_label']}`)"),
        ("Parameters / Precision / Size", f"`{info['params_m']:.2f}M` ({info['num_params']:,}) · `{', '.join(info['dtypes'])}` · `{info['size_mb']:.2f} MB`"),
        ("Speech Embedder", f"`{info['embedder_model']}` · `use_spec_res={info['use_spec_res']}`"),
        ("Speakers", f"`{info['num_named_speakers']}` named / `{info['num_speaker_slots']}` slots"),
    ]
    for k in ("model_name", "epoch", "step", "dataset_length", "creation_date", "author", "info"):
        if k in info and info[k] not in (None, ""):
            rows.append((k, f"`{info[k]}`"))
    if "embedded_index" in info:
        ei = info["embedded_index"]
        rows.append(
            (
                "Embedded Native Index",
                f"`{ei['num_vectors']:,}` `{ei['quant'].upper()}` centroids "
                f"(`{ei['size_mb']:.2f} MB`, dim `{ei['dim']}`, source frames `{ei['num_source_frames']:,}`)",
            )
        )
    else:
        rows.append(("Embedded Native Index", "None"))
    if info.get("speakers_preview"):
        preview = ", ".join(info["speakers_preview"][:12])
        more = f" (+{info['num_named_speakers'] - 12} more)" if info["num_named_speakers"] > 12 else ""
        rows.append(("Speaker Preview", f"{preview}{more}"))

    lines = ["| Field | Value |", "| :--- | :--- |"]
    for k, v in rows:
        lines.append(f"| **{k}** | {v} |")
    return "\n".join(lines)


def build_app(cache_dir: Optional[str] = None):
    """Construct and return the standalone single-file HSVC Gradio ``Blocks`` interface."""
    _require_gradio()

    mgr = _RuntimeManager(cache_dir=cache_dir)
    local_ckpts = _discover_local_checkpoints()
    vc_model_choices = PRETRAINED_VC_CHOICES + [p for p in local_ckpts if p not in PRETRAINED_VC_CHOICES]
    init_vc_speakers, init_vc_spk_default, _ = _load_speaker_choices("v5", cache_dir)

    try:
        tts_opts = get_tts_options(cache_dir=cache_dir)
    except Exception:
        tts_opts = {
            "languages": list(TTS_SAMPLE_TEXTS.keys()),
            "speakers": [{"id": 0, "name": "0", "languages": []}],
            "default_speakers": {k: "0" for k in TTS_SAMPLE_TEXTS},
        }
    tts_languages = tts_opts["languages"] or list(TTS_SAMPLE_TEXTS.keys())
    tts_default_map: Dict[str, str] = dict(tts_opts.get("default_speakers") or {})
    tts_speaker_choices = [
        _format_speaker_choice(v["name"], int(v["id"]), v.get("languages"))
        for v in tts_opts.get("speakers", [])
    ] or ["0"]

    def _default_tts_choice_for_lang(lang: str, choices: List[str], defaults: Dict[str, str]) -> str:
        target = defaults.get(lang, "")
        if target:
            for c in choices:
                if _parse_speaker_choice(c) == target:
                    return c
        return choices[0] if choices else "0"

    init_tts_lang = "en" if "en" in tts_languages else tts_languages[0]
    init_tts_speaker = _default_tts_choice_for_lang(init_tts_lang, tts_speaker_choices, tts_default_map)

    theme = gr.themes.Monochrome(
        primary_hue="neutral",
        secondary_hue="slate",
        radius_size="md",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )

    blocks_kwargs: Dict[str, Any] = {"title": f"HSVC v{__version__}"}
    if _gradio_major() < 6:
        blocks_kwargs["theme"] = theme
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        demo._hsvc_theme = theme  # type: ignore[attr-defined]
        demo._hsvc_css = CUSTOM_CSS  # type: ignore[attr-defined]

        with gr.Column(elem_classes=["hsvc-shell"]):
            gr.HTML(_hardware_banner_html(cache_dir))

            with gr.Row(equal_height=True, elem_classes=["hsvc-topbar"]):
                global_device = gr.Dropdown(
                    choices=["auto", "cuda", "cpu", "mps"],
                    value="auto",
                    label="Compute Device",
                    info="auto picks CUDA / ROCm GPU when available, else MPS or CPU.",
                    scale=2,
                    min_width=170,
                )
                vram_status = gr.Textbox(
                    value="Idle — models download and load on first run, then stay cached for fast reruns.",
                    label="Session Status",
                    info="Switching between VC and TTS automatically evicts the previous pipeline to save VRAM.",
                    interactive=False,
                    scale=5,
                )
                free_vram_btn = gr.Button(
                    "Free VRAM Cache",
                    variant="secondary",
                    scale=1,
                    min_width=155,
                )

            free_vram_btn.click(fn=mgr.clear_models, outputs=vram_status)

            with gr.Tabs():
                # =====================================================================
                # TAB 1: VOICE CONVERSION (Speaker / Fine-Tuned / One-Shot / Batch)
                # =====================================================================
                with gr.Tab("Voice Conversion"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=7):
                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("1. Mode & Source Audio", "Speech or singing · single clip or batch folder"))
                                with gr.Row():
                                    vc_voice_mode = gr.Radio(
                                        choices=["Speaker / Fine-Tuned", "One-Shot (Reference Audio)"],
                                        value="Speaker / Fine-Tuned",
                                        label="Voice Source",
                                        info="Use a pretrained/fine-tuned checkpoint speaker, or clone an unseen voice from 3–30 s of reference audio.",
                                    )
                                    vc_input_mode = gr.Radio(
                                        choices=["Single Audio", "Batch Folder"],
                                        value="Single Audio",
                                        label="Input Type",
                                        info="Convert one uploaded/recorded clip or every audio file inside a folder.",
                                    )

                                vc_input_audio = gr.Audio(
                                    label="Source Audio (upload WAV/FLAC/MP3/OGG/M4A or record via microphone)",
                                    type="filepath",
                                    sources=["upload", "microphone"],
                                )
                                with gr.Row(visible=False) as vc_batch_row:
                                    vc_batch_in = gr.Textbox(
                                        label="Input Audio Folder",
                                        placeholder="/path/to/input_clips",
                                        info="Recursively converts all WAV, FLAC, OGG, MP3, and M4A files.",
                                    )
                                    vc_batch_out = gr.Textbox(
                                        label="Output Folder",
                                        placeholder="/path/to/converted_clips",
                                        info="Preserves subfolder structure as PCM-16 WAV files.",
                                    )

                                with gr.Column(visible=False) as vc_oneshot_group:
                                    gr.HTML(_sub_header("One-Shot Reference & Test-Time Adaptation"))
                                    vc_ref_audio = gr.Audio(
                                        label="Target Reference Clip (3–30 s clean speech or singing of the target voice)",
                                        type="filepath",
                                        sources=["upload", "microphone"],
                                    )
                                    with gr.Row():
                                        vc_ref_encoder = gr.Dropdown(
                                            choices=REF_ENCODER_CHOICES,
                                            value="v5-ref-encoder-fp16",
                                            allow_custom_value=True,
                                            label="Reference Encoder",
                                            info="Extracts global timbre + 16 prototype tokens. v5-ref-encoder-fp16 is 5 MB.",
                                        )
                                        vc_adapt_steps = gr.Slider(
                                            0,
                                            120,
                                            value=0,
                                            step=10,
                                            label="Test-Time Adapt Steps",
                                            info="0 = instant zero-shot; 60 (≈6 s on GPU) optimizes a 17 KB timbre slot for closer similarity.",
                                        )
                                    with gr.Row():
                                        vc_adapt_lora = gr.Checkbox(
                                            value=False,
                                            label="Adapt Mergeable FiLM-LoRA",
                                            info="Also adapts lightweight FiLM conditioning layers during test-time adaptation.",
                                        )
                                        vc_adapt_lora_rank = gr.Slider(
                                            2,
                                            32,
                                            value=8,
                                            step=2,
                                            label="FiLM-LoRA Rank",
                                            info="Higher rank increases adaptation capacity (8 is the default sweet spot).",
                                        )

                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("2. Model & Target Voice", "Pretrained V5 base or any custom fine-tuned .pth"))
                                with gr.Row(equal_height=True):
                                    vc_model_select = gr.Dropdown(
                                        choices=vc_model_choices,
                                        value="v5",
                                        allow_custom_value=True,
                                        label="HSVC Checkpoint",
                                        info="Pick v5 (FP32, 83 MB), v5-fp16 (42 MB), or type/select a local .pth checkpoint path.",
                                        scale=4,
                                    )
                                    vc_refresh_spk_btn = gr.Button("Inspect & Refresh", scale=1, min_width=145)
                                with gr.Accordion("Upload Local .pth Checkpoint", open=False):
                                    vc_model_upload = gr.File(
                                        label="Drag & drop a fine-tuned HSVC .pth checkpoint (overrides dropdown path)",
                                        file_types=[".pth", ".pt"],
                                        type="filepath",
                                    )
                                vc_model_note = gr.Markdown(
                                    value="Active preset: `v5` (48 kHz · 21.8M · SpIn v2 · auto-downloads on first run).",
                                    elem_classes=["hsvc-inline-note"],
                                )
                                with gr.Row():
                                    vc_speaker = gr.Dropdown(
                                        choices=init_vc_speakers,
                                        value=init_vc_spk_default,
                                        allow_custom_value=True,
                                        label="Target Speaker",
                                        info="Speaker name or numeric ID stored in the checkpoint's speaker map.",
                                        scale=3,
                                    )
                                    vc_target_sr = gr.Dropdown(
                                        choices=SAMPLE_RATE_CHOICES,
                                        value="Auto / Native",
                                        label="Output Sample Rate",
                                        info="Zero-shot multi-rate adaptation (16–48 kHz) from a single 48 kHz model.",
                                        scale=2,
                                    )

                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("3. Voice & Retrieval Controls", "Pitch, register matching, and feature index blending"))
                                with gr.Row():
                                    vc_pitch = gr.Slider(
                                        -24.0,
                                        24.0,
                                        value=0.0,
                                        step=0.5,
                                        label="Pitch Shift (semitones)",
                                        info="Transpose output pitch (-12 = octave down, +12 = octave up).",
                                    )
                                    vc_auto_pitch = gr.Slider(
                                        0.0,
                                        1.0,
                                        value=0.0,
                                        step=0.05,
                                        label="Auto-Pitch Strength",
                                        info="Shifts source median pitch toward the One-Shot reference (speech only; keep 0 for singing).",
                                    )
                                with gr.Row():
                                    vc_index_rate = gr.Slider(
                                        0.0,
                                        1.0,
                                        value=0.0,
                                        step=0.05,
                                        label="Feature Index Rate",
                                        info="Blends content toward the checkpoint's embedded index or external .index (0.3–0.75 for fine-tuned voices).",
                                    )
                                    vc_adaptive_index = gr.Checkbox(
                                        value=True,
                                        label="Adaptive Cosine + Voiced-Gated Index",
                                        info="Gates retrieval by cosine similarity & voicing to protect cross-lingual diction and consonants.",
                                    )

                            with gr.Accordion("Advanced VC Settings (Pitch, Streaming, Artifacts & Cleanup)", open=False):
                                gr.HTML(_sub_header("Feature Extraction & External Index"))
                                with gr.Row():
                                    vc_f0_method = gr.Dropdown(
                                        choices=VC_F0_CHOICES,
                                        value="hspe",
                                        label="Pitch Extractor (F0)",
                                        info="hspe = best offline accuracy · hspe_fast = low-latency causal · rmvpe = classic fallback.",
                                    )
                                    vc_embedder = gr.Dropdown(
                                        choices=EMBEDDER_CHOICES,
                                        value="auto",
                                        allow_custom_value=True,
                                        label="Speech Embedder",
                                        info="auto matches the checkpoint's trained embedder (spin-v2 on V5).",
                                    )
                                with gr.Row():
                                    vc_index_file = gr.File(
                                        label="External FAISS .index File (optional override)",
                                        file_types=[".index"],
                                        type="filepath",
                                    )
                                    vc_index_path = gr.Textbox(
                                        label="External .index Path",
                                        placeholder="Leave blank to use built-in embedded checkpoint index",
                                        info="Only needed for legacy checkpoints without an embedded index.",
                                    )

                                gr.HTML(_sub_header("Real-Time Streaming Simulation"))
                                with gr.Row():
                                    vc_streaming = gr.Checkbox(
                                        value=False,
                                        label="Streaming Mode",
                                        info="Processes audio in bounded chunks to simulate real-time live conversion.",
                                    )
                                    vc_stateful = gr.Checkbox(
                                        value=True,
                                        label="V5 Ring-Buffer Stateful Streamer",
                                        info="Uses StatefulHSVCStreamer (≤47.5 ms lookahead, lower VRAM, 3.7× faster on CPU).",
                                    )
                                    vc_chunk_frames = gr.Slider(
                                        2,
                                        32,
                                        value=8,
                                        step=1,
                                        label="Chunk Size (×10 ms)",
                                        info="Hop per streaming chunk (4 = 40 ms, 8 = 80 ms).",
                                    )

                                gr.HTML(_sub_header("Harmonic-Spectral Synthesis & Quality"))
                                with gr.Row():
                                    vc_noise_scale = gr.Slider(
                                        0.0,
                                        2.0,
                                        value=1.0,
                                        step=0.05,
                                        label="Aperiodic Noise Scale",
                                        info="Controls breath & unvoiced excitation level (1.0 = natural).",
                                    )
                                    vc_reduce_artifacts = gr.Checkbox(
                                        value=True,
                                        label="Reduce Artifacts",
                                        info="Suppresses high-note buzz, sub-bass rumble, and spectral transients.",
                                    )
                                with gr.Row():
                                    vc_bb_guard = gr.Checkbox(
                                        value=True,
                                        label="Broadband Noise Guard",
                                        info="Prevents formant ringing on pink/room background noise.",
                                    )
                                    vc_tta2x = gr.Checkbox(
                                        value=False,
                                        label="2× Half-Stride TTA (Offline)",
                                        info="Runs a 10 ms shifted embedder pass for sharper consonants (~2× embedder time).",
                                    )

                                gr.HTML(_sub_header("Loudness Matching & Audio Cleanup"))
                                with gr.Row():
                                    vc_match_lufs = gr.Checkbox(
                                        value=False,
                                        label="Match Input Loudness (LUFS)",
                                        info="Matches output integrated loudness to source audio with peak protection.",
                                    )
                                    vc_min_lufs = gr.Slider(
                                        -30.0,
                                        -10.0,
                                        value=-18.0,
                                        step=0.5,
                                        label="Min Loudness Floor (LUFS)",
                                        info="Raises very quiet inputs up to this floor when loudness matching is active.",
                                    )
                                with gr.Row():
                                    vc_cleanup_mode = gr.Dropdown(
                                        choices=["off", "light", "speech"],
                                        value="off",
                                        label="Denoiser Mode",
                                        info="off = untouched · light = gentle FFmpeg denoise · speech = stronger vocal denoise.",
                                    )
                                    vc_cleanup_strength = gr.Slider(
                                        1.0,
                                        30.0,
                                        value=12.0,
                                        step=1.0,
                                        label="Denoiser Strength (dB)",
                                        info="Maximum attenuation applied by the denoiser.",
                                    )
                                with gr.Row():
                                    vc_cleanup_stage = gr.Dropdown(
                                        choices=["input", "output", "both"],
                                        value="input",
                                        label="Denoiser Stage",
                                        info="Clean before conversion (input), after synthesis (output), or both.",
                                    )
                                    vc_noise_gate = gr.Slider(
                                        -100.0,
                                        -20.0,
                                        value=-100.0,
                                        step=1.0,
                                        label="Soft Noise Gate (dB)",
                                        info="Attenuates background hiss below this threshold (-100 disables).",
                                    )

                        with gr.Column(scale=5):
                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("Output & Telemetry", "Run conversion and inspect speed / active settings"))
                                with gr.Row(elem_classes=["hsvc-cta"]):
                                    vc_run_btn = gr.Button("Convert Voice", variant="primary")
                                vc_output_audio = gr.Audio(label="Converted Audio (48 kHz or selected rate)", type="filepath")
                                vc_output_info = gr.Textbox(
                                    label="Conversion Report",
                                    info="Shows active mode, sample rate, embedder, index status, and real-time speed factor.",
                                    lines=7,
                                    interactive=False,
                                    elem_classes=["hsvc-meta"],
                                )

                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("Quick Guide", "Recommended defaults"))
                                gr.HTML(
                                    '<div class="hsvc-guide"><ul>'
                                    '<li><strong>Pretrained V5:</strong> Try any of the 597 built-in multilingual speakers immediately with zero setup.</li>'
                                    '<li><strong>Fine-Tuned Voice:</strong> Load your <code>.pth</code> checkpoint and set <strong>Index Rate</strong> to <code>0.30–0.75</code> — HSVC automatically uses its built-in embedded index.</li>'
                                    '<li><strong>One-Shot Cloning:</strong> Supply a clean 3–30 s clip. Set <strong>Test-Time Adapt Steps</strong> to <code>60</code> for higher similarity, and <strong>Auto-Pitch</strong> to <code>0.8</code> for speech.</li>'
                                    '<li><strong>Singing:</strong> Keep <strong>Auto-Pitch</strong> at <code>0</code> and use <code>hspe</code> pitch tracking.</li>'
                                    '</ul></div>'
                                )

                    def _on_vc_mode_change(voice_mode: str, input_mode: str):
                        is_os = voice_mode == "One-Shot (Reference Audio)"
                        is_batch = input_mode == "Batch Folder"
                        return (
                            gr.update(visible=not is_batch),
                            gr.update(visible=is_batch),
                            gr.update(visible=is_os),
                            gr.update(visible=not is_os),
                        )

                    vc_voice_mode.change(
                        fn=_on_vc_mode_change,
                        inputs=[vc_voice_mode, vc_input_mode],
                        outputs=[vc_input_audio, vc_batch_row, vc_oneshot_group, vc_speaker],
                    )
                    vc_input_mode.change(
                        fn=_on_vc_mode_change,
                        inputs=[vc_voice_mode, vc_input_mode],
                        outputs=[vc_input_audio, vc_batch_row, vc_oneshot_group, vc_speaker],
                    )

                    def _refresh_vc_speakers(model_select: str, model_upload: Optional[str]):
                        spec = _pick_path(model_upload, model_select, "v5")
                        choices, default, note = _load_speaker_choices(spec, cache_dir)
                        local = _discover_local_checkpoints()
                        model_opts = PRETRAINED_VC_CHOICES + [p for p in local if p not in PRETRAINED_VC_CHOICES]
                        if spec not in model_opts:
                            model_opts.append(spec)
                        return (
                            gr.update(choices=model_opts, value=spec),
                            gr.update(choices=choices, value=default),
                            note,
                        )

                    vc_refresh_spk_btn.click(
                        fn=_refresh_vc_speakers,
                        inputs=[vc_model_select, vc_model_upload],
                        outputs=[vc_model_select, vc_speaker, vc_model_note],
                    )
                    vc_model_upload.change(
                        fn=_refresh_vc_speakers,
                        inputs=[vc_model_select, vc_model_upload],
                        outputs=[vc_model_select, vc_speaker, vc_model_note],
                    )

                    def _run_vc(
                        voice_mode: str,
                        input_mode: str,
                        input_audio: Optional[str],
                        batch_in: str,
                        batch_out: str,
                        ref_audio: Optional[str],
                        ref_encoder: str,
                        adapt_steps: int,
                        adapt_lora: bool,
                        adapt_lora_rank: int,
                        model_select: str,
                        model_upload: Optional[str],
                        speaker_raw: str,
                        target_sr_raw: str,
                        pitch: float,
                        auto_pitch: float,
                        index_rate: float,
                        adaptive_index: bool,
                        f0_method: str,
                        embedder: str,
                        index_file: Optional[str],
                        index_path: str,
                        streaming: bool,
                        stateful: bool,
                        chunk_frames: int,
                        noise_scale: float,
                        reduce_artifacts: bool,
                        bb_guard: bool,
                        tta2x: bool,
                        match_lufs: bool,
                        min_lufs: float,
                        cleanup_mode: str,
                        cleanup_strength: float,
                        cleanup_stage: str,
                        noise_gate: float,
                        device_choice: str,
                    ):
                        model_spec = _pick_path(model_upload, model_select, "v5")
                        idx_spec = _pick_path(index_file, index_path, "")
                        target_sr = _parse_optional_sr(target_sr_raw)
                        dev = _resolve_device_choice(device_choice)
                        is_oneshot = voice_mode == "One-Shot (Reference Audio)"
                        is_batch = input_mode == "Batch Folder"

                        if is_oneshot and not ref_audio:
                            raise gr.Error("One-Shot mode requires a 3–30 s target reference audio clip.")
                        if is_oneshot and (not ref_encoder or ref_encoder.strip().lower() == "none"):
                            raise gr.Error("Select a Reference Encoder preset (e.g. v5-ref-encoder-fp16) or .pth path for One-Shot mode.")
                        if not is_batch and not input_audio:
                            raise gr.Error("Upload or record a source audio clip first.")
                        if is_batch and (not batch_in.strip() or not batch_out.strip()):
                            raise gr.Error("Provide both Input Folder and Output Folder for Batch Folder mode.")

                        t_load = time.perf_counter()
                        pipe = mgr.get_vc_pipeline(
                            model_spec,
                            device=dev,
                            embedder_name=embedder,
                            f0_method=f0_method,
                            target_sr=target_sr,
                            ref_encoder=(ref_encoder if is_oneshot else "none"),
                            index_path=idx_spec,
                        )
                        load_sec = time.perf_counter() - t_load

                        adapt_sec = 0.0
                        if is_oneshot:
                            assert ref_audio is not None
                            adapt_sec = mgr.ensure_oneshot(
                                pipe,
                                ref_audio,
                                streaming=streaming,
                                adapt_steps=int(adapt_steps),
                                use_film_lora=bool(adapt_lora),
                                lora_rank=int(adapt_lora_rank),
                            )

                        speaker_id = "oneshot" if is_oneshot else _parse_speaker_choice(speaker_raw)
                        common_kwargs = dict(
                            pitch_shift=float(pitch),
                            index_rate=0.0 if is_oneshot else float(index_rate),
                            adaptive_index=bool(adaptive_index),
                            auto_pitch=float(auto_pitch),
                            noise_scale=float(noise_scale),
                            reduce_artifacts=bool(reduce_artifacts),
                            broadband_noise_guard=bool(bb_guard),
                            streaming=bool(streaming),
                            stateful_streaming=bool(stateful),
                            chunk_frames=int(chunk_frames),
                            cleanup_mode=cleanup_mode,
                            cleanup_strength=float(cleanup_strength),
                            cleanup_stage=cleanup_stage,
                            noise_gate_db=float(noise_gate),
                            tta2x=bool(tta2x) and not bool(streaming),
                            match_loudness=bool(match_lufs),
                            min_loudness_lufs=float(min_lufs),
                        )

                        t_run = time.perf_counter()
                        if is_batch:
                            outs = pipe.convert_directory(
                                batch_in.strip(),
                                batch_out.strip(),
                                speaker_id=speaker_id,
                                **common_kwargs,
                            )
                            elapsed = time.perf_counter() - t_run
                            preview_audio = outs[0] if outs else None
                            report = "\n".join(
                                [
                                    f"Mode         : Batch · {voice_mode} ({len(outs)} file(s))",
                                    f"Model        : {pipe.model_path}",
                                    f"Sample Rate  : {pipe.sr} Hz · F0={pipe.f0_method} · Embedder={pipe.embedder_name}",
                                    f"Output Dir   : {os.path.abspath(batch_out.strip())}",
                                    f"Elapsed      : {elapsed:.2f} s (load {load_sec:.2f} s)",
                                ]
                            )
                            return preview_audio, report

                        assert input_audio is not None
                        wav_in, sr_in = _read_audio_any(input_audio)
                        out_wav = pipe.convert_array(
                            wav_in,
                            int(sr_in),
                            speaker_id=speaker_id,
                            **common_kwargs,
                        )
                        elapsed = time.perf_counter() - t_run
                        out_path = _write_temp_wav(out_wav, pipe.sr, prefix="hsvc_vc_")
                        dur = len(out_wav) / float(pipe.sr)
                        rtf = dur / max(elapsed, 1e-6)
                        idx_mode = (
                            "external FAISS"
                            if pipe.faiss_index is not None
                            else ("embedded native" if pipe.embedded_index is not None else "none")
                        )
                        lines = [
                            f"Mode         : {voice_mode} ({'streaming' if streaming else 'offline'})",
                            f"Model        : {os.path.basename(pipe.model_path)} ({pipe.sr} Hz · {pipe.device})",
                            f"Speaker      : {speaker_id} · F0={pipe.f0_method} · Embedder={pipe.embedder_name}",
                            f"Index        : {idx_mode} (rate={common_kwargs['index_rate']:.2f}, adaptive={adaptive_index})",
                            f"Duration     : {dur:.2f} s · Infer={elapsed:.2f} s ({rtf:.1f}× RT) · Load={load_sec:.2f} s",
                        ]
                        if is_oneshot and adapt_steps > 0:
                            lines.append(
                                f"One-Shot Adp : {int(adapt_steps)} steps (FiLM-LoRA={adapt_lora}) in {adapt_sec:.2f} s"
                            )
                        return out_path, "\n".join(lines)

                    vc_run_btn.click(
                        fn=_run_vc,
                        inputs=[
                            vc_voice_mode,
                            vc_input_mode,
                            vc_input_audio,
                            vc_batch_in,
                            vc_batch_out,
                            vc_ref_audio,
                            vc_ref_encoder,
                            vc_adapt_steps,
                            vc_adapt_lora,
                            vc_adapt_lora_rank,
                            vc_model_select,
                            vc_model_upload,
                            vc_speaker,
                            vc_target_sr,
                            vc_pitch,
                            vc_auto_pitch,
                            vc_index_rate,
                            vc_adaptive_index,
                            vc_f0_method,
                            vc_embedder,
                            vc_index_file,
                            vc_index_path,
                            vc_streaming,
                            vc_stateful,
                            vc_chunk_frames,
                            vc_noise_scale,
                            vc_reduce_artifacts,
                            vc_bb_guard,
                            vc_tta2x,
                            vc_match_lufs,
                            vc_min_lufs,
                            vc_cleanup_mode,
                            vc_cleanup_strength,
                            vc_cleanup_stage,
                            vc_noise_gate,
                            global_device,
                        ],
                        outputs=[vc_output_audio, vc_output_info],
                    )

                # =====================================================================
                # TAB 2: MULTILINGUAL TTS (HSTTS)
                # =====================================================================
                with gr.Tab("Multilingual TTS (HSTTS)"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=7):
                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("1. Text & Language", "9-language eSpeak-IPA OT-CFM driving HSVC V5 at 48 kHz"))
                                tts_mode = gr.Radio(
                                    choices=[
                                        "Built-in V5 Voices",
                                        "Custom HSVC Voice Checkpoint",
                                        "One-Shot TTS (Reference Audio)",
                                    ],
                                    value="Built-in V5 Voices",
                                    label="Voice Mode",
                                    info="Synthesize with official V5 speakers, reuse any fine-tuned HSVC voice checkpoint, or clone from a 3–10 s clip.",
                                )
                                tts_text = gr.Textbox(
                                    label="Text Prompt",
                                    value=TTS_SAMPLE_TEXTS.get(init_tts_lang, TTS_SAMPLE_TEXTS["en"]),
                                    lines=4,
                                    placeholder="Enter text in any supported language...",
                                    info="Punctuation controls phrasing and pauses.",
                                )
                                with gr.Row(equal_height=True):
                                    tts_lang = gr.Dropdown(
                                        choices=tts_languages,
                                        value=init_tts_lang,
                                        label="Language",
                                        info="Selects eSpeak phonemizer rules and per-language duration prior.",
                                        scale=2,
                                        min_width=140,
                                    )
                                    tts_sample_btn = gr.Button("Insert Sample Text", scale=1, min_width=165)

                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("2. Voice Identity", "Target speaker, custom HSVC decoder, or reference clip"))
                                tts_speaker = gr.Dropdown(
                                    choices=tts_speaker_choices,
                                    value=init_tts_speaker,
                                    allow_custom_value=True,
                                    label="Target Speaker",
                                    info="Auto-selects a matched native speaker when changing language in Built-in mode.",
                                )
                                with gr.Column(visible=False) as tts_custom_group:
                                    with gr.Row(equal_height=True):
                                        tts_hsvc_select = gr.Dropdown(
                                            choices=vc_model_choices,
                                            value="v5",
                                            allow_custom_value=True,
                                            label="Custom HSVC Voice Checkpoint",
                                            info="Any fine-tuned HSVC V5 .pth voice works directly as the TTS decoder with zero retraining.",
                                            scale=4,
                                        )
                                        tts_refresh_btn = gr.Button("Load Voices", scale=1, min_width=125)
                                    with gr.Accordion("Upload Custom HSVC .pth", open=False):
                                        tts_hsvc_upload = gr.File(
                                            label="Upload fine-tuned HSVC .pth checkpoint",
                                            file_types=[".pth", ".pt"],
                                            type="filepath",
                                        )
                                with gr.Column(visible=False) as tts_oneshot_group:
                                    tts_ref_audio = gr.Audio(
                                        label="Reference Audio (3–10 s clean voice clip for One-Shot timbre & prosody)",
                                        type="filepath",
                                        sources=["upload", "microphone"],
                                    )
                                    tts_ref_encoder = gr.Dropdown(
                                        choices=REF_ENCODER_CHOICES,
                                        value="v5-ref-encoder-fp16",
                                        allow_custom_value=True,
                                        label="Reference Encoder",
                                        info="Extracts zero-shot timbre tokens from the reference audio.",
                                    )

                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("3. Prosody & Sampling Controls", "Speed, pitch register, and flow-matching quality"))
                                with gr.Row():
                                    tts_steps = gr.Slider(
                                        2,
                                        32,
                                        value=8,
                                        step=1,
                                        label="OT-CFM Steps",
                                        info="Flow-matching ODE steps (8 = fast & crisp default; 12–16 = finer detail).",
                                    )
                                    tts_cfg = gr.Slider(
                                        0.0,
                                        5.0,
                                        value=1.5,
                                        step=0.1,
                                        label="CFG Scale",
                                        info="Classifier-Free Guidance (1.5 default; higher = clearer diction, lower = softer).",
                                    )
                                with gr.Row():
                                    tts_length_scale = gr.Slider(
                                        0.5,
                                        2.0,
                                        value=1.0,
                                        step=0.05,
                                        label="Length Scale (Pace)",
                                        info="Speaking rate multiplier (<1.0 faster, 1.0 natural, >1.0 slower).",
                                    )
                                    tts_pitch = gr.Slider(
                                        -24.0,
                                        24.0,
                                        value=0.0,
                                        step=0.5,
                                        label="Pitch Shift (semitones)",
                                        info="Relative pitch transpose applied on top of Target Median F0.",
                                    )
                                with gr.Row():
                                    tts_target_f0 = gr.Number(
                                        value=0,
                                        label="Target Median F0 (Hz)",
                                        info="Override average speaking pitch in Hz (0 = auto from voice or reference).",
                                        precision=1,
                                    )
                                    tts_target_sr = gr.Dropdown(
                                        choices=SAMPLE_RATE_CHOICES,
                                        value="Auto / Native",
                                        label="Output Sample Rate",
                                        info="Native 48 kHz or zero-shot adapted rate (16–48 kHz).",
                                    )

                            with gr.Accordion("Advanced HSTTS Settings (Checkpoints, Solver & Spectral Shaping)", open=False):
                                gr.HTML(_sub_header("Custom TTS Weights & Style Adapter"))
                                with gr.Row():
                                    tts_ckpt_path = gr.Textbox(
                                        label="Custom HSTTS Checkpoint Path",
                                        placeholder="Leave blank to auto-download HSTTS-Base-48k_v5_31M.pth",
                                        info="Optional local HSTTS .pth checkpoint.",
                                    )
                                    tts_style_lora = gr.File(
                                        label="Optional Style LoRA (.pth, <1 MB rhythm/intonation adapter)",
                                        file_types=[".pth", ".pt"],
                                        type="filepath",
                                    )
                                gr.HTML(_sub_header("Flow-Matching ODE Sampler"))
                                with gr.Row():
                                    tts_solver = gr.Dropdown(
                                        choices=["midpoint", "euler"],
                                        value="midpoint",
                                        label="ODE Solver",
                                        info="midpoint = 2nd-order accurate (recommended) · euler = faster per step.",
                                    )
                                    tts_sway = gr.Slider(
                                        -1.0,
                                        1.0,
                                        value=0.0,
                                        step=0.1,
                                        label="Sway Schedule Coef",
                                        info="F5-TTS time warping toward early flow steps (-1.0 to 0.0; 0.0 = uniform).",
                                    )
                                with gr.Row():
                                    tts_temp = gr.Slider(
                                        0.0,
                                        1.0,
                                        value=0.40,
                                        step=0.05,
                                        label="Prior Temperature",
                                        info="Gaussian noise scale (0.3–0.5 balanced; lower = steadier, higher = more varied).",
                                    )
                                    tts_seed = gr.Number(
                                        value=-1,
                                        label="Random Seed",
                                        info="Set ≥ 0 for reproducible takes, or -1 for random.",
                                        precision=0,
                                    )
                                gr.HTML(_sub_header("HSVC Acoustic Decoder Controls"))
                                with gr.Row():
                                    tts_noise_scale = gr.Slider(
                                        0.0,
                                        1.5,
                                        value=0.55,
                                        step=0.05,
                                        label="Aperiodic Noise Scale",
                                        info="Scales breath/fricative excitation in the HSVC decoder.",
                                    )
                                    tts_voiced_hf_trim = gr.Slider(
                                        0.0,
                                        12.0,
                                        value=6.0,
                                        step=0.5,
                                        label="Voiced >3 kHz Trim (dB)",
                                        info="Softly trims excess high-frequency hiss on voiced vowels.",
                                    )
                                with gr.Row():
                                    tts_unvoiced_hf_boost = gr.Slider(
                                        0.0,
                                        6.0,
                                        value=2.0,
                                        step=0.5,
                                        label="Unvoiced >3 kHz Boost (dB)",
                                        info="Restores crisp 48 kHz sibilant presence on /s/, /f/, /sh/ consonants.",
                                    )
                                    tts_embedder = gr.Dropdown(
                                        choices=EMBEDDER_CHOICES,
                                        value="auto",
                                        allow_custom_value=True,
                                        label="Prompt Embedder",
                                        info="Used when extracting features from a reference audio prompt.",
                                    )
                                with gr.Row():
                                    tts_reduce_artifacts = gr.Checkbox(
                                        value=True,
                                        label="Reduce Artifacts",
                                        info="Applies HSVC decoder artifact suppression.",
                                    )
                                    tts_no_phonemizer = gr.Checkbox(
                                        value=False,
                                        label="Disable Phonemizer (UTF-8 Bytes)",
                                        info="Only for legacy byte-trained checkpoints (keep off for official V5 IPA model).",
                                    )
                                tts_prosody_ref = gr.Audio(
                                    label="Optional Prosody-Only Reference Clip (guides rhythm/cadence in Built-in & Custom Voice modes)",
                                    type="filepath",
                                    sources=["upload", "microphone"],
                                )

                        with gr.Column(scale=5):
                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("Output & Telemetry", "Synthesize 48 kHz speech and inspect diagnostics"))
                                with gr.Row(elem_classes=["hsvc-cta"]):
                                    tts_run_btn = gr.Button("Synthesize Speech", variant="primary")
                                tts_output_audio = gr.Audio(label="Synthesized Speech", type="filepath")
                                tts_output_info = gr.Textbox(
                                    label="Synthesis Report",
                                    info="Reports language, token count, target F0, sampler config, duration, and speed.",
                                    lines=7,
                                    interactive=False,
                                    elem_classes=["hsvc-meta"],
                                )

                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("TTS Quick Guide", "Requires pip install 'hsvc[tts]' for eSpeak IPA"))
                                gr.HTML(
                                    '<div class="hsvc-guide"><ul>'
                                    '<li><strong>Built-in V5:</strong> Supports <code>en, es, fr, de, it, pt, zh, ja, ko</code> with paired native speakers.</li>'
                                    '<li><strong>Custom HSVC Voice:</strong> Point to any fine-tuned HSVC V5 <code>.pth</code> — HSTTS drives it directly without TTS retraining.</li>'
                                    '<li><strong>One-Shot TTS:</strong> Provide a 3–10 s reference clip to transfer both speaking rhythm and vocal timbre.</li>'
                                    '<li><strong>Fast Tuning:</strong> Lower <strong>Steps</strong> to <code>6</code> for speed, or raise <strong>CFG</strong> to <code>2.0</code> for firmer pronunciation.</li>'
                                    '</ul></div>'
                                )

                    def _on_tts_mode_change(mode: str):
                        is_custom = mode == "Custom HSVC Voice Checkpoint"
                        is_os = mode == "One-Shot TTS (Reference Audio)"
                        return (
                            gr.update(visible=is_custom),
                            gr.update(visible=is_os),
                            gr.update(visible=not is_os),
                        )

                    tts_mode.change(
                        fn=_on_tts_mode_change,
                        inputs=[tts_mode],
                        outputs=[tts_custom_group, tts_oneshot_group, tts_speaker],
                    )

                    def _on_tts_lang_change(lang: str, mode: str, hsvc_sel: str, hsvc_up: Optional[str]):
                        if mode == "Built-in V5 Voices":
                            return gr.update(value=_default_tts_choice_for_lang(lang, tts_speaker_choices, tts_default_map))
                        spec = _pick_path(hsvc_up, hsvc_sel, "v5")
                        choices, default, _ = _load_speaker_choices(spec, cache_dir)
                        return gr.update(choices=choices, value=default)

                    tts_lang.change(
                        fn=_on_tts_lang_change,
                        inputs=[tts_lang, tts_mode, tts_hsvc_select, tts_hsvc_upload],
                        outputs=[tts_speaker],
                    )

                    tts_sample_btn.click(
                        fn=lambda lang: TTS_SAMPLE_TEXTS.get(lang, TTS_SAMPLE_TEXTS["en"]),
                        inputs=[tts_lang],
                        outputs=[tts_text],
                    )

                    def _refresh_tts_voices(hsvc_sel: str, hsvc_up: Optional[str]):
                        spec = _pick_path(hsvc_up, hsvc_sel, "v5")
                        choices, default, _ = _load_speaker_choices(spec, cache_dir)
                        return gr.update(choices=choices, value=default)

                    tts_refresh_btn.click(
                        fn=_refresh_tts_voices,
                        inputs=[tts_hsvc_select, tts_hsvc_upload],
                        outputs=[tts_speaker],
                    )
                    tts_hsvc_upload.change(
                        fn=_refresh_tts_voices,
                        inputs=[tts_hsvc_select, tts_hsvc_upload],
                        outputs=[tts_speaker],
                    )

                    def _run_tts(
                        mode: str,
                        text: str,
                        lang: str,
                        speaker_raw: str,
                        hsvc_sel: str,
                        hsvc_up: Optional[str],
                        oneshot_ref: Optional[str],
                        ref_encoder: str,
                        steps: int,
                        cfg: float,
                        length_scale: float,
                        pitch: float,
                        target_f0: float,
                        target_sr_raw: str,
                        tts_ckpt_path: str,
                        style_lora_file: Optional[str],
                        solver: str,
                        sway: float,
                        temp: float,
                        noise_scale: float,
                        voiced_hf_trim: float,
                        unvoiced_hf_boost: float,
                        seed_val: float,
                        reduce_artifacts: bool,
                        no_phonemizer: bool,
                        embedder: str,
                        prosody_ref: Optional[str],
                        device_choice: str,
                    ):
                        if not text or not text.strip():
                            raise gr.Error("Enter text to synthesize.")
                        is_oneshot = mode == "One-Shot TTS (Reference Audio)"
                        is_custom = mode == "Custom HSVC Voice Checkpoint"
                        if is_oneshot and not oneshot_ref:
                            raise gr.Error("One-Shot TTS requires a 3–10 s reference audio clip.")
                        if is_oneshot and (not ref_encoder or ref_encoder.strip().lower() == "none"):
                            raise gr.Error("Select a Reference Encoder preset (e.g. v5-ref-encoder-fp16) for One-Shot TTS timbre cloning.")

                        hsvc_ckpt = _pick_path(hsvc_up, hsvc_sel, "v5") if is_custom else None
                        ref_audio = oneshot_ref if is_oneshot else prosody_ref
                        ref_enc_use = ref_encoder if is_oneshot else "none"
                        target_sr = _parse_optional_sr(target_sr_raw)
                        dev = _resolve_device_choice(device_choice)
                        seed = None if (seed_val is None or int(seed_val) < 0) else int(seed_val)
                        f0_opt = None if (target_f0 is None or float(target_f0) <= 0.0) else float(target_f0)

                        t_load = time.perf_counter()
                        pipe = mgr.get_tts_pipeline(
                            tts_model=tts_ckpt_path.strip() or None,
                            hsvc_checkpoint=hsvc_ckpt,
                            device=dev,
                            target_sr=target_sr,
                            use_phonemizer=(False if no_phonemizer else None),
                            ref_encoder=ref_enc_use,
                            style_lora=style_lora_file or "",
                            embedder_name=embedder,
                        )
                        load_sec = time.perf_counter() - t_load

                        t_run = time.perf_counter()
                        wav, sr, meta = pipe.synthesize(
                            text=text.strip(),
                            lang=lang,
                            speaker=(None if is_oneshot else _parse_speaker_choice(speaker_raw)),
                            ref_audio=ref_audio or None,
                            target_f0_hz=f0_opt,
                            pitch_shift=float(pitch),
                            n_steps=int(steps),
                            cfg_scale=float(cfg),
                            length_scale=float(length_scale),
                            temperature=float(temp),
                            noise_scale=float(noise_scale),
                            voiced_hf_trim_db=float(voiced_hf_trim),
                            unvoiced_hf_boost_db=float(unvoiced_hf_boost),
                            reduce_artifacts=bool(reduce_artifacts),
                            sway_coef=float(sway),
                            solver=solver,
                            seed=seed,
                        )
                        elapsed = time.perf_counter() - t_run
                        out_path = _write_temp_wav(wav, sr, prefix="hsvc_tts_")
                        dur = float(meta["duration_sec"])
                        rtf = dur / max(elapsed, 1e-6)
                        report = "\n".join(
                            [
                                f"Mode         : {mode} (one_shot_timbre={meta['one_shot_timbre']})",
                                f"Language     : {meta['lang']} · Tokens={meta['n_tokens']} · 50 Hz frames={meta['n_frames_50hz']}",
                                f"Target F0    : {meta['target_f0_hz']:.1f} Hz · Sample Rate={sr} Hz · Device={pipe.device}",
                                f"Sampler      : {solver} ({int(steps)} steps, CFG={cfg:.2f}, sway={sway:.2f}, T={temp:.2f})",
                                f"Duration     : {dur:.2f} s · Synth={elapsed:.2f} s ({rtf:.1f}× RT) · Load={load_sec:.2f} s",
                            ]
                        )
                        return out_path, report

                    tts_run_btn.click(
                        fn=_run_tts,
                        inputs=[
                            tts_mode,
                            tts_text,
                            tts_lang,
                            tts_speaker,
                            tts_hsvc_select,
                            tts_hsvc_upload,
                            tts_ref_audio,
                            tts_ref_encoder,
                            tts_steps,
                            tts_cfg,
                            tts_length_scale,
                            tts_pitch,
                            tts_target_f0,
                            tts_target_sr,
                            tts_ckpt_path,
                            tts_style_lora,
                            tts_solver,
                            tts_sway,
                            tts_temp,
                            tts_noise_scale,
                            tts_voiced_hf_trim,
                            tts_unvoiced_hf_boost,
                            tts_seed,
                            tts_reduce_artifacts,
                            tts_no_phonemizer,
                            tts_embedder,
                            tts_prosody_ref,
                            global_device,
                        ],
                        outputs=[tts_output_audio, tts_output_info],
                    )

                # =====================================================================
                # TAB 3: TRAIN & PREPARE (Standalone Fine-Tuning / Scratch / Prepare)
                # =====================================================================
                with gr.Tab("Train & Prepare"):
                    with gr.Column(elem_classes=["hsvc-card"]):
                        gr.HTML(_section_header("Project Paths", "Point to a folder of clean target voice clips — no Applio required"))
                        with gr.Row():
                            tr_model_name = gr.Textbox(
                                value="my_hsvc_voice",
                                label="Model Name",
                                info="Used for exported filename (<model_name>.pth) and speaker map entry.",
                            )
                            tr_data_dir = gr.Textbox(
                                placeholder="/path/to/voice_clips",
                                label="Dataset Audio Directory",
                                info="Folder of WAV, FLAC, OGG, MP3, or M4A clips (5–15 min clean audio recommended).",
                            )
                            tr_exp_dir = gr.Textbox(
                                placeholder="logs/my_hsvc_voice (auto if blank)",
                                label="Experiment / Output Directory",
                                info="Stores prepared features, resume checkpoints, TensorBoard logs, and final .pth.",
                            )

                    with gr.Tabs():
                        with gr.Tab("1. Fine-Tune / Train Model"):
                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("Training Recipe", "Fine-tuning auto-prepares your dataset if not already prepared"))
                                tr_mode = gr.Radio(
                                    choices=["Fine-Tune from V5 Pretrained", "Train from Scratch", "Custom Pretrained G/D"],
                                    value="Fine-Tune from V5 Pretrained",
                                    label="Training Mode",
                                    info="Fine-Tune from V5 (default) converges in ~10–15 min on a single consumer GPU.",
                                )
                                with gr.Row(visible=False) as tr_custom_pretrain_row:
                                    tr_base_g = gr.Textbox(
                                        value="v5",
                                        label="Base Generator",
                                        info="Preset ('v5', 'v5-fp16') or path to a pretrained generator .pth.",
                                    )
                                    tr_base_d = gr.Textbox(
                                        value="v5-disc",
                                        label="Base Discriminator",
                                        info="Preset ('v5-disc') or path to a paired _d.pth discriminator.",
                                    )

                                with gr.Row():
                                    tr_steps = gr.Number(
                                        value=800,
                                        precision=0,
                                        label="Training Steps",
                                        info="Active when Epochs = 0 (800–2500 steps for single-speaker fine-tuning).",
                                    )
                                    tr_epochs = gr.Number(
                                        value=0,
                                        precision=0,
                                        label="Epochs (0 = use Steps)",
                                        info="Set > 0 (e.g. 50–100) to schedule by epochs instead of steps.",
                                    )
                                    tr_batch_size = gr.Slider(
                                        1,
                                        32,
                                        value=6,
                                        step=1,
                                        label="Batch Size",
                                        info="4–6 fits 8–12 GB GPUs; reduce if out of VRAM.",
                                    )
                                    tr_save_every = gr.Number(
                                        value=10,
                                        precision=0,
                                        label="Save Every N Epochs",
                                        info="Checkpoint and resume snapshot interval.",
                                    )

                                with gr.Row():
                                    tr_sr = gr.Dropdown(
                                        choices=TRAIN_SR_CHOICES,
                                        value="auto",
                                        label="Training Sample Rate",
                                        info="auto measures your dataset's true voice bandwidth and adapts continuously.",
                                    )
                                    tr_precision = gr.Dropdown(
                                        choices=["auto", "fp32", "fp16", "bf16"],
                                        value="auto",
                                        label="Compute Precision",
                                        info="auto selects safe FP32 on AMD ROCm/ZLUDA and BF16/FP16 on NVIDIA CUDA.",
                                    )
                                    tr_gpu = gr.Textbox(
                                        value="",
                                        label="GPU Index",
                                        placeholder="blank = auto",
                                        info="e.g. '0' for GPU 0, or '-' to force CPU training.",
                                    )

                                with gr.Row():
                                    tr_embed_idx = gr.Checkbox(
                                        value=True,
                                        label="Embed Native Index",
                                        info="Packs a ~3 MB INT8 index inside .pth (no separate .index file needed).",
                                    )
                                    tr_fp16_export = gr.Checkbox(
                                        value=False,
                                        label="Export Compact FP16",
                                        info="Halves exported .pth size (~42 MB vs ~83 MB).",
                                    )
                                    tr_save_latest = gr.Checkbox(
                                        value=True,
                                        label="Keep Only Latest Resume",
                                        info="Overwrites old resume snapshots to save disk space.",
                                    )
                                    tr_save_every_w = gr.Checkbox(
                                        value=False,
                                        label="Export Weight Every Save",
                                        info="Writes an inference-ready .pth at every save interval.",
                                    )

                                with gr.Accordion("Advanced Training & Hardware Overrides", open=False):
                                    with gr.Row():
                                        tr_embedder = gr.Dropdown(
                                            choices=EMBEDDER_CHOICES,
                                            value="auto",
                                            allow_custom_value=True,
                                            label="Speech Embedder",
                                            info="auto matches the pretrained base checkpoint (spin-v2 on V5).",
                                        )
                                        tr_embed_k = gr.Slider(
                                            256,
                                            8192,
                                            value=4096,
                                            step=256,
                                            label="Embedded Index Centroids (K)",
                                            info="4096 centroids ≈ 3 MB INT8 (~36× smaller than raw FAISS).",
                                        )
                                        tr_embed_quant = gr.Dropdown(
                                            choices=["int8", "fp16"],
                                            value="int8",
                                            label="Index Quantization",
                                            info="int8 (default) is 2× smaller with virtually identical retrieval quality.",
                                        )
                                    with gr.Row():
                                        tr_cache_ram = gr.Checkbox(
                                            value=False,
                                            label="Cache Dataset in RAM",
                                            info="Preloads all clips in system RAM for faster small-dataset epochs.",
                                        )
                                        tr_cleanup = gr.Checkbox(
                                            value=False,
                                            label="Clean Previous Run First",
                                            info="Deletes prior weights and resume files in Output Directory before starting.",
                                        )
                                        tr_cudnn_bench = gr.Dropdown(
                                            choices=["auto", "on", "off"],
                                            value="auto",
                                            label="cuDNN / MIOpen Benchmark",
                                            info="auto enables on NVIDIA CUDA and disables on AMD ROCm/ZLUDA to prevent hangs.",
                                        )
                                        tr_allow_rocm_amp = gr.Checkbox(
                                            value=False,
                                            label="Allow Experimental Windows ROCm AMP",
                                            info="Off by default to prevent MIOpen driver crashes on Windows RDNA GPUs.",
                                        )

                                with gr.Row(elem_classes=["hsvc-cta"]):
                                    tr_run_btn = gr.Button("Start Training", variant="primary")

                        with gr.Tab("2. Prepare Dataset Separately (Optional QA & Slicing)"):
                            with gr.Column(elem_classes=["hsvc-card"]):
                                gr.HTML(_section_header("Dataset Preprocessing & Feature Extraction", "Pause-aware slicing, active-RMS calibration, acoustic QA, and batched GPU extraction"))
                                with gr.Row():
                                    prep_sr = gr.Dropdown(
                                        choices=["auto", "48000", "44100", "40000", "32000", "24000", "16000"],
                                        value="auto",
                                        label="Target Sample Rate",
                                        info="auto inspects effective vocal bandwidth (ignoring upsampled noise floors).",
                                    )
                                    prep_f0 = gr.Dropdown(
                                        choices=list(PREPARE_F0_METHODS),
                                        value="hspe",
                                        label="Pitch Extractor",
                                        info="hspe = default accurate F0 · rmvpe_high = soprano up to 2 kHz · hybrid = reverb-resistant.",
                                    )
                                    prep_embedder = gr.Dropdown(
                                        choices=list(EMBEDDER_SUBDIRS.keys()),
                                        value="spin-v2",
                                        allow_custom_value=True,
                                        label="Speech Embedder",
                                        info="Must match the base model you plan to fine-tune (spin-v2 for V5).",
                                    )
                                with gr.Row():
                                    prep_cut = gr.Dropdown(
                                        choices=["Automatic", "Simple", "Skip"],
                                        value="Automatic",
                                        label="Slicing Mode",
                                        info="Automatic splits on natural pauses · Simple uses fixed chunks · Skip keeps files intact.",
                                    )
                                    prep_norm = gr.Dropdown(
                                        choices=["active_rms", "pre", "post", "none"],
                                        value="active_rms",
                                        label="Loudness Calibration",
                                        info="active_rms normalizes voiced loudness without boosting silent pauses.",
                                    )
                                    prep_fmt = gr.Dropdown(
                                        choices=["flac", "wav"],
                                        value="flac",
                                        label="Prepared Slice Format",
                                        info="flac saves ~50% disk space with lossless quality.",
                                    )
                                with gr.Row():
                                    prep_highpass = gr.Checkbox(
                                        value=True,
                                        label="45 Hz High-Pass Filter",
                                        info="Zero-phase Butterworth rumble removal without phase distortion.",
                                    )
                                    prep_filter_bad = gr.Checkbox(
                                        value=True,
                                        label="Quarantine Clipped / Noisy Slices",
                                        info="Automatically filters out severely clipped or pure-noise segments.",
                                    )
                                    prep_overwrite = gr.Checkbox(
                                        value=False,
                                        label="Overwrite Existing Prepared Data",
                                        info="Re-extract slices and features from scratch.",
                                    )
                                with gr.Accordion("Advanced Slicing & Performance", open=False):
                                    with gr.Row():
                                        prep_min_sec = gr.Number(value=1.0, label="Min Slice (s)", info="Discard clips shorter than this.")
                                        prep_max_sec = gr.Number(value=8.0, label="Max Phrase (s)", info="Maximum phrase length in Automatic mode.")
                                        prep_chunk_len = gr.Number(value=6.0, label="Simple Chunk (s)", info="Fixed window length in Simple mode.")
                                        prep_overlap_len = gr.Number(value=0.3, label="Simple Overlap (s)", info="Overlap between adjacent chunks in Simple mode.")
                                    with gr.Row():
                                        prep_bs = gr.Slider(1, 32, value=8, step=1, label="GPU Extraction Batch", info="Number of length-bucketed clips extracted together.")
                                        prep_workers = gr.Slider(1, 16, value=4, step=1, label="CPU Decode Workers", info="Parallel threads for audio reading and slicing.")
                                        prep_gpu = gr.Textbox(value="", label="GPU Index", info="Blank = auto, '0' = GPU 0, '-' = CPU.")
                                with gr.Row(elem_classes=["hsvc-cta"]):
                                    prep_run_btn = gr.Button("Run Dataset Preparation", variant="primary")

                    with gr.Column(elem_classes=["hsvc-card"]):
                        gr.HTML(_section_header("Live Job Console", "Streams real-time stdout/stderr from the background hsvc CLI process"))
                        with gr.Row(equal_height=True):
                            tr_stop_btn = gr.Button("Stop Active Job", variant="stop", scale=1, min_width=155)
                            tr_stop_status = gr.Textbox(
                                label="Job Control Status",
                                value="No job running.",
                                interactive=False,
                                scale=4,
                            )
                        tr_logs = gr.Textbox(
                            label="Process Output",
                            lines=14,
                            max_lines=22,
                            interactive=False,
                            elem_classes=["hsvc-meta"],
                        )

                    tr_mode.change(
                        fn=lambda m: gr.update(visible=(m == "Custom Pretrained G/D")),
                        inputs=[tr_mode],
                        outputs=[tr_custom_pretrain_row],
                    )
                    tr_stop_btn.click(fn=mgr.stop_active_process, outputs=tr_stop_status)

                    def _run_prepare(
                        model_name: str,
                        data_dir: str,
                        exp_dir: str,
                        sr: str,
                        f0_method: str,
                        embedder: str,
                        cut_mode: str,
                        norm_mode: str,
                        audio_fmt: str,
                        highpass: bool,
                        filter_bad: bool,
                        overwrite: bool,
                        min_sec: float,
                        max_sec: float,
                        chunk_len: float,
                        overlap_len: float,
                        bs: int,
                        workers: int,
                        gpu: str,
                        device_choice: str,
                    ):
                        if not data_dir or not os.path.isdir(data_dir.strip()):
                            raise gr.Error("Provide an existing Dataset Audio Directory first.")
                        mname = (model_name or "hsvc_model").strip()
                        resolved_exp = exp_dir.strip() or os.path.join("logs", mname)
                        argv = [
                            "prepare",
                            "--dataset-dir", data_dir.strip(),
                            "--exp-dir", resolved_exp,
                            "--sample-rate", sr,
                            "--cut-mode", cut_mode,
                            "--normalization", norm_mode,
                            "--min-sec", str(min_sec),
                            "--max-sec", str(max_sec),
                            "--chunk-len", str(chunk_len),
                            "--overlap-len", str(overlap_len),
                            "--embedder", embedder,
                            "--f0-method", f0_method,
                            "--batch-size", str(int(bs)),
                            "--workers", str(int(workers)),
                            "--single-speaker-name", mname,
                            "--audio-format", audio_fmt,
                        ]
                        if highpass:
                            argv.append("--highpass")
                        if filter_bad:
                            argv.append("--filter-bad-slices")
                        if overwrite:
                            argv.append("--overwrite")
                        if gpu.strip():
                            argv.extend(["--gpu", gpu.strip()])
                        elif _resolve_device_choice(device_choice):
                            argv.extend(["--device", str(_resolve_device_choice(device_choice))])
                        yield from mgr.run_cli_stream(argv)

                    prep_run_btn.click(
                        fn=_run_prepare,
                        inputs=[
                            tr_model_name,
                            tr_data_dir,
                            tr_exp_dir,
                            prep_sr,
                            prep_f0,
                            prep_embedder,
                            prep_cut,
                            prep_norm,
                            prep_fmt,
                            prep_highpass,
                            prep_filter_bad,
                            prep_overwrite,
                            prep_min_sec,
                            prep_max_sec,
                            prep_chunk_len,
                            prep_overlap_len,
                            prep_bs,
                            prep_workers,
                            prep_gpu,
                            global_device,
                        ],
                        outputs=tr_logs,
                    )

                    def _run_train(
                        model_name: str,
                        data_dir: str,
                        exp_dir: str,
                        mode: str,
                        base_g: str,
                        base_d: str,
                        steps: float,
                        epochs: float,
                        batch_size: int,
                        save_every: float,
                        sr: str,
                        precision: str,
                        gpu: str,
                        embed_idx: bool,
                        fp16_export: bool,
                        save_latest: bool,
                        save_every_w: bool,
                        embedder: str,
                        embed_k: int,
                        embed_quant: str,
                        cache_ram: bool,
                        cleanup: bool,
                        cudnn_bench: str,
                        allow_rocm_amp: bool,
                        device_choice: str,
                    ):
                        mname = (model_name or "hsvc_model").strip()
                        resolved_exp = exp_dir.strip() or os.path.join("logs", mname)
                        has_prepared = os.path.isfile(os.path.join(resolved_exp, "hsvc_prepared", "manifest.json"))
                        if not has_prepared and (not data_dir or not os.path.isdir(data_dir.strip())):
                            raise gr.Error(
                                "Provide an existing Dataset Audio Directory (or an Experiment Directory that already contains hsvc_prepared/manifest.json)."
                            )

                        argv = [
                            "train",
                            "--model-name", mname,
                            "--output-dir", resolved_exp,
                            "--epochs", str(int(epochs or 0)),
                            "--steps", str(int(steps or 800)),
                            "--batch-size", str(int(batch_size)),
                            "--save-every-epoch", str(int(save_every or 10)),
                            "--sample-rate", _parse_train_sr(sr),
                            "--embedder", embedder,
                            "--precision", precision,
                            "--embed-index-k", str(int(embed_k)),
                            "--embed-index-quant", embed_quant,
                        ]
                        if has_prepared:
                            argv.extend(["--exp-dir", resolved_exp])
                        else:
                            argv.extend(["--data-dir", data_dir.strip()])

                        if mode == "Train from Scratch":
                            argv.append("--from-scratch")
                        elif mode == "Custom Pretrained G/D":
                            argv.extend(["--base-package", base_g.strip() or "v5"])
                            argv.extend(["--base-discriminator", base_d.strip() or "v5-disc"])

                        argv.append("--embed-index" if embed_idx else "--no-embed-index")
                        if fp16_export:
                            argv.append("--fp16-export")
                        if save_latest:
                            argv.append("--save-only-latest")
                        if save_every_w:
                            argv.append("--save-every-weights")
                        if cache_ram:
                            argv.append("--cache-data-in-gpu")
                        if cleanup:
                            argv.append("--cleanup")
                        if cudnn_bench == "on":
                            argv.append("--cudnn-benchmark")
                        elif cudnn_bench == "off":
                            argv.append("--no-cudnn-benchmark")
                        if allow_rocm_amp:
                            argv.append("--allow-rocm-amp")
                        if gpu.strip():
                            argv.extend(["--gpu", gpu.strip()])
                        elif _resolve_device_choice(device_choice):
                            argv.extend(["--device", str(_resolve_device_choice(device_choice))])

                        yield from mgr.run_cli_stream(argv)

                    tr_run_btn.click(
                        fn=_run_train,
                        inputs=[
                            tr_model_name,
                            tr_data_dir,
                            tr_exp_dir,
                            tr_mode,
                            tr_base_g,
                            tr_base_d,
                            tr_steps,
                            tr_epochs,
                            tr_batch_size,
                            tr_save_every,
                            tr_sr,
                            tr_precision,
                            tr_gpu,
                            tr_embed_idx,
                            tr_fp16_export,
                            tr_save_latest,
                            tr_save_every_w,
                            tr_embedder,
                            tr_embed_k,
                            tr_embed_quant,
                            tr_cache_ram,
                            tr_cleanup,
                            tr_cudnn_bench,
                            tr_allow_rocm_amp,
                            global_device,
                        ],
                        outputs=tr_logs,
                    )

                # =====================================================================
                # TAB 4: MODEL TOOLS (Inspect / Convert SR / Embed Index / Downloads)
                # =====================================================================
                with gr.Tab("Model Tools"):
                    with gr.Tabs():
                        with gr.Tab("Inspect Checkpoint"):
                            with gr.Row(equal_height=False):
                                with gr.Column(scale=5, elem_classes=["hsvc-card"]):
                                    gr.HTML(_section_header("Select Checkpoint", "Inspect architecture, sample rate, speakers, and embedded index"))
                                    insp_path = gr.Dropdown(
                                        choices=vc_model_choices,
                                        value="v5",
                                        allow_custom_value=True,
                                        label="Checkpoint Path or Preset",
                                        info="Pick v5 / v5-fp16 or enter a local .pth file path.",
                                    )
                                    insp_upload = gr.File(
                                        label="Or Upload .pth Checkpoint",
                                        file_types=[".pth", ".pt"],
                                        type="filepath",
                                    )
                                    with gr.Row(elem_classes=["hsvc-cta"]):
                                        insp_btn = gr.Button("Inspect Checkpoint", variant="primary")
                                with gr.Column(scale=7, elem_classes=["hsvc-card"]):
                                    gr.HTML(_section_header("Checkpoint Summary", "Safe weights_only=True inspection"))
                                    insp_md = gr.Markdown(value="*Select a checkpoint and click **Inspect Checkpoint** to view details.*")
                                    insp_json = gr.Code(label="Raw Metadata JSON", language="json")

                            def _do_inspect(sel: str, up: Optional[str]):
                                spec = _pick_path(up, sel, "v5")
                                info = inspect_checkpoint(spec, cache_dir=cache_dir)
                                return _format_checkpoint_markdown(info), json.dumps(info, indent=2)

                            insp_btn.click(fn=_do_inspect, inputs=[insp_path, insp_upload], outputs=[insp_md, insp_json])
                            insp_upload.change(fn=_do_inspect, inputs=[insp_path, insp_upload], outputs=[insp_md, insp_json])

                        with gr.Tab("Multi-Rate & FP16 Converter"):
                            with gr.Row(equal_height=False):
                                with gr.Column(scale=6, elem_classes=["hsvc-card"]):
                                    gr.HTML(_section_header("Conversion Settings", "Losslessly adapt sample rate (16–48 kHz) and/or quantize to compact FP16"))
                                    conv_input = gr.Dropdown(
                                        choices=vc_model_choices,
                                        value="v5",
                                        allow_custom_value=True,
                                        label="Source Checkpoint",
                                        info="Local .pth checkpoint or official pretrained preset.",
                                    )
                                    conv_upload = gr.File(
                                        label="Or Upload Source .pth",
                                        file_types=[".pth", ".pt"],
                                        type="filepath",
                                    )
                                    with gr.Row():
                                        conv_mode = gr.Radio(
                                            choices=["Single Rate", "Batch Multi-Rate"],
                                            value="Single Rate",
                                            label="Export Mode",
                                            info="Export one target sample rate or a set of rates at once.",
                                        )
                                        conv_fp16 = gr.Checkbox(
                                            value=True,
                                            label="Quantize to FP16",
                                            info="Reduces checkpoint size by ~50% (~42 MB) with negligible quality loss.",
                                        )
                                    conv_sr = gr.Dropdown(
                                        choices=["48000", "44100", "40000", "32000", "24000", "16000"],
                                        value="40000",
                                        label="Target Sample Rate (Hz)",
                                        info="Updates STFT synthesis buffers while preserving all learned weights and embedded index.",
                                    )
                                    conv_rates = gr.CheckboxGroup(
                                        choices=["48000", "44100", "40000", "32000", "24000"],
                                        value=["32000", "40000", "44100", "48000"],
                                        label="Target Rates (Batch)",
                                        info="Exports one adapted .pth file per checked sample rate.",
                                        visible=False,
                                    )
                                    conv_out_path = gr.Textbox(
                                        label="Output File or Directory (optional)",
                                        placeholder="Leave blank to generate a downloadable temp file",
                                        info="File path in Single Rate mode; folder path in Batch Multi-Rate mode.",
                                    )
                                with gr.Column(scale=5, elem_classes=["hsvc-card"]):
                                    gr.HTML(_section_header("Exported Artifacts", "Download converted checkpoints directly"))
                                    with gr.Row(elem_classes=["hsvc-cta"]):
                                        conv_btn = gr.Button("Convert Checkpoint", variant="primary")
                                    conv_files = gr.File(label="Exported Checkpoint(s)")
                                    conv_status = gr.Textbox(label="Status", interactive=False, elem_classes=["hsvc-meta"])

                            conv_mode.change(
                                fn=lambda m: (gr.update(visible=(m == "Single Rate")), gr.update(visible=(m != "Single Rate"))),
                                inputs=[conv_mode],
                                outputs=[conv_sr, conv_rates],
                            )

                            def _do_convert(
                                sel: str,
                                up: Optional[str],
                                mode: str,
                                sr_single: str,
                                rates_batch: List[str],
                                fp16: bool,
                                out_target: str,
                            ):
                                src = _pick_path(up, sel, "v5")
                                out_dir_default = Path(tempfile.gettempdir()) / "hsvc_ui_exports"
                                out_dir_default.mkdir(parents=True, exist_ok=True)
                                if mode == "Batch Multi-Rate":
                                    rates = [int(r) for r in (rates_batch or ["48000"])]
                                    dest_dir = out_target.strip() or str(out_dir_default / f"batch_{int(time.time())}")
                                    saved = batch_convert_hsvc_checkpoint(
                                        src, dest_dir, rates=rates, fp16=bool(fp16), cache_dir=cache_dir
                                    )
                                    return saved, f"Exported {len(saved)} checkpoint(s) -> {os.path.abspath(dest_dir)}"
                                sr_int = int(sr_single)
                                stem = Path(src).stem
                                suf = "_fp16" if fp16 else ""
                                dest = out_target.strip() or str(out_dir_default / f"{stem}_{sr_int // 1000}k{suf}.pth")
                                saved_p = convert_hsvc_checkpoint(
                                    src, dest, target_sr=sr_int, fp16=bool(fp16), cache_dir=cache_dir
                                )
                                mb = os.path.getsize(saved_p) / 1e6
                                return [saved_p], f"Saved {sr_int} Hz ({'FP16' if fp16 else 'FP32'}, {mb:.2f} MB) -> {saved_p}"

                            conv_btn.click(
                                fn=_do_convert,
                                inputs=[conv_input, conv_upload, conv_mode, conv_sr, conv_rates, conv_fp16, conv_out_path],
                                outputs=[conv_files, conv_status],
                            )

                        with gr.Tab("Embed Native Index"):
                            with gr.Row(equal_height=False):
                                with gr.Column(scale=6, elem_classes=["hsvc-card"]):
                                    gr.HTML(_section_header("Pack Pure-Tensor Index", "Replace a 30–110 MB FAISS .index file with a ~3 MB INT8 bank inside .pth"))
                                    emb_model = gr.Textbox(
                                        label="Target HSVC .pth Path",
                                        placeholder="logs/my_voice/my_voice.pth",
                                        info="Checkpoint to receive the embedded feature index.",
                                    )
                                    emb_model_up = gr.File(
                                        label="Or Upload Target .pth",
                                        file_types=[".pth", ".pt"],
                                        type="filepath",
                                    )
                                    emb_index_up = gr.File(
                                        label="Source Legacy FAISS .index File",
                                        file_types=[".index"],
                                        type="filepath",
                                    )
                                    emb_feat_dir = gr.Textbox(
                                        label="Or Source Prepared Features Folder (.npy / .npz)",
                                        placeholder="logs/my_voice/hsvc_prepared/features",
                                        info="Used if you don't upload a .index file; silent frames are automatically excluded.",
                                    )
                                    with gr.Row():
                                        emb_k = gr.Slider(
                                            256, 8192, value=4096, step=256, label="Max Centroids (K)",
                                            info="4096 ≈ 3 MB INT8 (default).",
                                        )
                                        emb_quant = gr.Dropdown(
                                            choices=["int8", "fp16"], value="int8", label="Precision",
                                            info="int8 saves 2× space.",
                                        )
                                        emb_iters = gr.Slider(
                                            5, 50, value=25, step=5, label="k-means Iters",
                                            info="Clustering iterations.",
                                        )
                                    emb_out = gr.Textbox(
                                        label="Output .pth Path (optional)",
                                        placeholder="Leave blank to export a copy without modifying the original",
                                        info="Produces a single self-contained weights_only=True safe checkpoint.",
                                    )
                                with gr.Column(scale=5, elem_classes=["hsvc-card"]):
                                    gr.HTML(_section_header("Self-Contained Output", "Zero faiss-cpu required at inference"))
                                    with gr.Row(elem_classes=["hsvc-cta"]):
                                        emb_btn = gr.Button("Embed Index into Checkpoint", variant="primary")
                                    emb_file = gr.File(label="Packed Checkpoint")
                                    emb_status = gr.Textbox(label="Result", interactive=False, elem_classes=["hsvc-meta"])

                            def _do_embed_index(
                                model_txt: str,
                                model_up: Optional[str],
                                index_up: Optional[str],
                                feat_dir: str,
                                k: int,
                                quant: str,
                                iters: int,
                                out_txt: str,
                                device_choice: str,
                            ):
                                model_p = _pick_path(model_up, model_txt, "")
                                if not model_p or not os.path.isfile(model_p):
                                    raise gr.Error("Provide a valid local HSVC .pth checkpoint.")
                                if not index_up and not feat_dir.strip():
                                    raise gr.Error("Provide either a legacy FAISS .index file or a prepared features directory.")
                                out_p = out_txt.strip()
                                if not out_p:
                                    out_dir_default = Path(tempfile.gettempdir()) / "hsvc_ui_exports"
                                    out_dir_default.mkdir(parents=True, exist_ok=True)
                                    out_p = str(out_dir_default / f"{Path(model_p).stem}_embedded.pth")
                                dest, summary = embed_index_into_checkpoint(
                                    model_p,
                                    output_path=out_p,
                                    index_path=index_up or None,
                                    feat_dir=feat_dir.strip() or None,
                                    max_vectors=int(k),
                                    quant=quant,
                                    iters=int(iters),
                                    device=_resolve_device_choice(device_choice),
                                )
                                msg = (
                                    f"Embedded {summary['num_vectors']:,} {summary['quant'].upper()} centroids "
                                    f"({summary['size_mb']:.2f} MB from {summary['num_source_frames']:,} frames) -> {dest}"
                                )
                                return dest, msg

                            emb_btn.click(
                                fn=_do_embed_index,
                                inputs=[
                                    emb_model,
                                    emb_model_up,
                                    emb_index_up,
                                    emb_feat_dir,
                                    emb_k,
                                    emb_quant,
                                    emb_iters,
                                    emb_out,
                                    global_device,
                                ],
                                outputs=[emb_file, emb_status],
                            )

                        with gr.Tab("Weights & Cache"):
                            with gr.Row(equal_height=False):
                                with gr.Column(scale=6, elem_classes=["hsvc-card"]):
                                    gr.HTML(_section_header("Official Pretrained Assets", "Downloaded from Hugging Face and verified with SHA-256"))
                                    dl_items = gr.CheckboxGroup(
                                        choices=[
                                            "v5 (FP32 generator, 83 MB)",
                                            "v5-fp16 (FP16 generator, 42 MB)",
                                            "v5-disc (12-head SAN discriminator, 19 MB)",
                                            "v5-ref-encoder-fp16 (One-Shot RefEnc FP16, 5 MB)",
                                            "v5-ref-encoder (One-Shot RefEnc FP32, 10 MB)",
                                            "HSTTS-Base-48k_v5_31M (Multilingual TTS)",
                                            "HSPE v2.0.0 (offline & fast ONNX F0)",
                                            "RMVPE (classic pitch extractor)",
                                            "SwiftF0 (ONNX pitch extractor)",
                                            "SpIn v2 (default V5 speech embedder)",
                                        ],
                                        value=[
                                            "v5 (FP32 generator, 83 MB)",
                                            "v5-ref-encoder-fp16 (One-Shot RefEnc FP16, 5 MB)",
                                            "HSPE v2.0.0 (offline & fast ONNX F0)",
                                            "SpIn v2 (default V5 speech embedder)",
                                        ],
                                        label="Select Assets to Pre-Download",
                                        info="Weights are cached under ~/.cache/hsvc (or $HSVC_CACHE_DIR).",
                                    )
                                    dl_force = gr.Checkbox(
                                        value=False,
                                        label="Force Re-Download",
                                        info="Overwrite already cached files even if checksums match.",
                                    )
                                with gr.Column(scale=5, elem_classes=["hsvc-card"]):
                                    gr.HTML(_section_header("Cache Actions & Inventory", "Verify or inspect cached files on disk"))
                                    with gr.Row(elem_classes=["hsvc-cta"]):
                                        dl_btn = gr.Button("Download Selected", variant="primary")
                                        cache_btn = gr.Button("Inspect Local Cache", variant="secondary")
                                    dl_log = gr.Textbox(
                                        label="Download / Cache Log",
                                        lines=13,
                                        interactive=False,
                                        elem_classes=["hsvc-meta"],
                                    )

                            def _do_downloads(selected: List[str], force: bool):
                                if not selected:
                                    return "Select at least one asset to download."
                                out: List[str] = []
                                for label in selected:
                                    key = label.split(" ", 1)[0]
                                    if key in PRETRAINED_MODELS:
                                        p = download_pretrained(key, cache_dir=cache_dir, force=bool(force))
                                        out.append(f"[OK] {key} -> {p}")
                                    elif key.startswith("HSTTS"):
                                        p = download_tts_base(cache_dir=cache_dir)
                                        out.append(f"[OK] HSTTS -> {p}")
                                    elif key == "HSPE":
                                        for var in ("offline", "fast"):
                                            p = download_hspe(variant=var, cache_dir=cache_dir, force=bool(force))
                                            out.append(f"[OK] HSPE ({var}) -> {p}")
                                    elif key == "RMVPE":
                                        p = download_rmvpe(cache_dir=cache_dir, force=bool(force))
                                        out.append(f"[OK] RMVPE -> {p}")
                                    elif key == "SwiftF0":
                                        p = download_swiftf0(cache_dir=cache_dir, force=bool(force))
                                        out.append(f"[OK] SwiftF0 -> {p}")
                                    elif key == "SpIn":
                                        load_embedder("spin-v2", cache_dir=cache_dir)
                                        out.append("[OK] SpIn v2 embedder cached and verified.")
                                return "\n".join(out)

                            def _inspect_cache():
                                root = get_cache_dir(cache_dir)
                                files: List[Tuple[str, float]] = []
                                total = 0
                                for p in sorted(root.rglob("*")):
                                    if p.is_file():
                                        sz = p.stat().st_size
                                        total += sz
                                        files.append((str(p.relative_to(root)), sz / 1e6))
                                header = [
                                    f"Cache directory: {root}",
                                    f"Total cached   : {total / 1e6:.2f} MB ({len(files)} file(s))",
                                    f"Default HSTTS  : {'cached' if default_tts_model_path(cache_dir).is_file() else 'not downloaded'}",
                                    "",
                                ]
                                return "\n".join(header + [f"  {mb:7.2f} MB  {rel}" for rel, mb in files])

                            dl_btn.click(fn=_do_downloads, inputs=[dl_items, dl_force], outputs=dl_log)
                            cache_btn.click(fn=_inspect_cache, outputs=dl_log)

    return demo


def launch_app(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
    inbrowser: bool = False,
    cache_dir: Optional[str] = None,
) -> None:
    """Build and launch the standalone HSVC Gradio server."""
    demo = build_app(cache_dir=cache_dir)
    launch_kwargs: Dict[str, Any] = {
        "server_name": host,
        "server_port": int(port),
        "share": bool(share),
        "inbrowser": bool(inbrowser),
    }
    if _gradio_major() >= 6:
        launch_kwargs["theme"] = getattr(demo, "_hsvc_theme", None)
        launch_kwargs["css"] = getattr(demo, "_hsvc_css", None)
    demo.queue().launch(**launch_kwargs)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="hsvc ui",
        description="Launch the minimal standalone HSVC Gradio web interface.",
    )
    parser.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"), help="Bind host (default: 127.0.0.1; use 0.0.0.0 for LAN/Spaces).")
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")), help="Server port (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument("--open", dest="inbrowser", action="store_true", help="Open automatically in the default browser.")
    parser.add_argument("--cache-dir", default=None, help="Override HSVC weight cache directory.")
    args = parser.parse_args(argv)
    launch_app(
        host=args.host,
        port=args.port,
        share=args.share,
        inbrowser=args.inbrowser,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
