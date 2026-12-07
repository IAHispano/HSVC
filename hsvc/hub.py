"""Model, predictor, and embedder download & cache helpers for standalone HSVC."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Dict, Optional, Tuple
import urllib.request

DEFAULT_HSVC_REPO = "https://huggingface.co/IAHispano/HSVC-Base-48k_v4.1_21M/resolve/main"
HSVC_V3_REPO = "https://huggingface.co/IAHispano/HSVC-Base-48k_v3_21M/resolve/main"
HSVC_V2_REPO = "https://huggingface.co/IAHispano/HSVC-Base-48k_v2_21M/resolve/main"
DEFAULT_APPLIO_RESOURCES = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources"
BASE_TTS_FILENAME = "hstts-v3-base.pth"
BASE_TTS_URL = (
    "https://huggingface.co/IAHispano/HSTTS-Base-48k_v3_31M/resolve/"
    "45eaea9b304eed9686132f49f617ab703a3df005/HSTTS-Base-48k_v3_31M.pth"
)
BASE_TTS_SHA256 = "e2da722a1eea1021c52f915c4a449a74be48b0556a2ded8e691b7f9b70028ba9"

PRETRAINED_MODELS: Dict[str, Tuple[str, str, str]] = {
    "v4.1": (
        "HSVC-Base-48k_v4.1_21M.pth",
        f"{DEFAULT_HSVC_REPO}/HSVC-Base-48k_v4.1_21M.pth",
        "55c4b44d165310a2530fea68bc18a07c6c7cb82db2f709afb9a12405b0c3cc94",
    ),
    "v4.1-fp16": (
        "HSVC-Base-48k_v4.1_21M_fp16.pth",
        f"{DEFAULT_HSVC_REPO}/HSVC-Base-48k_v4.1_21M_fp16.pth",
        "acc437c8e4cb065f546d1428e0174ab270f2122f28c4239ce188ce503b81c9ce",
    ),
    "v4.1-disc": (
        "HSVC-Base-48k_v4.1_21M_d.pth",
        f"{DEFAULT_HSVC_REPO}/HSVC-Base-48k_v4.1_21M_d.pth",
        "ce702d965d3885d99aa2acfe27c0d5ae7261af18ee792b69f7367d360fe559d1",
    ),
    "v3": (
        "HSVC-Base-48k_v3_21M.pth",
        f"{HSVC_V3_REPO}/HSVC-Base-48k_v3_21M.pth",
        "e1830f95e40791cf08e41da503dbdd99c6b5a232024f6c473f0cfa370c857327",
    ),
    "v3-fp16": (
        "HSVC-Base-48k_v3_21M_fp16.pth",
        f"{HSVC_V3_REPO}/HSVC-Base-48k_v3_21M_fp16.pth",
        "a913e645fa1ce7f146cdbca5eca4dc35464bdc2e6de1cb8368de53e40dc0e0c7",
    ),
    "v3-disc": (
        "HSVC-Base-48k_v3_21M_d.pth",
        f"{HSVC_V3_REPO}/HSVC-Base-48k_v3_21M_d.pth",
        "85ab8d911fe2068c89b344242fc970687dd6b77dd562ffb87a0afdd2780067e6",
    ),
    "v2": (
        "HSVC-Base-48k_v2_21M.pth",
        f"{HSVC_V2_REPO}/HSVC-Base-48k_v2_21M.pth",
        "8d3cbf8ea14377e404ccd84c0c7a470686371d5e223f86a1aed52dd77e3d467c",
    ),
    "v2-fp16": (
        "HSVC-Base-48k_v2_21M_fp16.pth",
        f"{HSVC_V2_REPO}/HSVC-Base-48k_v2_21M_fp16.pth",
        "48943469f97206ea8cf72cba1ed48f228cd58f3a4aa3cb6459e31f5589bd20a1",
    ),
    "v2-disc": (
        "HSVC-Base-48k_v2_21M_d.pth",
        f"{HSVC_V2_REPO}/HSVC-Base-48k_v2_21M_d.pth",
        "834deec81f2d7d28e5e800c43ce8f5602bd6291774d607c7b83c80758c2f132d",
    ),
}
PRETRAINED_ALIASES = {
    "default": "v4.1",
    "latest": "v4.1",
    "v4_1": "v4.1",
    "v4_1-fp16": "v4.1-fp16",
    "v4_1-disc": "v4.1-disc",
    "hsvc_base_48k": "v4.1",
    "hsvc-base-48k": "v4.1",
    "hsvc_base_48k_fp16": "v4.1-fp16",
    "hsvc_base_48k_d": "v4.1-disc",
    "fp16": "v4.1-fp16",
    "disc": "v4.1-disc",
}

EMBEDDER_SUBDIRS: Dict[str, str] = {
    "contentvec": "contentvec",
    "spin": "spin",
    "spin-v2": "spin-v2",
    "chinese-hubert-base": "chinese_hubert_base",
    "japanese-hubert-base": "japanese_hubert_base",
    "korean-hubert-base": "korean_hubert_base",
}

RMVPE_URL = f"{DEFAULT_APPLIO_RESOURCES}/predictors/rmvpe.pt"
SWIFT_URL = f"{DEFAULT_APPLIO_RESOURCES}/predictors/swift.onnx"


def get_cache_dir(cache_dir: Optional[str] = None) -> Path:
    """Return the HSVC cache directory (``$HSVC_CACHE_DIR`` or ``~/.cache/hsvc``)."""
    root = cache_dir or os.environ.get("HSVC_CACHE_DIR") or os.path.join(Path.home(), ".cache", "hsvc")
    p = Path(root).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_config_path(name: str = "48000_v4_spec") -> str:
    """Resolve a bundled HSVC config JSON (e.g. ``'48000_v4_spec'``, ``'48000_v4'``, ``'48000_base'``, or ``'48000'``) or an explicit path."""
    if os.path.isfile(name):
        return name
    stem = name[:-5] if name.endswith(".json") else name
    candidate = Path(__file__).resolve().parent / "configs" / f"{stem}.json"
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Unknown HSVC config '{name}'. Expected a path or one of: 48000_v4_spec, 48000_v4, 48000_base, 48000"
        )
    return str(candidate)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, sha256: Optional[str] = None, force: bool = False) -> Path:
    """Atomically download ``url`` to ``dest`` with optional SHA-256 verification."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.is_file():
        if sha256 is None or _sha256_file(dest) == sha256:
            return dest

    print(f"[HSVC] Downloading {url} -> {dest}", flush=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "hsvc-package/2.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        if sha256 is not None:
            actual = _sha256_file(tmp_path)
            if actual != sha256:
                raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {sha256}, got {actual}")
        os.replace(tmp_path, dest)
        return dest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def download_pretrained(
    variant: str = "v4.1",
    cache_dir: Optional[str] = None,
    force: bool = False,
) -> str:
    """Download and cache an official HSVC pretrained checkpoint.

    Args:
        variant: ``"v4.1"`` (default FP32 generator, 83.2 MiB), ``"v4.1-fp16"`` (FP16 generator, 41.7 MiB),
            ``"v4.1-disc"`` (12-head MultiDomainSANDiscriminator, 19.4 MiB), or legacy ``"v3"`` / ``"v2"`` variants.
    """
    key = PRETRAINED_ALIASES.get(variant.lower(), variant.lower())
    if key not in PRETRAINED_MODELS:
        raise ValueError(f"Unknown pretrained variant '{variant}'. Choose from: {list(PRETRAINED_MODELS)}")
    filename, url, digest = PRETRAINED_MODELS[key]
    base_override = os.environ.get("HSVC_PRETRAIN_URL") or os.environ.get("APPLIO_HSVC_PRETRAIN_URL")
    if base_override:
        url = f"{base_override.rstrip('/')}/{filename}"
    dest = get_cache_dir(cache_dir) / "pretrained" / filename
    return str(download_file(url, dest, sha256=digest, force=force))


def default_tts_model_path(cache_dir: Optional[str] = None) -> Path:
    """Return the cache location for the official HSTTS base."""
    return get_cache_dir(cache_dir) / "tts" / BASE_TTS_FILENAME


def download_tts_base(cache_dir: Optional[str] = None) -> Path:
    """Download and verify the official HSTTS base when it is missing or damaged."""
    dest = default_tts_model_path(cache_dir)
    return download_file(BASE_TTS_URL, dest, sha256=BASE_TTS_SHA256)


def is_pretrained_variant(name: str) -> bool:
    """Return True if ``name`` is a known official HSVC pretrained variant or alias."""
    key = name.strip().lower()
    return key in PRETRAINED_MODELS or key in PRETRAINED_ALIASES


def resolve_model_path(
    model_or_variant: str,
    cache_dir: Optional[str] = None,
) -> str:
    """Resolve a local ``.pth`` path or auto-download an official pretrained variant (e.g. ``'v3'``, ``'v3-fp16'``, ``'v2'``)."""
    if os.path.isfile(model_or_variant):
        return model_or_variant
    if is_pretrained_variant(model_or_variant):
        return download_pretrained(model_or_variant, cache_dir=cache_dir)
    raise FileNotFoundError(
        f"Model checkpoint not found: '{model_or_variant}'. "
        f"Pass a valid .pth file path or a pretrained variant ({list(PRETRAINED_MODELS)})."
    )


def download_rmvpe(cache_dir: Optional[str] = None, force: bool = False) -> str:
    """Download and cache the RMVPE pitch predictor weights (``rmvpe.pt``)."""
    dest = get_cache_dir(cache_dir) / "predictors" / "rmvpe.pt"
    return str(download_file(RMVPE_URL, dest, force=force))


def download_swiftf0(cache_dir: Optional[str] = None, force: bool = False) -> str:
    """Download and cache the lightweight SwiftF0 ONNX predictor (``swift.onnx``)."""
    dest = get_cache_dir(cache_dir) / "predictors" / "swift.onnx"
    return str(download_file(SWIFT_URL, dest, force=force))


_HubertModelWithFinalProj = None


def _get_hubert_class():
    global _HubertModelWithFinalProj
    if _HubertModelWithFinalProj is None:
        from torch import nn
        from transformers import utils as transformers_utils
        from transformers.utils import import_utils

        # Guard against ROCm/minimal installs where torchvision is broken or unused
        if import_utils.is_torchvision_available():
            try:
                import torchvision  # noqa: F401
            except (ImportError, OSError, RuntimeError) as error:
                logging.getLogger(__name__).warning("Ignoring unavailable optional torchvision: %s", error)
                import_utils._torchvision_available = False
                import_utils.is_torchvision_available = lambda: False
                transformers_utils.is_torchvision_available = lambda: False
                if hasattr(import_utils, "is_torchvision_v2_available"):
                    import_utils.is_torchvision_v2_available = lambda: False
                if hasattr(transformers_utils, "is_torchvision_v2_available"):
                    transformers_utils.is_torchvision_v2_available = lambda: False

        from transformers import HubertModel

        class _RealHubertModelWithFinalProj(HubertModel):
            def __init__(self, config):
                super().__init__(config)
                self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)

        _HubertModelWithFinalProj = _RealHubertModelWithFinalProj
    return _HubertModelWithFinalProj


def load_embedder(
    embedder_name: str = "contentvec",
    cache_dir: Optional[str] = None,
):
    """Load a ContentVec / HuBERT speech embedder, downloading from Hugging Face if not cached."""
    if os.path.isdir(embedder_name):
        model_dir = Path(embedder_name)
    else:
        key = embedder_name.lower()
        if key not in EMBEDDER_SUBDIRS:
            raise ValueError(
                f"Unknown embedder '{embedder_name}'. Choose a local folder or one of: {list(EMBEDDER_SUBDIRS)}"
            )
        sub = EMBEDDER_SUBDIRS[key]
        model_dir = get_cache_dir(cache_dir) / "embedders" / sub
        download_file(f"{DEFAULT_APPLIO_RESOURCES}/embedders/{sub}/pytorch_model.bin", model_dir / "pytorch_model.bin")
        download_file(f"{DEFAULT_APPLIO_RESOURCES}/embedders/{sub}/config.json", model_dir / "config.json")

    hubert_cls = _get_hubert_class()
    return hubert_cls.from_pretrained(str(model_dir))
