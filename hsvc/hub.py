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

DEFAULT_HSVC_REPO = "https://huggingface.co/IAHispano/HSVC-Base-48k_v5_21M/resolve/main"
DEFAULT_ASSET_BASE_URL = os.environ.get(
    "HSVC_ASSET_BASE_URL",
    "https://huggingface.co/IAHispano/Applio/resolve/main/Resources",
).rstrip("/")
BASE_TTS_FILENAME = "HSTTS-Base-48k_v5_31M.pth"
BASE_TTS_URL = "https://huggingface.co/IAHispano/HSTTS-Base-48k_v5_31M/resolve/main/HSTTS-Base-48k_v5_31M.pth"
BASE_TTS_SHA256: Optional[str] = "8729537ebe118d9dc54bd09c43e40bb302cad5bf8deecce8b861e1076b9e9466"

PRETRAINED_MODELS: Dict[str, Tuple[str, str, str]] = {
    "v5": (
        "HSVC-Base-48k_v5_21M.pth",
        f"{DEFAULT_HSVC_REPO}/HSVC-Base-48k_v5_21M.pth",
        "aa37d08b03a6e0ee31852fcae65314fe490428192ed435674ee5dceae5be3763",
    ),
    "v5-fp16": (
        "HSVC-Base-48k_v5_21M_fp16.pth",
        f"{DEFAULT_HSVC_REPO}/HSVC-Base-48k_v5_21M_fp16.pth",
        "52835da0d3c95834ec86808d35d31680c5dd930c1915c9ad74bc6efb9efca5eb",
    ),
    "v5-disc": (
        "HSVC-Base-48k_v5_21M_d.pth",
        f"{DEFAULT_HSVC_REPO}/HSVC-Base-48k_v5_21M_d.pth",
        "c463d0f088550739a5851e3f36e841d3004d5f1d2e17d99daa5f0a7fc17c58ce",
    ),
    "v5-ref-encoder": (
        "HSVC-Base-48k_v5_21M_ref_encoder.pth",
        f"{DEFAULT_HSVC_REPO}/HSVC-Base-48k_v5_21M_ref_encoder.pth",
        "c53e15efa0726497f5c20a0d91e5bf066ef48d6c67976c4159ace5df518aa784",
    ),
    "v5-ref-encoder-fp16": (
        "HSVC-Base-48k_v5_21M_ref_encoder_fp16.pth",
        f"{DEFAULT_HSVC_REPO}/HSVC-Base-48k_v5_21M_ref_encoder_fp16.pth",
        "7be85ce8508065d1a5ac97ec5c90782688c7e671e813801626a8e6625c456091",
    ),
}
PRETRAINED_ALIASES = {
    "default": "v5",
    "latest": "v5",
    "hsvc_base_48k": "v5",
    "hsvc-base-48k": "v5",
    "hsvc_base_48k_fp16": "v5-fp16",
    "hsvc_base_48k_d": "v5-disc",
    "fp16": "v5-fp16",
    "disc": "v5-disc",
    "ref-encoder": "v5-ref-encoder",
    "ref-encoder-fp16": "v5-ref-encoder-fp16",
}

EMBEDDER_SUBDIRS: Dict[str, str] = {
    "contentvec": "contentvec",
    "spin": "spin",
    "spin-v2": "spin-v2",
    "chinese-hubert-base": "chinese_hubert_base",
    "japanese-hubert-base": "japanese_hubert_base",
    "korean-hubert-base": "korean_hubert_base",
}

RMVPE_URL = f"{DEFAULT_ASSET_BASE_URL}/predictors/rmvpe.pt"
SWIFT_URL = f"{DEFAULT_ASSET_BASE_URL}/predictors/swift.onnx"
HSPE_OFFLINE_URL = "https://huggingface.co/IAHispano/HSPE/resolve/main/v2.0.0/hspe_offline.onnx"
HSPE_OFFLINE_SHA256 = "c410a98ca3c3033c20bd26c0123ffdba8fd5822110b30a48f257aad4f4de357a"
HSPE_FAST_URL = "https://huggingface.co/IAHispano/HSPE/resolve/main/v2.0.0/hspe_fast.onnx"
HSPE_FAST_SHA256 = "690cbbdd7637d8b26ae25842798fde17656f6ab28206709370decc91c3161632"


def get_cache_dir(cache_dir: Optional[str] = None) -> Path:
    """Return the HSVC cache directory (``$HSVC_CACHE_DIR`` or ``~/.cache/hsvc``)."""
    root = cache_dir or os.environ.get("HSVC_CACHE_DIR") or os.path.join(Path.home(), ".cache", "hsvc")
    p = Path(root).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_config_path(name: str = "48000_v5") -> str:
    """Resolve a bundled HSVC config JSON (e.g. ``'48000_v5'``) or an explicit path."""
    if os.path.isfile(name):
        return name
    stem = name[:-5] if name.endswith(".json") else name
    candidate = Path(__file__).resolve().parent / "configs" / f"{stem}.json"
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Unknown HSVC config '{name}'. Expected a path or a bundled config such as '48000_v5'."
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
    variant: str = "v5",
    cache_dir: Optional[str] = None,
    force: bool = False,
) -> str:
    """Download and cache an official HSVC V5 pretrained checkpoint.

    Args:
        variant: ``"v5"`` (default FP32 generator, 83.2 MiB), ``"v5-fp16"`` (FP16 generator, 41.7 MiB),
            ``"v5-disc"`` (12-head MultiDomainSANDiscriminator, 19.4 MiB), ``"v5-ref-encoder"``, or
            ``"v5-ref-encoder-fp16"``.
    """
    key = PRETRAINED_ALIASES.get(variant.lower(), variant.lower())
    if key not in PRETRAINED_MODELS:
        raise ValueError(f"Unknown pretrained variant '{variant}'. Choose from: {list(PRETRAINED_MODELS)}")
    filename, url, digest = PRETRAINED_MODELS[key]
    base_override = os.environ.get("HSVC_PRETRAIN_URL")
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
    """Resolve a local ``.pth`` path or auto-download an official V5 pretrained variant (e.g. ``'v5'``, ``'v5-fp16'``)."""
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


def download_hspe(
    variant: str = "offline",
    cache_dir: Optional[str] = None,
    force: bool = False,
) -> str:
    """Download and verify the HSPE ONNX predictor (``variant="offline"`` or ``"fast"``)."""
    key = variant.strip().lower().replace("-", "_")
    if key in ("fast", "hspe_fast", "realtime"):
        dest = get_cache_dir(cache_dir) / "predictors" / "hspe_fast_v2.0.0.onnx"
        return str(download_file(HSPE_FAST_URL, dest, sha256=HSPE_FAST_SHA256, force=force))
    if key in ("offline", "hspe", "hspe_offline"):
        dest = get_cache_dir(cache_dir) / "predictors" / "hspe_offline_v2.0.0.onnx"
        return str(download_file(HSPE_OFFLINE_URL, dest, sha256=HSPE_OFFLINE_SHA256, force=force))
    raise ValueError(f"Unknown HSPE variant '{variant}'. Choose 'offline' or 'fast'.")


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
    embedder_name: str = "spin-v2",
    cache_dir: Optional[str] = None,
):
    """Load a SpIn v2 / ContentVec / HuBERT speech embedder, downloading from Hugging Face if not cached."""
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
        download_file(f"{DEFAULT_ASSET_BASE_URL}/embedders/{sub}/pytorch_model.bin", model_dir / "pytorch_model.bin")
        download_file(f"{DEFAULT_ASSET_BASE_URL}/embedders/{sub}/config.json", model_dir / "config.json")

    hubert_cls = _get_hubert_class()
    return hubert_cls.from_pretrained(str(model_dir))
