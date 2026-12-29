"""GPU backend detection, AMD ROCm/ZLUDA compatibility safeguards, and training precision resolution."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch

VALID_PRECISIONS = ("auto", "fp32", "fp16", "bf16")


def _parse_env_bool(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return None


@dataclass(frozen=True)
class GPUEnvironment:
    """Detected compute backend properties for a target PyTorch device."""

    device: str
    device_type: str
    device_name: str
    is_rocm: bool
    hip_version: Optional[str]
    cuda_version: Optional[str]
    is_zluda: bool
    is_amd: bool
    is_windows: bool
    bf16_supported: bool

    def backend_label(self) -> str:
        if self.device_type != "cuda":
            return self.device_type.upper()
        os_tag = ", Windows" if self.is_windows else ""
        if self.is_rocm:
            ver = f" {self.hip_version}" if self.hip_version else ""
            return f"ROCm/HIP{ver}{os_tag}"
        if self.is_zluda:
            return f"ZLUDA{os_tag}"
        ver = f" {self.cuda_version}" if self.cuda_version else ""
        return f"CUDA{ver}{os_tag}"


@dataclass(frozen=True)
class TrainingRuntimeConfig:
    """Resolved precision and backend flags applied before training."""

    env: GPUEnvironment
    requested_precision: str
    precision_source: str
    precision: str
    use_amp: bool
    amp_dtype: torch.dtype
    use_scaler: bool
    cudnn_enabled: bool
    cudnn_benchmark: bool
    allow_tf32: bool
    use_fused_adamw: bool
    amd_compat_mode: bool
    notes: Tuple[str, ...] = ()

    def summary_line(self) -> str:
        req = (
            f"{self.requested_precision} via {self.precision_source}"
            if self.precision_source != "arg"
            else self.requested_precision
        )
        compat = " | AMD compatibility mode" if self.amd_compat_mode else ""
        return (
            f"{self.env.device_name} ({self.env.backend_label()}){compat} | "
            f"precision={self.precision} (requested={req}) | "
            f"cudnn_benchmark={'on' if self.cudnn_benchmark else 'off'} | "
            f"tf32={'on' if self.allow_tf32 else 'off'} | "
            f"fused_adamw={'on' if self.use_fused_adamw else 'off'}"
        )


def detect_gpu_environment(device: Optional[Union[str, torch.device]] = None) -> GPUEnvironment:
    """Inspect ``device`` and detect NVIDIA CUDA vs. AMD ROCm/HIP vs. ZLUDA vs. MPS/CPU."""
    if device is None:
        dev_str = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev_str = str(device)
    dev = torch.device(dev_str)
    is_win = sys.platform == "win32"

    if dev.type != "cuda":
        label = "Apple Silicon GPU (MPS)" if dev.type == "mps" else "CPU"
        return GPUEnvironment(
            device=dev_str,
            device_type=dev.type,
            device_name=label,
            is_rocm=False,
            hip_version=None,
            cuda_version=None,
            is_zluda=False,
            is_amd=False,
            is_windows=is_win,
            bf16_supported=False,
        )

    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)
    is_rocm = hip_ver is not None

    dev_name = dev_str
    try:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        dev_name = str(torch.cuda.get_device_name(idx))
    except Exception:
        dev_name = dev_str

    name_u = dev_name.upper()
    is_zluda = (not is_rocm) and ("AMD" in name_u or "RADEON" in name_u or "[ZLUDA]" in name_u)
    is_amd = is_rocm or is_zluda

    bf16_ok = False
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported())
    except Exception:
        bf16_ok = False

    return GPUEnvironment(
        device=dev_str,
        device_type="cuda",
        device_name=dev_name,
        is_rocm=is_rocm,
        hip_version=str(hip_ver) if hip_ver is not None else None,
        cuda_version=str(cuda_ver) if cuda_ver is not None else None,
        is_zluda=is_zluda,
        is_amd=is_amd,
        is_windows=is_win,
        bf16_supported=bf16_ok,
    )


def is_amd_gpu(device: Optional[Union[str, torch.device]] = None) -> bool:
    """Return True if ``device`` is backed by AMD ROCm/HIP or ZLUDA."""
    if device is not None and torch.device(device).type != "cuda":
        return False
    if device is None and not torch.cuda.is_available():
        return False
    return detect_gpu_environment(device).is_amd


def configure_training_runtime(
    device: Optional[Union[str, torch.device]] = None,
    precision: Optional[str] = "auto",
    *,
    cudnn_benchmark: Optional[bool] = None,
    allow_rocm_amp: bool = False,
    apply_torch_flags: bool = True,
) -> TrainingRuntimeConfig:
    """Resolve training precision and apply safe PyTorch backend flags.

    - Honors explicit ``precision`` (``fp32``, ``fp16``, ``bf16``, or ``auto``) and falls back
      to the ``HSVC_PRECISION`` environment variable when ``precision`` is ``auto``/unset.
    - Automatically activates AMD ROCm / ZLUDA compatibility mode (disabling MIOpen/cuDNN
      exhaustive solver auto-tuning ``cudnn.benchmark``, TF32, fused AdamW, and Flash/Mem-Eff
      SDP) to prevent MIOpen ``EvaluateInvokers`` hangs and Windows GPU driver crashes on
      RDNA 3/4 GPUs.
    - Defaults AMD ROCm (and enforces Windows ROCm unless ``allow_rocm_amp=True`` or
      ``HSVC_ALLOW_ROCM_AMP=1``) and ZLUDA to true FP32 training.
    """
    env = detect_gpu_environment(device)

    req_raw = (precision or "auto").strip().lower()
    source = "arg"
    if req_raw in ("", "auto"):
        env_prec = (os.environ.get("HSVC_PRECISION") or "").strip().lower()
        if env_prec in VALID_PRECISIONS and env_prec != "auto":
            req_raw = env_prec
            source = "HSVC_PRECISION"
        else:
            req_raw = "auto"
    if req_raw not in VALID_PRECISIONS:
        raise ValueError(f"Unsupported training precision '{precision}'. Choose from: {', '.join(VALID_PRECISIONS)}.")

    env_allow_rocm_amp = _parse_env_bool("HSVC_ALLOW_ROCM_AMP")
    eff_allow_rocm_amp = bool(allow_rocm_amp) or bool(env_allow_rocm_amp)

    if cudnn_benchmark is None:
        env_bench = _parse_env_bool("HSVC_CUDNN_BENCHMARK")
        if env_bench is not None:
            eff_bench = env_bench
        else:
            eff_bench = (env.device_type == "cuda") and (not env.is_amd)
    else:
        eff_bench = bool(cudnn_benchmark) and (env.device_type == "cuda")

    notes = []
    amd_compat = env.is_amd
    cudnn_enabled = not env.is_zluda
    allow_tf32 = (env.device_type == "cuda") and (not env.is_amd)
    use_fused_adamw = (env.device_type == "cuda") and (not env.is_amd) and env.bf16_supported

    if env.device_type != "cuda":
        eff_prec = "fp32"
        if req_raw in ("fp16", "bf16"):
            notes.append(f"Requested precision '{req_raw}' is only supported on CUDA/ROCm; using fp32 on {env.device_type}.")
    elif env.is_zluda:
        eff_prec = "fp32"
        eff_bench = False
        if req_raw in ("fp16", "bf16"):
            notes.append("ZLUDA detected: enforcing fp32 and disabling cuDNN/fused AdamW for stability.")
    elif env.is_rocm:
        if req_raw in ("auto", "fp32"):
            eff_prec = "fp32"
            if req_raw == "auto":
                notes.append(
                    "AMD ROCm detected: using safe fp32 precision and cudnn.benchmark=False "
                    "(pass --precision bf16/fp16 to opt in on Linux, or add --allow-rocm-amp on Windows)."
                )
        elif env.is_windows and not eff_allow_rocm_amp:
            eff_prec = "fp32"
            notes.append(
                f"AMD ROCm on Windows detected: overriding requested '{req_raw}' to safe fp32 and disabling "
                "cudnn.benchmark / fused AdamW to prevent MIOpen solver/driver crashes. "
                "Pass --allow-rocm-amp or set HSVC_ALLOW_ROCM_AMP=1 to override."
            )
        elif req_raw == "bf16":
            if env.bf16_supported:
                eff_prec = "bf16"
            else:
                eff_prec = "fp16"
                notes.append("GPU does not report BF16 support; falling back from bf16 to fp16.")
        else:
            eff_prec = "fp16"
    else:
        # Native NVIDIA CUDA
        if req_raw == "auto":
            eff_prec = "bf16" if env.bf16_supported else "fp16"
        elif req_raw == "bf16":
            if env.bf16_supported:
                eff_prec = "bf16"
            else:
                eff_prec = "fp16"
                notes.append("GPU does not report BF16 support; falling back from bf16 to fp16.")
        else:
            eff_prec = req_raw

    use_amp = (env.device_type == "cuda") and eff_prec in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if eff_prec == "bf16" else (torch.float16 if eff_prec == "fp16" else torch.float32)
    use_scaler = use_amp and (amp_dtype == torch.float16)

    if apply_torch_flags and env.device_type == "cuda":
        if env.is_rocm:
            os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
        if env.is_zluda:
            torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = eff_bench
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        if env.is_amd:
            try:
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
            except Exception:
                pass

    return TrainingRuntimeConfig(
        env=env,
        requested_precision=req_raw,
        precision_source=source,
        precision=eff_prec,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        use_scaler=use_scaler,
        cudnn_enabled=cudnn_enabled,
        cudnn_benchmark=eff_bench,
        allow_tf32=allow_tf32,
        use_fused_adamw=use_fused_adamw,
        amd_compat_mode=amd_compat,
        notes=tuple(notes),
    )
