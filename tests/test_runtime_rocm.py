"""Unit tests for GPU backend detection, AMD ROCm/ZLUDA compatibility safeguards, and training precision."""

from __future__ import annotations

import json
import os
from unittest import mock

import numpy as np
import pytest
import soundfile as sf
import torch

from hsvc import (
    HSVCConfig,
    HSVCGenerator,
    configure_training_runtime,
    detect_gpu_environment,
    is_amd_gpu,
)
from hsvc.vc.prepare_pretrain import feat_path_for, quantize_content_int8
from hsvc.vc.train import train_hsvc


def _mock_gpu(
    monkeypatch,
    *,
    name: str,
    hip: str | None = None,
    cuda: str | None = "12.8",
    bf16: bool = True,
    platform: str = "linux",
):
    monkeypatch.setattr("hsvc.runtime.sys.platform", platform)
    monkeypatch.setattr("hsvc.runtime.torch.version.hip", hip, raising=False)
    monkeypatch.setattr("hsvc.runtime.torch.version.cuda", cuda, raising=False)
    monkeypatch.setattr("hsvc.runtime.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("hsvc.runtime.torch.cuda.current_device", lambda: 0)
    monkeypatch.setattr("hsvc.runtime.torch.cuda.get_device_name", lambda _idx=0: name)
    monkeypatch.setattr("hsvc.runtime.torch.cuda.is_bf16_supported", lambda: bf16)


def test_windows_rocm_rx9070xt_enforces_fp32_and_disables_miopen_benchmark(monkeypatch):
    """Regression test for Applio-App#43: RX 9070 XT (gfx1201) Windows ROCm."""
    monkeypatch.delenv("HSVC_PRECISION", raising=False)
    monkeypatch.delenv("HSVC_ALLOW_ROCM_AMP", raising=False)
    monkeypatch.delenv("HSVC_CUDNN_BENCHMARK", raising=False)
    _mock_gpu(
        monkeypatch,
        name="AMD Radeon RX 9070 XT",
        hip="7.17.26434",
        cuda=None,
        bf16=True,
        platform="win32",
    )

    for req in ("auto", "fp16", "bf16", "fp32"):
        rt = configure_training_runtime("cuda:0", precision=req, apply_torch_flags=False)
        assert rt.env.is_rocm is True
        assert rt.env.is_amd is True
        assert rt.env.is_windows is True
        assert rt.amd_compat_mode is True
        assert rt.precision == "fp32"
        assert rt.use_amp is False
        assert rt.amp_dtype == torch.float32
        assert rt.use_scaler is False
        assert rt.cudnn_benchmark is False
        assert rt.allow_tf32 is False
        assert rt.use_fused_adamw is False
        assert "AMD compatibility mode" in rt.summary_line()
        assert "ROCm/HIP 7.17.26434, Windows" in rt.summary_line()
        assert "precision=fp32" in rt.summary_line()
        if req in ("fp16", "bf16"):
            assert any("Windows" in n and "HSVC_ALLOW_ROCM_AMP=1" in n for n in rt.notes)

    # Explicit opt-in via allow_rocm_amp=True or HSVC_ALLOW_ROCM_AMP=1 honors bf16/fp16
    # while still keeping cudnn.benchmark=False and fused_adamw=False.
    rt_opt = configure_training_runtime("cuda:0", precision="fp16", allow_rocm_amp=True, apply_torch_flags=False)
    assert rt_opt.precision == "fp16"
    assert rt_opt.use_amp is True
    assert rt_opt.use_scaler is True
    assert rt_opt.cudnn_benchmark is False
    assert rt_opt.use_fused_adamw is False

    monkeypatch.setenv("HSVC_ALLOW_ROCM_AMP", "1")
    rt_env = configure_training_runtime("cuda:0", precision="bf16", apply_torch_flags=False)
    assert rt_env.precision == "bf16"
    assert rt_env.use_amp is True
    assert rt_env.use_scaler is False
    assert rt_env.cudnn_benchmark is False


def test_linux_rocm_and_zluda_compatibility_modes(monkeypatch):
    monkeypatch.delenv("HSVC_PRECISION", raising=False)
    monkeypatch.delenv("HSVC_ALLOW_ROCM_AMP", raising=False)
    monkeypatch.delenv("HSVC_CUDNN_BENCHMARK", raising=False)

    # Linux ROCm: auto -> safe fp32; explicit bf16 -> bf16 with cudnn.benchmark=False
    _mock_gpu(monkeypatch, name="AMD Radeon RX 7900 XTX", hip="6.3.42131", cuda=None, bf16=True, platform="linux")
    rt_auto = configure_training_runtime("cuda:0", precision="auto", apply_torch_flags=False)
    assert rt_auto.precision == "fp32" and rt_auto.use_amp is False and rt_auto.cudnn_benchmark is False

    rt_bf16 = configure_training_runtime("cuda:0", precision="bf16", apply_torch_flags=False)
    assert rt_bf16.precision == "bf16" and rt_bf16.use_amp is True and rt_bf16.cudnn_benchmark is False
    assert rt_bf16.use_fused_adamw is False

    # ZLUDA (AMD GPU without HIP): disables cuDNN, benchmark, AMP, fused AdamW
    _mock_gpu(monkeypatch, name="AMD Radeon RX 6800 XT [ZLUDA]", hip=None, cuda="11.8", bf16=False, platform="win32")
    assert is_amd_gpu("cuda:0") is True
    rt_zluda = configure_training_runtime("cuda:0", precision="fp16", apply_torch_flags=False)
    assert rt_zluda.env.is_zluda is True
    assert rt_zluda.cudnn_enabled is False
    assert rt_zluda.cudnn_benchmark is False
    assert rt_zluda.precision == "fp32"
    assert rt_zluda.use_amp is False


def test_nvidia_cuda_precision_selection_and_env_var(monkeypatch):
    monkeypatch.delenv("HSVC_PRECISION", raising=False)
    monkeypatch.delenv("HSVC_CUDNN_BENCHMARK", raising=False)
    _mock_gpu(monkeypatch, name="NVIDIA GeForce RTX 3060 Ti", hip=None, cuda="12.8", bf16=True, platform="linux")

    assert is_amd_gpu("cuda:0") is False
    rt_auto = configure_training_runtime("cuda:0", precision="auto", apply_torch_flags=False)
    assert rt_auto.precision == "bf16"
    assert rt_auto.use_amp is True
    assert rt_auto.use_scaler is False
    assert rt_auto.cudnn_benchmark is True
    assert rt_auto.allow_tf32 is True
    assert rt_auto.use_fused_adamw is True
    assert rt_auto.amd_compat_mode is False

    # HSVC_PRECISION env var overrides auto
    monkeypatch.setenv("HSVC_PRECISION", "fp16")
    rt_env = configure_training_runtime("cuda:0", precision="auto", apply_torch_flags=False)
    assert rt_env.precision == "fp16"
    assert rt_env.precision_source == "HSVC_PRECISION"
    assert rt_env.use_scaler is True

    # Explicit precision arg beats HSVC_PRECISION env var
    rt_fp32 = configure_training_runtime("cuda:0", precision="fp32", apply_torch_flags=False)
    assert rt_fp32.precision == "fp32"
    assert rt_fp32.use_amp is False
    assert rt_fp32.precision_source == "arg"

    # Older NVIDIA GPU without BF16 falls back cleanly to fp16
    _mock_gpu(monkeypatch, name="NVIDIA GeForce GTX 1080 Ti", hip=None, cuda="12.6", bf16=False, platform="linux")
    rt_old = configure_training_runtime("cuda:0", precision="bf16", apply_torch_flags=False)
    assert rt_old.precision == "fp16"
    assert rt_old.use_scaler is True
    assert rt_old.use_fused_adamw is False

    # Invalid precision raises ValueError
    with pytest.raises(ValueError, match="Unsupported training precision"):
        configure_training_runtime("cuda:0", precision="fp8", apply_torch_flags=False)


def test_cpu_device_and_train_hsvc_precision_logging(tmp_path, capsys):
    env = detect_gpu_environment("cpu")
    assert env.device_type == "cpu" and env.is_amd is False
    rt = configure_training_runtime("cpu", precision="fp16", apply_torch_flags=False)
    assert rt.precision == "fp32" and rt.use_amp is False and rt.cudnn_benchmark is False

    # Verify train_hsvc logs runtime & precision cleanly and completes in fp32
    sr = 48000
    hop = 480
    n_frames = 80
    stft = HSVCConfig.stft_params_for_sr(sr, ref_sr=48000)
    cfg = HSVCConfig(
        sample_rate=stft["sample_rate"],
        ref_sample_rate=48000,
        hop_in=stft["hop_in"],
        hop_dec=stft["hop_dec"],
        win_dec=stft["win_dec"],
        n_fft_dec=stft["n_fft_dec"],
        n_erb_bands=64,
        erb_2d_bins=32,
        num_speakers=4,
        content_dim=768,
        bottleneck_dim=64,
        hidden_dim=64,
        spk_dim=64,
        num_protos=4,
        n_enc_layers=2,
        n_dec_1d_layers=2,
        n_spec_2d_layers=2,
        spec_2d_channels=16,
        use_spec_res=False,
    )
    base_pkg = tmp_path / "base.pth"
    HSVCGenerator(cfg).eval().export_package(str(base_pkg), speaker_map={"spk_a": 0})
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(
        json.dumps(
            {
                "model": cfg.to_dict(),
                "train": {
                    "seed": 42,
                    "learning_rate": 3e-4,
                    "disc_learning_rate": 2e-4,
                    "finetune_timbre_lr": 6e-4,
                    "finetune_backbone_lr": 1e-4,
                    "betas": [0.8, 0.99],
                    "weight_decay": 1e-4,
                    "batch_size": 2,
                    "crop_frames": 40,
                    "disc_frames": 20,
                    "adv_warmup_steps": 100,
                    "swap_start_steps": 100,
                    "swap_every": 2,
                    "grl_weight": 0.25,
                    "ema_decay": 0.99,
                    "silence_aug_prob": 0.0,
                    "gain_aug_db": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    feat_dir = tmp_path / "features"
    items = []
    for idx in range(2):
        wp = tmp_path / f"c{idx}.wav"
        t = np.arange(n_frames * hop, dtype=np.float32) / sr
        sf.write(wp, 0.1 * np.sin(2.0 * np.pi * 220.0 * t), sr)
        cid = f"s0_{idx}"
        fp = feat_path_for(str(feat_dir), cid)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        cq, cscale = quantize_content_int8(np.random.randn(n_frames // 2, 768).astype(np.float32))
        np.savez(
            fp,
            content_q=cq,
            content_scale=cscale,
            f0_100hz=np.full(n_frames, 210.0, dtype=np.float32),
            vuv_conf=np.full(n_frames, 0.95, dtype=np.float16),
            energy_db=np.full(n_frames, -20.0, dtype=np.float16),
            hf_energy_db=np.full(n_frames, -35.0, dtype=np.float16),
            n_frames=np.int32(n_frames),
        )
        items.append({"id": cid, "path": str(wp), "sid": 0, "duration": 0.8})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"num_speakers": 1, "speaker_to_id": {"v": 0}, "train": items}), encoding="utf-8")

    capsys.readouterr()
    exported = train_hsvc(
        output_dir=str(tmp_path / "out"),
        model_name="v",
        manifest_path=str(manifest),
        feat_dir=str(feat_dir),
        config_path=str(cfg_file),
        base_package=str(base_pkg),
        base_discriminator="",
        steps=1,
        batch_size=2,
        device="cpu",
        precision="fp32",
        save_every_epoch=0,
    )
    assert os.path.isfile(exported)
    out = capsys.readouterr().out
    assert "[HSVC] Runtime:" in out
    assert "precision=fp32" in out
