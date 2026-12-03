"""Tests for checkpoint conversion, inspection, manifest building, CLI, and synthetic training smoke test."""

import json
import os

import numpy as np
import soundfile as sf
import torch

from hsvc import (
    HSVCConfig,
    HSVCGenerator,
    batch_convert_hsvc_checkpoint,
    convert_hsvc_checkpoint,
    inspect_checkpoint,
)
from hsvc.cli import main as cli_main
from hsvc.vc.prepare_pretrain import build_manifest_from_directory, feat_path_for, quantize_content_int8
from hsvc.vc.train import train_hsvc


def _write_tiny_checkpoint(path, sr=48000):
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
    gen = HSVCGenerator(cfg).eval()
    gen.export_package(str(path), speaker_map={"spk_a": 0, "spk_b": 1}, metadata={"model_name": "unit_tiny"})
    return cfg


def test_convert_sr_and_inspect_and_cli(tmp_path, capsys):
    src = tmp_path / "unit_48k.pth"
    _write_tiny_checkpoint(src, sr=48000)

    info = inspect_checkpoint(str(src))
    assert info["sample_rate"] == 48000
    assert info["num_named_speakers"] == 2
    assert info["use_spec_res"] is False

    out_32k = tmp_path / "unit_32k.pth"
    convert_hsvc_checkpoint(str(src), str(out_32k), target_sr=32000, fp16=True)
    info32 = inspect_checkpoint(str(out_32k))
    assert info32["sample_rate"] == 32000
    assert "float16" in info32["dtypes"]

    batch_dir = tmp_path / "batch"
    outs = batch_convert_hsvc_checkpoint(str(src), str(batch_dir), rates=[24000, 44100], fp16=False)
    assert len(outs) == 2
    assert inspect_checkpoint(outs[0])["sample_rate"] == 24000
    assert inspect_checkpoint(outs[1])["sample_rate"] == 44100

    # CLI info --json (clear earlier batch_convert stdout first)
    capsys.readouterr()
    cli_main(["info", str(out_32k), "--json"])
    captured = json.loads(capsys.readouterr().out)
    assert captured["sample_rate"] == 32000

    # CLI convert-sr
    cli_out = tmp_path / "cli_40k.pth"
    cli_main(["convert-sr", "--input", str(src), "--output", str(cli_out), "--target-sr", "40000", "--fp16"])
    assert inspect_checkpoint(str(cli_out))["sample_rate"] == 40000


def test_manifest_builder_and_quantize_content(tmp_path):
    sr = 48000
    for spk in ("spk1", "spk2"):
        d = tmp_path / "corpus" / spk
        d.mkdir(parents=True)
        wav = 0.1 * np.sin(2 * np.pi * 220.0 * np.arange(sr * 2, dtype=np.float32) / sr)
        sf.write(d / "clip0.wav", wav, sr)

    manifest_path = tmp_path / "manifest.json"
    manifest = build_manifest_from_directory(
        dataset_dir=str(tmp_path / "corpus"),
        manifest_out=str(manifest_path),
        min_sec=0.5,
        max_sec=10.0,
    )
    assert manifest["num_speakers"] == 2
    assert len(manifest["train"]) == 2

    c50 = np.random.randn(50, 768).astype(np.float32)
    cq, sc = quantize_content_int8(c50)
    recon = cq.astype(np.float32) * sc.astype(np.float32)[:, None]
    cos = np.sum(c50 * recon, axis=1) / (np.linalg.norm(c50, axis=1) * np.linalg.norm(recon, axis=1) + 1e-8)
    assert float(cos.mean()) > 0.999


def test_train_hsvc_synthetic_manifest_smoke(tmp_path):
    """Run a fast 2-step CPU fine-tuning smoke test with synthetic features."""
    sr = 48000
    hop = 480
    n_frames = 100
    base_pkg = tmp_path / "base_tiny.pth"
    cfg = _write_tiny_checkpoint(base_pkg, sr=sr)

    cfg_file = tmp_path / "tiny_cfg.json"
    cfg_file.write_text(
        json.dumps(
            {
                "architecture": "hsvc",
                "version": "test",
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
    train_items = []
    for idx in range(2):
        wav_path = tmp_path / f"clip_{idx}.wav"
        t = np.arange(n_frames * hop, dtype=np.float32) / sr
        wav = 0.1 * np.sin(2 * np.pi * (200.0 + 20.0 * idx) * t)
        sf.write(wav_path, wav, sr)
        cid = f"spk0_clip_{idx}"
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
        train_items.append({"id": cid, "path": str(wav_path), "sid": 0, "duration": 1.0})

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"num_speakers": 1, "speaker_to_id": {"my_voice": 0}, "train": train_items}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    exported = train_hsvc(
        output_dir=str(out_dir),
        model_name="my_voice",
        manifest_path=str(manifest_path),
        feat_dir=str(feat_dir),
        config_path=str(cfg_file),
        base_package=str(base_pkg),
        base_discriminator="",
        steps=2,
        batch_size=2,
        device="cpu",
        save_every_epoch=0,
    )
    assert os.path.isfile(exported)
    info = inspect_checkpoint(exported)
    assert info["sample_rate"] == 48000
    assert info["model_name"] == "my_voice"
