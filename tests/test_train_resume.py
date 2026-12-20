"""Regression tests for scheduler resume persistence and embedder metadata in HSVC training."""

import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from hsvc.hub import get_config_path
from hsvc.vc.model import HSVCConfig, HSVCGenerator
from hsvc.vc.train import train_hsvc


def _make_synthetic_dataset(root: Path, n_clips: int = 2) -> tuple[str, str]:
    wav_dir = root / "wavs"
    feat_dir = root / "features"
    wav_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    sr = 48000
    n_samples = sr  # 1.0s
    t = np.arange(n_samples, dtype=np.float32) / sr
    entries = []
    for i in range(n_clips):
        wav = 0.2 * np.sin(2.0 * np.pi * (200.0 + 20.0 * i) * t).astype(np.float32)
        wav_path = wav_dir / f"clip_{i}.wav"
        sf.write(wav_path, wav, sr)
        cid = f"clip_{i}"
        sub = feat_dir / "00"
        sub.mkdir(exist_ok=True)
        # Dummy compact features matching 100 Hz / 50 Hz grids
        n100 = 100
        n50 = 50
        c50 = np.random.default_rng(i).standard_normal((n50, 768)).astype(np.float32) * 0.1
        scale = np.max(np.abs(c50), axis=1).astype(np.float32) / 127.0 + 1e-6
        q = np.clip(np.round(c50 / scale[:, None]), -127, 127).astype(np.int8)
        np.savez(
            feat_dir / f"{cid}.npz",
            n_frames=np.int32(n100),
            content_q=q,
            content_scale=scale,
            f0_100hz=np.full(n100, 200.0, dtype=np.float32),
            vuv_conf=np.ones(n100, dtype=np.float32),
            energy_db=np.full(n100, -18.0, dtype=np.float32),
            hf_energy_db=np.full(n100, -30.0, dtype=np.float32),
        )
        entries.append(
            {
                "id": cid,
                "path": str(wav_path),
                "speaker": "spk0",
                "sid": 0,
                "duration": 1.0,
                "sr": sr,
            }
        )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps({"train": entries}, indent=2))
    return str(manifest_path), str(feat_dir)


def test_resume_persists_scheduler_state_and_embedder_metadata(tmp_path):
    manifest, feat_dir = _make_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "run"
    cfg_path = tmp_path / "tiny.json"
    cfg = json.loads(Path(get_config_path("48000_v4_spec")).read_text())
    cfg["model"].update(
        {
            "bottleneck_dim": 32,
            "hidden_dim": 32,
            "dec_hidden_dim": 32,
            "num_enc_blocks": 1,
            "num_dec_1d_blocks": 1,
            "num_spec_2d_blocks": 1,
            "spec_2d_channels": 8,
            "erb_2d_bins": 16,
            "n_erb_bands": 32,
            "num_speakers": 4,
            "spk_emb_dim": 32,
            "num_prototypes": 4,
            "use_v4_vocoder": False,
        }
    )
    cfg["train"].update(
        {
            "crop_frames": 32,
            "disc_frames": 16,
            "adv_warmup_steps": 0,
            "use_v4_disc": False,
        }
    )
    cfg_path.write_text(json.dumps(cfg))

    # Step 1: train 1 step from scratch and inspect resume checkpoint
    pkg = train_hsvc(
        manifest_path=manifest,
        feat_dir=feat_dir,
        output_dir=str(out_dir),
        model_name="tiny_test",
        config_path=str(cfg_path),
        base_package="",
        base_discriminator="",
        steps=1,
        batch_size=2,
        device="cpu",
        embedder="spin-v2",
        save_every_epoch=1,
        save_only_latest=True,
    )
    resume_ck = torch.load(out_dir / "G_hsvc_latest.pt", map_location="cpu", weights_only=False)
    assert "sched_g" in resume_ck and "sched_d" in resume_ck
    assert resume_ck["sched_g"]["last_epoch"] == 1
    assert resume_ck["sched_d"]["last_epoch"] == 1

    exported = torch.load(pkg, map_location="cpu", weights_only=True)
    assert exported["embedder_model"] == "spin-v2"

    # Step 2: resume to step 2 and confirm scheduler advances cleanly
    train_hsvc(
        manifest_path=manifest,
        feat_dir=feat_dir,
        output_dir=str(out_dir),
        model_name="tiny_test",
        config_path=str(cfg_path),
        base_package="",
        base_discriminator="",
        steps=2,
        batch_size=2,
        device="cpu",
        embedder="spin-v2",
        save_every_epoch=1,
        save_only_latest=True,
    )
    resume_ck2 = torch.load(out_dir / "G_hsvc_latest.pt", map_location="cpu", weights_only=False)
    assert resume_ck2["step"] == 2
    assert resume_ck2["sched_g"]["last_epoch"] == 2
    assert resume_ck2["sched_d"]["last_epoch"] == 2


def test_domain_invariant_ft_augmentations_train_only():
    cfg = HSVCConfig(
        bottleneck_dim=32,
        hidden_dim=32,
        spk_dim=32,
        num_protos=4,
        n_enc_layers=1,
        n_dec_1d_layers=1,
        n_spec_2d_layers=1,
        spec_2d_channels=8,
        erb_2d_bins=16,
        n_erb_bands=32,
        num_speakers=4,
        use_v4_vocoder=False,
    )
    gen = HSVCGenerator(cfg)
    gen._ft_f0_jitter_prob = 1.0
    gen._ft_f0_jitter_semitones = 12.0
    gen._ft_hf_drop_prob = 1.0
    gen._ft_src_mag_drop_prob = 1.0

    B, T = 2, 20
    f0 = torch.full((B, T), 200.0)
    vuv = torch.ones((B, T))
    e_db = torch.full((B, T), -18.0)
    hf_db = torch.full((B, T), -28.0)
    f0[:, :5] = 0.0
    vuv[:, :5] = 0.0

    # In eval() mode, augmentations MUST be deterministic no-ops
    gen.eval()
    p_eval1, g_eval1 = gen.build_prosody_features(f0, vuv, e_db, hf_db)
    p_eval2, g_eval2 = gen.build_prosody_features(f0, vuv, e_db, hf_db)
    torch.testing.assert_close(p_eval1, p_eval2)
    torch.testing.assert_close(g_eval1, g_eval2)

    # In train() mode, prosody F0 jitter alters log_f0 and hf_drop attenuates unv_hf_cue
    torch.manual_seed(0)
    gen.train()
    p_tr, g_tr = gen.build_prosody_features(f0, vuv, e_db, hf_db)
    torch.testing.assert_close(g_tr, g_eval1)  # silence gate must remain exact
    assert not torch.allclose(p_tr[:, 5:, 0], p_eval1[:, 5:, 0])
    assert float(p_tr[:, :5, -1].mean()) < float(p_eval1[:, :5, -1].mean())

