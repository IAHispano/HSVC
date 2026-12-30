"""Regression tests for BigVSAN fine-tune SAN equilibrium safeguards (v5.2.5):
  1. Per-head LeCam discriminator regularization (zero bias at equilibrium, restoring gradient on divergence)
  2. Stress verification preventing negative SAN discriminator collapse under long fine-tune budgets
  3. Resume persistence of equilibrium EMA state + backwards-compatible legacy CosineAnnealingLR resume
  4. Cross-SR partial pretrained discriminator loading (16 kHz loads 251/252 tensors from 48 kHz checkpoint)
  5. Bundled 48000_v5.json equilibrium defaults
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from hsvc import (
    HSVCConfig,
    HSVCGenerator,
    MultiDomainSANDiscriminator,
    bigvsan_discriminator_loss,
    get_config_path,
    lecam_discriminator_reg,
)
from hsvc.vc.prepare_pretrain import feat_path_for, quantize_content_int8
from hsvc.vc.train import train_hsvc
from hsvc.vocoder.discriminators import SANCompressedSTFTDisc, SANConv2d, SANPeriodDisc


def test_lecam_discriminator_reg_equilibrium_and_divergence():
    # At Nash equilibrium (real <= ema_fake and fake >= ema_real), LeCam penalty must be 0
    yr_eq = [(torch.full((2, 16), 0.4), torch.full((2, 16), 0.4))]
    yg_eq = [(torch.full((2, 16), 0.5), torch.full((2, 16), 0.5))]
    reg_eq, r_m, f_m = lecam_discriminator_reg(yr_eq, yg_eq, ema_real=[0.5], ema_fake=[0.4])
    assert float(reg_eq.item()) == 0.0
    assert abs(r_m[0] - 0.4) < 1e-5 and abs(f_m[0] - 0.5) < 1e-5

    # Per-head isolation: head 0 diverges strongly while head 1 stays at equilibrium
    rf0 = torch.full((2, 16), 2.5, requires_grad=True)
    ff0 = torch.full((2, 16), -2.0, requires_grad=True)
    rf1 = torch.full((2, 16), 0.4, requires_grad=True)
    ff1 = torch.full((2, 16), 0.5, requires_grad=True)
    reg, _, _ = lecam_discriminator_reg(
        [(rf0, rf0.detach()), (rf1, rf1.detach())],
        [(ff0, ff0.detach()), (ff1, ff1.detach())],
        ema_real=[0.5, 0.5],
        ema_fake=[0.4, 0.4],
    )
    assert float(reg.item()) > 4.0
    reg.backward()
    # Head 0 gets restoring gradients (positive on rf0 -> pushes down; negative on ff0 -> pushes up)
    assert float(rf0.grad.mean().item()) > 0.0
    assert float(ff0.grad.mean().item()) < 0.0
    # Head 1 remains untouched
    assert float(rf1.grad.abs().max().item()) == 0.0
    assert float(ff1.grad.abs().max().item()) == 0.0

    # Plain tensor inputs (non-SAN) also work
    reg_plain, _, _ = lecam_discriminator_reg([torch.full((2, 8), 2.0)], [torch.full((2, 8), -1.0)], [0.5], [0.5])
    assert float(reg_plain.item()) > 2.0


def test_san_equilibrium_prevents_negative_collapse_on_stress():
    """Verify LeCam + D-gate keep SAN discriminator loss strictly positive under aggressive single-speaker D updates."""
    torch.manual_seed(7)
    sr, samples = 16000, 3200
    t = torch.arange(samples, dtype=torch.float32) / sr
    clean = (0.2 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.1 * torch.sin(2.0 * math.pi * 440.0 * t)).view(1, 1, -1).repeat(2, 1, 1)

    discs = torch.nn.ModuleList(
        [
            SANPeriodDisc(3, max_channels=32),
            SANCompressedSTFTDisc(256, 64, 256, channels=16, first_channels=8, phase=False),
        ]
    )
    with torch.no_grad():
        for m in discs.modules():
            if isinstance(m, SANConv2d):
                m.scale.fill_(2.8)

    opt_d = torch.optim.AdamW(discs.parameters(), lr=1.2e-4, betas=(0.8, 0.99))
    ema_r, ema_f = None, None
    ema_loss_d = None
    losses_d = []

    for _ in range(30):
        fake = clean * 0.92 + 0.02 * torch.randn_like(clean)
        y_r, y_g = [], []
        for d in discs:
            r_out, _ = d(clean, san_training=True)
            g_out, _ = d(fake, san_training=True)
            y_r.append(r_out)
            y_g.append(g_out)
        ld, _, _ = bigvsan_discriminator_loss(y_r, y_g)
        ld_val = float(ld.item())
        losses_d.append(ld_val)
        lecam, rm, fm = lecam_discriminator_reg(y_r, y_g, ema_r, ema_f)
        ema_loss_d = ld_val if ema_loss_d is None else (0.90 * ema_loss_d + 0.10 * ld_val)
        if ld_val > 0.15 and ema_loss_d > 0.35:
            opt_d.zero_grad(set_to_none=True)
            (ld + 0.30 * lecam).backward()
            torch.nn.utils.clip_grad_norm_(discs.parameters(), 10.0)
            opt_d.step()
            for m in discs.modules():
                if isinstance(m, SANConv2d):
                    m.normalize_weight()
        if ema_r is None:
            ema_r, ema_f = list(rm), list(fm)
        else:
            ema_r = [0.98 * e + 0.02 * v for e, v in zip(ema_r, rm)]
            ema_f = [0.98 * e + 0.02 * v for e, v in zip(ema_f, fm)]

    assert min(losses_d) > 0.20, f"SAN discriminator collapsed below floor: min_d={min(losses_d):.3f}"
    assert all(math.isfinite(x) for x in losses_d)


def _make_tiny_ft_setup(tmp_path: Path, sr: int = 48000):
    stft = HSVCConfig.stft_params_for_sr(sr, ref_sr=48000)
    cfg = HSVCConfig(
        sample_rate=stft["sample_rate"],
        ref_sample_rate=48000,
        hop_in=stft["hop_in"],
        hop_dec=stft["hop_dec"],
        win_dec=stft["win_dec"],
        n_fft_dec=stft["n_fft_dec"],
        n_erb_bands=32,
        erb_2d_bins=16,
        num_speakers=4,
        content_dim=768,
        bottleneck_dim=32,
        hidden_dim=32,
        spk_dim=32,
        num_protos=4,
        n_enc_layers=1,
        n_dec_1d_layers=1,
        n_spec_2d_layers=1,
        spec_2d_channels=8,
        use_spec_res=False,
    )
    base_pkg = tmp_path / "base.pth"
    HSVCGenerator(cfg).eval().export_package(str(base_pkg), speaker_map={"spk0": 0})
    base_disc = tmp_path / "base_d.pth"
    torch.save(
        {"architecture": "hsvc_disc", "step": 1000, "model": MultiDomainSANDiscriminator(sample_rate=sr).state_dict()},
        base_disc,
    )

    cfg_dict = json.loads(Path(get_config_path("48000_v5")).read_text(encoding="utf-8"))
    cfg_dict["model"] = cfg.to_dict()
    cfg_dict["train"].update(
        {
            "crop_frames": 32,
            "disc_frames": 16,
            "finetune_adv_warmup_steps": 0,
            "finetune_warmup_steps": 2,
            "silence_aug_prob": 0.0,
            "gain_aug_db": 0.0,
        }
    )
    cfg_file = tmp_path / "tiny_ft.json"
    cfg_file.write_text(json.dumps(cfg_dict), encoding="utf-8")

    feat_dir = tmp_path / "features"
    n_frames = 60
    hop = stft["hop_in"]
    items = []
    for i in range(2):
        wp = tmp_path / f"clip_{i}.wav"
        t = np.arange(n_frames * hop, dtype=np.float32) / sr
        wav = (0.15 * np.sin(2.0 * np.pi * (200.0 + 30.0 * i) * t)).astype(np.float32)
        sf.write(wp, wav, sr)
        cid = f"c_{i}"
        fp = feat_path_for(str(feat_dir), cid)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        cq, cscale = quantize_content_int8(np.random.default_rng(i).standard_normal((n_frames // 2, 768)).astype(np.float32))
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
        items.append({"id": cid, "path": str(wp), "sid": 0, "duration": float(n_frames) / 100.0})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"num_speakers": 1, "speaker_to_id": {"v": 0}, "train": items}), encoding="utf-8")
    return str(manifest), str(feat_dir), str(cfg_file), str(base_pkg), str(base_disc)


def test_finetune_lecam_resume_and_legacy_scheduler_compat(tmp_path):
    manifest, feat_dir, cfg_file, base_pkg, base_disc = _make_tiny_ft_setup(tmp_path, sr=48000)
    out_dir = tmp_path / "ft_run"

    train_hsvc(
        output_dir=str(out_dir),
        model_name="v",
        manifest_path=manifest,
        feat_dir=feat_dir,
        config_path=cfg_file,
        base_package=base_pkg,
        base_discriminator=base_disc,
        steps=3,
        batch_size=2,
        device="cpu",
        save_every_epoch=1,
        save_only_latest=True,
        embed_index=False,
    )
    ckpt_path = out_dir / "G_hsvc_latest.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ck["step"] == 3
    assert ck["ema_loss_d"] is not None and math.isfinite(ck["ema_loss_d"])
    assert isinstance(ck["lecam_ema_real"], list) and len(ck["lecam_ema_real"]) == 12
    assert isinstance(ck["lecam_ema_fake"], list) and len(ck["lecam_ema_fake"]) == 12
    assert 0.0 <= float(ck["ema_d_update_rate"]) <= 1.0

    # Simulate resuming from a legacy v5.2.4 CosineAnnealingLR checkpoint (incompatible sched dict)
    ck["sched_g"] = {"T_max": 100, "eta_min": 1e-5, "last_epoch": 3}
    ck["sched_d"] = {"T_max": 100, "eta_min": 5e-6, "last_epoch": 3}
    torch.save(ck, ckpt_path)

    train_hsvc(
        output_dir=str(out_dir),
        model_name="v",
        manifest_path=manifest,
        feat_dir=feat_dir,
        config_path=cfg_file,
        base_package=base_pkg,
        base_discriminator=base_disc,
        steps=5,
        batch_size=2,
        device="cpu",
        save_every_epoch=1,
        save_only_latest=True,
        embed_index=False,
    )
    ck2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ck2["step"] == 5
    assert ck2["sched_g"]["last_epoch"] == 5


def test_16khz_partial_discriminator_loading(tmp_path, capsys):
    manifest, feat_dir, cfg_file, base_pkg, base_disc = _make_tiny_ft_setup(tmp_path, sr=48000)
    out_dir = tmp_path / "ft_16k"
    capsys.readouterr()
    train_hsvc(
        output_dir=str(out_dir),
        model_name="v16",
        manifest_path=manifest,
        feat_dir=feat_dir,
        config_path=cfg_file,
        base_package=base_pkg,
        base_discriminator=base_disc,
        sample_rate=16000,
        steps=1,
        batch_size=2,
        device="cpu",
        save_every_epoch=0,
        embed_index=False,
    )
    out = capsys.readouterr().out
    assert "Loaded SR-adapted pretrained discriminator" in out
    assert "251/252 tensors matched" in out


def test_v525_config_equilibrium_defaults():
    cfg = json.loads(Path(get_config_path("48000_v5")).read_text(encoding="utf-8"))
    tcfg = cfg["train"]
    assert tcfg["finetune_disc_lr"] == 6.0e-5
    assert tcfg["finetune_lecam_weight"] == 0.30
    assert tcfg["finetune_d_gate_min"] == 0.35
    assert tcfg["finetune_d_gate_max"] == 0.85
    assert tcfg["finetune_warmup_steps"] >= 100
    assert tcfg["finetune_adv_warmup_steps"] >= 50
