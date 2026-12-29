"""Standalone two-phase trainer for HSVCReferenceEncoder (VC One-Shot + TTS One-Shot).

Trains the ~2.4M-parameter (~4.8 MB FP16) ``HSVCReferenceEncoder`` sidecar against a
100% frozen ``HSVCGenerator`` base checkpoint (e.g., HSVC V5 / v4.1 / v3):

  - **Phase A (Timbre-Bank Alignment):** Fast latent regression (SmoothL1 + Cosine) onto
    the frozen generator's ``NeuralTimbreBank`` ``(global_emb, 16 proto_values)`` across
    all pretrained speakers. Requires no generator forward pass.
  - **Phase B (Frozen-Generator Acoustic & Vocal-Color Refinement):** Backpropagates
    multi-resolution STFT + Log-Mel reconstruction loss through the frozen generator into
    ``HSVCReferenceEncoder`` alone using a 50/50 mix of:
      (1) disjoint segments of the *same* utterance (captures intra-speaker vocal color /
          delivery such as breathy vs. belted, dark vs. bright without leaking content/F0),
      (2) different utterances of the *same* speaker (generalizes zero-shot speaker identity
          to arbitrary unseen speakers),
    plus a light timbre-bank manifold anchor so unseen voices remain well-conditioned.

The resulting ~4.8 MB package works seamlessly in both ``HSVCPipeline(..., ref_encoder_path=...)``
and ``HSVCTTSPipeline(..., ref_encoder_path=...)`` with zero change to generator weights.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from hsvc.hub import PRETRAINED_ALIASES, _sha256_file, is_pretrained_variant, resolve_model_path
from hsvc.vc.model import HSVCGenerator
from hsvc.vc.speaker_encoder import HSVCReferenceEncoder, HSVCReferenceEncoderConfig
from hsvc.vocoder.losses import HSVCLoss


def _feat_path(feat_dir: str, cid: str) -> str:
    b = hashlib.md5(cid.encode("utf-8")).hexdigest()[:2]
    p = os.path.join(feat_dir, b, f"{cid}.npz")
    if os.path.isfile(p):
        return p
    return os.path.join(feat_dir, f"{cid}.npz")


def _load_content_50hz(npz_data) -> np.ndarray:
    if "content_q" in npz_data.files:
        cq = npz_data["content_q"].astype(np.float32)
        sc = npz_data["content_scale"].astype(np.float32)[:, None]
        return cq * sc
    return npz_data["content_50hz"].astype(np.float32)


def _read_mono_sr(path: str, target_sr: int, start_sec: float = 0.0, dur_sec: Optional[float] = None) -> np.ndarray:
    info = sf.info(path)
    sr_in = int(info.samplerate)
    total_in = int(info.frames)
    if dur_sec is not None:
        frames_in = min(total_in, max(1, int(round(dur_sec * sr_in))))
        start_in = min(max(0, int(round(start_sec * sr_in))), max(0, total_in - frames_in))
        wav, _ = sf.read(path, start=start_in, frames=frames_in, dtype="float32", always_2d=True)
    else:
        wav, _ = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr_in != target_sr:
        wav = soxr.resample(wav, sr_in, target_sr, quality="HQ").astype(np.float32)
    return wav


def _pad_or_trim(wav: np.ndarray, n_samples: int) -> np.ndarray:
    if len(wav) >= n_samples:
        return wav[:n_samples].astype(np.float32, copy=False)
    out = np.zeros(n_samples, dtype=np.float32)
    out[: len(wav)] = wav
    return out


class RefEncoderDataset(Dataset):
    """Samples (source_crop, ref_wav, sid) pairs for Phase A & Phase B reference encoder training."""

    def __init__(
        self,
        manifest_path: str,
        feat_dir: str,
        sample_rate: int = 48000,
        hop_in: int = 480,
        src_frames: int = 80,
        ref_sec: float = 3.0,
        same_clip_prob: float = 0.50,
        gain_aug_db: float = 4.0,
        load_source_features: bool = True,
    ):
        self.sr = int(sample_rate)
        self.hop = int(hop_in)
        self.src_frames = int(src_frames)
        self.src_samples = self.src_frames * self.hop
        self.ref_sec = float(ref_sec)
        self.ref_samples = int(round(self.ref_sec * self.sr))
        self.same_clip_prob = float(same_clip_prob)
        self.gain_aug_db = float(gain_aug_db)
        self.load_source_features = bool(load_source_features)

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.items: List[Dict] = []
        self.by_sid: Dict[int, List[int]] = {}
        for it in manifest.get("train", []):
            if it.get("quarantine_reason"):
                continue
            wav_p = it.get("path", "")
            if not wav_p or not os.path.isfile(wav_p):
                continue
            fp = _feat_path(feat_dir, it["id"]) if feat_dir else ""
            if self.load_source_features and (not fp or not os.path.isfile(fp)):
                continue
            dur = float(it.get("duration") or 0.0)
            if dur < max(1.0, self.src_frames / 100.0 + 0.1):
                continue
            sid = int(it.get("sid", 0))
            idx = len(self.items)
            self.items.append(
                {
                    "id": it["id"],
                    "sid": sid,
                    "path": wav_p,
                    "fp": fp,
                    "duration": dur,
                    "domain": it.get("domain", "speech"),
                    "quality_score": float(it.get("quality_score", 1.0)),
                }
            )
            self.by_sid.setdefault(sid, []).append(idx)

    def __len__(self) -> int:
        return len(self.items)

    def _random_ref_from_clip(self, path: str, dur: float, avoid_range: Optional[Tuple[float, float]] = None) -> np.ndarray:
        ref_dur = min(self.ref_sec, max(0.8, dur))
        start = 0.0
        if dur > ref_dur + 0.05:
            candidates = []
            if avoid_range is not None:
                a0, a1 = avoid_range
                if a0 >= 0.8:
                    candidates.append((0.0, max(0.0, a0 - min(ref_dur, a0))))
                if dur - a1 >= 0.8:
                    candidates.append((a1, max(a1, dur - min(ref_dur, dur - a1))))
            if candidates:
                lo, hi = random.choice(candidates)
                start = random.uniform(lo, hi) if hi > lo else lo
                # Clip ref_dur if disjoint window is shorter than self.ref_sec
                if avoid_range is not None and start < avoid_range[0]:
                    ref_dur = min(ref_dur, avoid_range[0] - start)
                elif avoid_range is not None and start >= avoid_range[1]:
                    ref_dur = min(ref_dur, dur - start)
            else:
                start = random.uniform(0.0, max(0.0, dur - ref_dur))
        wav = _read_mono_sr(path, self.sr, start_sec=start, dur_sec=ref_dur)
        if self.gain_aug_db > 0.0:
            gain = 10.0 ** (random.uniform(-self.gain_aug_db, self.gain_aug_db) / 20.0)
            wav = np.clip(wav * gain, -1.0, 1.0)
        return _pad_or_trim(wav, self.ref_samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.items[idx]
        sid = it["sid"]
        dur = it["duration"]

        if not self.load_source_features:
            ref_wav = self._random_ref_from_clip(it["path"], dur)
            return {
                "ref_wav": torch.from_numpy(ref_wav),
                "sid": torch.tensor(sid, dtype=torch.long),
            }

        with np.load(it["fp"]) as d:
            c50 = _load_content_50hz(d)
            f0 = d["f0_100hz"].astype(np.float32)
            vuv = d["vuv_conf"].astype(np.float32)
            e_db = d["energy_db"].astype(np.float32)
            hf_db = d["hf_energy_db"].astype(np.float32)

        n100 = min(len(f0), len(vuv), len(e_db), len(hf_db), c50.shape[0] * 2)
        c100 = F.interpolate(
            torch.from_numpy(c50).T.unsqueeze(0),
            size=n100,
            mode="linear",
            align_corners=False,
        )[0].T.numpy()

        T = self.src_frames
        if n100 > T:
            st = random.randint(0, n100 - T)
        else:
            st = 0

        def _slice_1d(arr: np.ndarray, pad_val: float) -> np.ndarray:
            seg = arr[st : st + T]
            if len(seg) < T:
                seg = np.pad(seg, (0, T - len(seg)), constant_values=pad_val)
            return seg.astype(np.float32, copy=False)

        c_seg = c100[st : st + T]
        if c_seg.shape[0] < T:
            c_seg = np.pad(c_seg, ((0, T - c_seg.shape[0]), (0, 0)), mode="edge")

        src_start_sec = st * 0.01
        src_end_sec = (st + T) * 0.01
        src_wav = _pad_or_trim(
            _read_mono_sr(it["path"], self.sr, start_sec=src_start_sec, dur_sec=T * 0.01),
            self.src_samples,
        )

        # 50% disjoint same-utterance (intra-speaker vocal color) / 50% cross-utterance same-speaker (zero-shot identity)
        same_spk = self.by_sid.get(sid, [idx])
        can_disjoint = (src_start_sec >= 0.85) or ((dur - src_end_sec) >= 0.85)
        use_same_clip = (len(same_spk) <= 1) or (can_disjoint and random.random() < self.same_clip_prob)

        if use_same_clip:
            ref_wav = self._random_ref_from_clip(it["path"], dur, avoid_range=(src_start_sec, src_end_sec))
        else:
            ref_idx = random.choice(same_spk)
            if ref_idx == idx and len(same_spk) > 1:
                ref_idx = same_spk[(same_spk.index(idx) + 1) % len(same_spk)]
            rit = self.items[ref_idx]
            ref_wav = self._random_ref_from_clip(rit["path"], rit["duration"])

        return {
            "ref_wav": torch.from_numpy(ref_wav),
            "src_wav": torch.from_numpy(src_wav).unsqueeze(0),
            "c": torch.from_numpy(c_seg.astype(np.float32, copy=False)),
            "f0": torch.from_numpy(_slice_1d(f0, 0.0)),
            "vuv": torch.from_numpy(_slice_1d(vuv, 0.0)),
            "e": torch.from_numpy(_slice_1d(e_db, -80.0)),
            "hf": torch.from_numpy(_slice_1d(hf_db, -80.0)),
            "sid": torch.tensor(sid, dtype=torch.long),
        }


def compute_timbre_bank_loss(
    g_pred: torch.Tensor,
    p_pred: torch.Tensor,
    g_gt: torch.Tensor,
    p_gt: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SmoothL1 + cosine alignment against frozen NeuralTimbreBank targets."""
    loss_g = F.smooth_l1_loss(g_pred, g_gt) + 0.5 * (1.0 - F.cosine_similarity(g_pred, g_gt, dim=-1)).mean()
    loss_p = F.smooth_l1_loss(p_pred, p_gt) + 0.5 * (1.0 - F.cosine_similarity(p_pred, p_gt, dim=-1)).mean()
    return loss_g + loss_p, loss_g, loss_p


@torch.no_grad()
def _update_ema(ema: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for pe, p in zip(ema.parameters(), model.parameters()):
        if p.requires_grad:
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_ref_encoder(args: argparse.Namespace) -> Path:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    hsvc_name = args.hsvc_ckpt or PRETRAINED_ALIASES["default"]
    resolved_hsvc = resolve_model_path(hsvc_name, cache_dir=args.cache_dir)
    hsvc_sha256 = _sha256_file(Path(resolved_hsvc))
    hsvc_model, _ = HSVCGenerator.from_package(resolved_hsvc, device=str(device))
    hsvc_model.eval().requires_grad_(False)

    hsvc_embedder = str(getattr(hsvc_model.config, "embedder_model", "contentvec") or "contentvec")
    with open(args.manifest, "r", encoding="utf-8") as mf:
        man_embedder = str(json.load(mf).get("embedder", "contentvec") or "contentvec")
    if args.phase_b_steps > 0 and man_embedder.strip().lower() != hsvc_embedder.strip().lower():
        raise ValueError(
            f"Manifest features use embedder '{man_embedder}', but frozen HSVC '{hsvc_name}' "
            f"expects '{hsvc_embedder}'. Pass matching features/checkpoint."
        )

    mcfg = hsvc_model.config
    ref_cfg = HSVCReferenceEncoderConfig(
        sample_rate=int(mcfg.sample_rate),
        hop_length=int(mcfg.hop_in),
        win_length=int(mcfg.hop_in * 2),
        channels=int(args.channels),
        spk_dim=int(mcfg.spk_dim),
        num_protos=int(mcfg.num_protos),
    )
    ref_enc = HSVCReferenceEncoder(ref_cfg).to(device).train()
    ema_enc = copy.deepcopy(ref_enc).eval()
    n_params = sum(p.numel() for p in ref_enc.parameters()) / 1e6
    print(
        f"[HSVC-RefEnc] Params={n_params:.2f}M | sr={ref_cfg.sample_rate} | spk_dim={ref_cfg.spk_dim} | "
        f"protos={ref_cfg.num_protos} | frozen_G={hsvc_name} (embedder={hsvc_embedder})",
        flush=True,
    )

    with torch.no_grad():
        g_table = hsvc_model.timbre_bank.global_emb.weight.detach().float().to(device)
        p_table = (
            hsvc_model.timbre_bank.proto_values.weight.detach()
            .float()
            .view(mcfg.num_speakers, mcfg.num_protos, mcfg.spk_dim)
            .to(device)
        )

    criterion = HSVCLoss(sr=int(mcfg.sample_rate), hop_in=int(mcfg.hop_in)).to(device)
    total_steps = int(args.phase_a_steps) + int(args.phase_b_steps)
    if total_steps <= 0:
        raise ValueError("phase_a_steps + phase_b_steps must be > 0.")

    optim = torch.optim.AdamW(ref_enc.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_steps, eta_min=args.lr_min)

    from hsvc.runtime import configure_training_runtime

    rt = configure_training_runtime(device, precision=args.precision)
    print(f"[HSVC-RefEnc] Runtime: {rt.summary_line()}", flush=True)
    for note in rt.notes:
        print(f"[HSVC-RefEnc] Note: {note}", flush=True)
    use_amp = rt.use_amp
    amp_dtype = rt.amp_dtype
    scaler = torch.amp.GradScaler("cuda", enabled=rt.use_scaler)

    metadata = {
        "hsvc_sha256": hsvc_sha256,
        "hsvc_variant": hsvc_name if is_pretrained_variant(hsvc_name) else None,
        "embedder_model": hsvc_embedder,
        "same_clip_prob": float(args.same_clip_prob),
    }

    ckpt_path = out_dir / "latest_ref_ckpt.pt"
    step = 0
    if args.resume and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ref_enc.load_state_dict(ck["model"])
        ema_enc.load_state_dict(ck["ema_model"])
        optim.load_state_dict(ck["optim"])
        scaler.load_state_dict(ck["scaler"])
        step = int(ck["step"])
        if args.reset_scheduler:
            rem = max(1, total_steps - step)
            for pg in optim.param_groups:
                pg["lr"] = args.lr
                pg["initial_lr"] = args.lr
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=rem, eta_min=args.lr_min)
        else:
            sched.load_state_dict(ck["sched"])
        print(f"[HSVC-RefEnc] Resumed from {ckpt_path} at step {step}/{total_steps}", flush=True)

    def _make_loader(load_feats: bool, batch_size: int) -> DataLoader:
        ds = RefEncoderDataset(
            args.manifest,
            args.feat_dir,
            sample_rate=int(mcfg.sample_rate),
            hop_in=int(mcfg.hop_in),
            src_frames=int(args.src_frames),
            ref_sec=float(args.ref_sec),
            same_clip_prob=float(args.same_clip_prob),
            gain_aug_db=float(args.gain_aug_db),
            load_source_features=load_feats,
        )
        if len(ds) == 0:
            raise RuntimeError("No valid training clips found for RefEncoderDataset.")
        # Speaker-balanced sampling so all 597 speakers get equal timbre-space coverage
        counts = {sid: len(idxs) for sid, idxs in ds.by_sid.items()}
        weights = [counts[it["sid"]] ** -0.5 for it in ds.items]
        sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True)
        return DataLoader(
            ds,
            batch_size=min(batch_size, len(ds)),
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=(len(ds) >= batch_size),
            persistent_workers=(args.num_workers > 0),
        )

    def _export(cur_step: int, phase_tag: str) -> Path:
        meta = {**metadata, "step": cur_step, "phase": phase_tag}
        fp32_out = out_dir / f"{args.export_prefix}.pth"
        fp16_out = out_dir / f"{args.export_prefix}_fp16.pth"
        ema_enc.export_package(str(fp32_out), fp16=False, metadata=meta)
        ema_enc.export_package(str(fp16_out), fp16=True, metadata=meta)
        tmp_ck = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "step": cur_step,
                "config": ref_cfg.to_dict(),
                "metadata": meta,
                "model": ref_enc.state_dict(),
                "ema_model": ema_enc.state_dict(),
                "optim": optim.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
            },
            tmp_ck,
        )
        os.replace(tmp_ck, ckpt_path)
        return fp32_out

    t0 = time.perf_counter()
    start_step = step

    # Phase A: Fast latent alignment onto NeuralTimbreBank
    if step < args.phase_a_steps:
        loader_a = _make_loader(load_feats=False, batch_size=args.batch_size_a)
        print(f"[HSVC-RefEnc] Phase A (timbre_bank alignment): {step} -> {args.phase_a_steps} steps (bs={args.batch_size_a})", flush=True)
        while step < args.phase_a_steps:
            for batch in loader_a:
                if step >= args.phase_a_steps:
                    break
                ref_wav = batch["ref_wav"].to(device, non_blocking=True)
                sid = batch["sid"].to(device, non_blocking=True)
                optim.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    g_pred, p_pred = ref_enc(ref_wav)
                    loss, l_g, l_p = compute_timbre_bank_loss(g_pred.float(), p_pred.float(), g_table[sid], p_table[sid])
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(ref_enc.parameters(), 5.0)
                scaler.step(optim)
                scaler.update()
                sched.step()
                _update_ema(ema_enc, ref_enc, decay=min(args.ema_decay, (1.0 + step) / (10.0 + step)))
                step += 1

                if step == start_step + 1 or step % args.log_every == 0 or step == args.phase_a_steps:
                    ms = ((time.perf_counter() - t0) / max(1, step - start_step)) * 1000.0
                    print(
                        f"[HSVC-RefEnc|A] step={step}/{total_steps} bank={loss.item():.4f} "
                        f"(g={l_g.item():.4f} p={l_p.item():.4f}) lr={optim.param_groups[0]['lr']:.2e} {ms:.1f}ms",
                        flush=True,
                    )
                if step % args.save_every == 0 or step == args.phase_a_steps:
                    _export(step, "phase_a")

    # Phase B: End-to-end frozen-generator acoustic & intra-speaker vocal-color refinement
    if step < total_steps:
        loader_b = _make_loader(load_feats=True, batch_size=args.batch_size_b)
        print(
            f"[HSVC-RefEnc] Phase B (frozen-G vocal-color + zero-shot): {step} -> {total_steps} steps "
            f"(bs={args.batch_size_b}, same_clip_prob={args.same_clip_prob:.2f}, bank_w={args.bank_weight:.2f})",
            flush=True,
        )
        while step < total_steps:
            for batch in loader_b:
                if step >= total_steps:
                    break
                ref_wav = batch["ref_wav"].to(device, non_blocking=True)
                src_wav = batch["src_wav"].to(device, non_blocking=True)
                c = batch["c"].to(device, non_blocking=True)
                f0 = batch["f0"].to(device, non_blocking=True)
                vuv = batch["vuv"].to(device, non_blocking=True)
                e_db = batch["e"].to(device, non_blocking=True)
                hf_db = batch["hf"].to(device, non_blocking=True)
                sid = batch["sid"].to(device, non_blocking=True)
                sid_zero = torch.zeros_like(sid)

                optim.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    g_pred, p_pred = ref_enc(ref_wav)
                    y_hat = hsvc_model(
                        c, f0, vuv, e_db, hf_db, sid_zero,
                        ref_timbre=(g_pred, p_pred),
                        reduce_artifacts=False,
                    )
                losses = criterion(src_wav, y_hat, e_db)
                l_spec = (
                    25.0 * losses["mel"]
                    + 6.0 * losses["stft_mag"]
                    + 3.0 * losses["stft_sc"]
                    + 5.0 * losses["delta"]
                )
                l_bank, _, _ = compute_timbre_bank_loss(g_pred.float(), p_pred.float(), g_table[sid], p_table[sid])
                loss = l_spec + float(args.bank_weight) * l_bank

                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(ref_enc.parameters(), 5.0)
                scaler.step(optim)
                scaler.update()
                sched.step()
                _update_ema(ema_enc, ref_enc, decay=min(args.ema_decay, (1.0 + step) / (10.0 + step)))
                step += 1

                if step == start_step + 1 or step % args.log_every == 0 or step == total_steps:
                    ms = ((time.perf_counter() - t0) / max(1, step - start_step)) * 1000.0
                    print(
                        f"[HSVC-RefEnc|B] step={step}/{total_steps} mel={losses['mel'].item():.3f} "
                        f"stft={losses['stft_mag'].item():.3f} bank={l_bank.item():.4f} "
                        f"lr={optim.param_groups[0]['lr']:.2e} {ms:.1f}ms",
                        flush=True,
                    )
                if step % args.save_every == 0 or step == total_steps:
                    _export(step, "phase_b")

    final_path = _export(step, "complete")
    print(f"[HSVC-RefEnc] DONE -> {final_path} (+ _fp16.pth)", flush=True)
    return final_path


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train standalone HSVCReferenceEncoder against a frozen HSVC base model")
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--feat-dir", type=str, required=True)
    p.add_argument("--hsvc-ckpt", type=str, default=None, help="Frozen HSVC base checkpoint or variant")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--export-prefix", type=str, default="hsvc_ref_encoder")
    p.add_argument("--channels", type=int, default=256)
    p.add_argument("--phase-a-steps", type=int, default=10000, help="Fast timbre_bank alignment steps")
    p.add_argument("--phase-b-steps", type=int, default=25000, help="Frozen-generator vocal-color + zero-shot steps")
    p.add_argument("--batch-size-a", type=int, default=32)
    p.add_argument("--batch-size-b", type=int, default=12)
    p.add_argument("--src-frames", type=int, default=80, help="100 Hz source crop length for Phase B (80 = 0.8 s)")
    p.add_argument("--ref-sec", type=float, default=3.0, help="Reference clip crop duration in seconds")
    p.add_argument("--same-clip-prob", type=float, default=0.50, help="Probability of disjoint same-clip vocal-color pairing in Phase B")
    p.add_argument("--gain-aug-db", type=float, default=4.0)
    p.add_argument("--bank-weight", type=float, default=0.15, help="Timbre-bank manifold anchor weight during Phase B")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--precision", type=str, choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reset-scheduler", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    train_ref_encoder(build_argparser().parse_args(argv))


if __name__ == "__main__":
    main()
