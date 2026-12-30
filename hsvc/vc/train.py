"""Standalone fine-tuning & single/multi-speaker trainer for HSVC.

Supports three input modes:
  1. Standalone Audio Folder Mode (``data_dir="/path/to/clips"``):
     Automatically builds a manifest and extracts compact int8+scale features into
     ``<output_dir>/prepared/``, then fine-tunes from ``HSVC-Base-48k v2`` (or trains
     from scratch when ``base_package=""``).
  2. Manifest Mode (``manifest_path="manifest.json", feat_dir="features/"``):
     Trains directly from pre-extracted ``.npz`` features produced by ``hsvc prepare``.
  3. Experiment Directory Mode (``exp_dir="logs/<model_name>"``):
     Reads a prepared ``hsvc_prepared/`` bundle or legacy ``sliced_audios/``, ``extracted/``,
     and ``f0_voiced/`` layout directly.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import glob
import hashlib
import json
import math
import os
import time
from typing import List, Optional, Union

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    class tqdm:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def set_description_str(self, *args, **kwargs):
            pass
        def update(self, *args, **kwargs):
            pass
        def refresh(self):
            pass

from hsvc.audio import compute_energy_100hz_torch
from hsvc.vocoder.glottal_losses import HarmonicPeakValleyLoss
from hsvc.vocoder.discriminators import (
    HardenedSpectralSpeakerCritic,
    MultiDomainSANDiscriminator,
    UtteranceSpeakerAdversary,
)
from hsvc.hub import get_config_path, is_pretrained_variant, load_embedder, resolve_model_path
from hsvc.vocoder.losses import (
    HSVCLoss,
    SubbandEnvelopeLoss,
    bigvsan_discriminator_loss,
    bigvsan_generator_loss,
    compute_10ms_log_rms,
    compute_band_log_energy,
    lecam_discriminator_reg,
    relative_feature_loss,
)
from hsvc.vc.model import HSVCConfig, HSVCGenerator
from hsvc.vc.prepare import prepare_dataset_hsvc
from hsvc.vc.prepare_pretrain import build_manifest_from_directory, extract_features
from hsvc.tensorboard_logger import HSVCTensorBoardLogger


def linear_upsample_content(c50: np.ndarray, n_frames: int) -> np.ndarray:
    t = torch.from_numpy(c50.astype(np.float32)).T.unsqueeze(0)
    return F.interpolate(t, size=n_frames, mode="linear", align_corners=False)[0].T.numpy()


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class EpochRecorder:
    """Records wall-clock timestamp and elapsed time per training epoch."""

    def __init__(self):
        self.last_time = time.time()

    def record(self) -> str:
        now_time = time.time()
        elapsed_time = round(now_time - self.last_time, 1)
        self.last_time = now_time
        elapsed_time_str = str(datetime.timedelta(seconds=int(elapsed_time)))
        current_time = datetime.datetime.now().strftime("%H:%M:%S")
        return f"time={current_time} | training_speed={elapsed_time_str}"


def _compute_sub_f0_noise_loss(
    y_hat: torch.Tensor,
    y_ref: torch.Tensor,
    f0_100hz: torch.Tensor,
    energy_db: torch.Tensor,
    sr: int,
    hop_in: int,
) -> torch.Tensor:
    """Penalize excess sub-fundamental noise energy (60 Hz .. 0.72*f0) on voiced singing frames."""
    n_fft = 2048 if sr >= 32000 else 1024
    hop = hop_in
    win = torch.hann_window(n_fft, device=y_hat.device, dtype=torch.float32)
    sg = torch.stft(y_hat[:, 0].float(), n_fft, hop, n_fft, win, center=True, return_complex=True).abs().pow(2)
    sr_p = torch.stft(y_ref[:, 0].float(), n_fft, hop, n_fft, win, center=True, return_complex=True).abs().pow(2)
    T = min(sg.shape[-1], f0_100hz.shape[-1])
    sg, sr_p = sg[..., :T], sr_p[..., :T]
    f0_t = f0_100hz[:, :T].float()
    e_t = energy_db[:, :T].float()

    voiced_high = (f0_t > 220.0) & (e_t > -50.0)
    if not voiced_high.any():
        return y_hat.new_tensor(0.0)

    freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, device=y_hat.device, dtype=torch.float32).view(1, -1, 1)
    sub_mask = (freqs >= 60.0) & (freqs <= (0.72 * f0_t).unsqueeze(1)) & voiced_high.unsqueeze(1)
    if not sub_mask.any():
        return y_hat.new_tensor(0.0)

    sub_g = torch.log(sg.clamp_min(1e-10))
    sub_r = torch.log(sr_p.clamp_min(1e-10))
    excess = F.relu(sub_g - sub_r - 0.35)
    return (excess * sub_mask.float()).sum() / sub_mask.float().sum().clamp_min(1.0)


def _resolve_device(device_arg: Optional[str], gpu_arg: str = "") -> str:
    if gpu_arg is not None and str(gpu_arg).strip() != "":
        g = str(gpu_arg).strip()
        if g == "-" or not torch.cuda.is_available():
            return "cpu"
        first_gpu = g.split("-")[0].split(",")[0].strip()
        if first_gpu.isdigit():
            return f"cuda:{first_gpu}"
        return "cuda"
    dev = device_arg or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return dev


def _register_pid(exp_dir: str, add: bool = True) -> None:
    """Register/unregister process PID in an experiment's config.json if present."""
    if not exp_dir or not os.path.isdir(exp_dir):
        return
    cfg_path = os.path.join(exp_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        pids = list(data.get("process_pids", []))
        pid = os.getpid()
        if add:
            if pid not in pids:
                pids.append(pid)
            data["process_pids"] = pids
        else:
            pids = [p for p in pids if p != pid]
            if pids:
                data["process_pids"] = pids
            else:
                data.pop("process_pids", None)
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
    except Exception:
        pass


def _cleanup_exp_dir(exp_dir: str, model_name: str) -> None:
    """Delete previous HSVC weights, resume checkpoints, and TensorBoard logs."""
    if not exp_dir or not os.path.isdir(exp_dir):
        return
    patterns = [
        os.path.join(exp_dir, f"{model_name}*.pth"),
        os.path.join(exp_dir, "G_hsvc*.pt"),
        os.path.join(exp_dir, "events.out.tfevents.*"),
        os.path.join(exp_dir, "eval", "events.out.tfevents.*"),
    ]
    removed = 0
    for pat in patterns:
        for fp in glob.glob(pat):
            try:
                os.remove(fp)
                removed += 1
            except OSError:
                pass
    if removed:
        print(f"[HSVC] Fresh training cleanup removed {removed} previous file(s).", flush=True)


def _crop_and_augment(
    content,
    f0,
    vuv_conf,
    energy_db,
    hf_energy_db,
    wav,
    sid,
    hop_in,
    C,
    silence_aug_prob,
    gain_aug_db: float = 0.0,
):
    n_frames = len(f0)
    if n_frames >= C:
        start = np.random.randint(0, n_frames - C + 1)
        end = start + C
        content, f0, vuv_conf = content[start:end], f0[start:end], vuv_conf[start:end]
        energy_db, hf_energy_db = energy_db[start:end], hf_energy_db[start:end]
        wav = wav[start * hop_in : end * hop_in]
    else:
        pad = C - n_frames
        content = np.pad(content, ((0, pad), (0, 0)), mode="constant")
        f0 = np.pad(f0, (0, pad), mode="constant")
        vuv_conf = np.pad(vuv_conf, (0, pad), mode="constant")
        energy_db = np.pad(energy_db, (0, pad), mode="constant", constant_values=-100.0)
        hf_energy_db = np.pad(hf_energy_db, (0, pad), mode="constant", constant_values=-100.0)
        wav = np.pad(wav, (0, pad * hop_in), mode="constant")

    if gain_aug_db > 0.0:
        peak = float(np.max(np.abs(wav)))
        max_gain_db = min(gain_aug_db, 20.0 * np.log10(0.96 / max(peak, 1e-4)))
        g_db = float(np.random.uniform(-gain_aug_db, max(-gain_aug_db, max_gain_db)))
        lin_g = float(10.0 ** (g_db / 20.0))
        wav = (wav * lin_g).astype(np.float32)
        energy_db = np.clip(energy_db + g_db, -120.0, 0.0).astype(np.float32)
        hf_energy_db = np.clip(hf_energy_db + g_db, -120.0, 0.0).astype(np.float32)

    if np.random.rand() < silence_aug_prob and C >= 30:
        sil_len = np.random.randint(12, min(28, C - 4))
        sil_start = np.random.randint(0, C - sil_len)
        sil_end = sil_start + sil_len
        f0, vuv_conf = f0.copy(), vuv_conf.copy()
        energy_db, hf_energy_db, wav = energy_db.copy(), hf_energy_db.copy(), wav.copy()
        if np.random.rand() < 0.5:
            content = content.copy()
            content[sil_start:sil_end] = 0.0
        f0[sil_start:sil_end] = 0.0
        vuv_conf[sil_start:sil_end] = 0.0
        floor_db = np.random.uniform(-100.0, -72.0)
        energy_db[sil_start:sil_end] = floor_db
        hf_energy_db[sil_start:sil_end] = floor_db
        fade_n = min(240, (sil_end - sil_start) * hop_in // 4)
        s_samp, e_samp = sil_start * hop_in, sil_end * hop_in
        wav[s_samp:e_samp] = 0.0
        if s_samp >= fade_n:
            wav[s_samp - fade_n : s_samp] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        if e_samp + fade_n <= len(wav):
            wav[e_samp : e_samp + fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)

    return (
        torch.from_numpy(content.copy()),
        torch.from_numpy(f0.copy()),
        torch.from_numpy(vuv_conf.copy()),
        torch.from_numpy(energy_db.copy()),
        torch.from_numpy(hf_energy_db.copy()),
        torch.from_numpy(wav.copy()).unsqueeze(0),
        int(sid),
    )


class LegacyExpHSVCDataset(Dataset):
    """Reads directly from a legacy ``sliced_audios/`` + ``extracted/`` + ``f0_voiced/`` experiment directory."""

    def __init__(
        self,
        exp_dir: str,
        sr: int = 48000,
        hop_in: int = 480,
        crop_frames: int = 80,
        silence_aug_prob: float = 0.18,
        gain_aug_db: float = 0.0,
        sid: int = 0,
        cache_in_ram: bool = False,
        multi_speaker: bool = False,
    ):
        self.sr = sr
        self.hop_in = hop_in
        self.crop_frames = crop_frames
        self.silence_aug_prob = silence_aug_prob
        self.gain_aug_db = float(gain_aug_db)
        self.default_sid = sid
        self.cache_in_ram = cache_in_ram
        self._cache = {}

        wav_dir = os.path.join(exp_dir, "sliced_audios")
        feat_dir = os.path.join(exp_dir, "extracted")
        f0_dir = os.path.join(exp_dir, "f0_voiced")
        if not os.path.isdir(f0_dir):
            f0_dir = os.path.join(exp_dir, "f0")

        filelist_sids = {}
        fl_path = os.path.join(exp_dir, "filelist.txt")
        if multi_speaker and os.path.isfile(fl_path):
            try:
                with open(fl_path, "r", encoding="utf-8") as fl:
                    for line in fl:
                        parts = line.strip().split("|")
                        if len(parts) >= 5 and parts[4].isdigit():
                            base = os.path.splitext(os.path.basename(parts[0]))[0]
                            if not base.startswith("mute"):
                                filelist_sids[base] = int(parts[4])
            except Exception:
                pass

        self.items = []
        self.total_duration_s = 0.0
        sids_seen = set()
        for wp in sorted(glob.glob(os.path.join(wav_dir, "*.wav"))):
            stem = os.path.splitext(os.path.basename(wp))[0]
            if stem.startswith("mute"):
                continue
            fp = os.path.join(feat_dir, f"{stem}.npy")
            f0p = os.path.join(f0_dir, f"{stem}.wav.npy")
            if not os.path.exists(f0p):
                f0p = os.path.join(f0_dir, f"{stem}.npy")
            if os.path.exists(fp) and os.path.exists(f0p):
                item_sid = self.default_sid
                if multi_speaker:
                    if stem in filelist_sids:
                        item_sid = filelist_sids[stem]
                    else:
                        prefix = stem.split("_")[0]
                        item_sid = int(prefix) if prefix.isdigit() else self.default_sid
                self.items.append((wp, fp, f0p, item_sid))
                sids_seen.add(item_sid)
                try:
                    self.total_duration_s += sf.info(wp).duration
                except Exception:
                    pass
        if not self.items:
            raise FileNotFoundError(
                f"No aligned (sliced_audios, extracted, f0_voiced) files found in {exp_dir}."
            )
        self.unique_sids = sorted(sids_seen)
        self.max_sid = max(self.unique_sids) if self.unique_sids else 0
        try:
            first_sr = sf.info(self.items[0][0]).samplerate
            if first_sr != self.sr:
                print(
                    f"[HSVC] Warning: sliced_audios/ is {first_sr} Hz while training at {self.sr} Hz "
                    f"(resampling on the fly; frequencies above {first_sr / 2000.0:.1f} kHz will be empty).",
                    flush=True,
                )
        except Exception:
            pass

    def __len__(self):
        return len(self.items)

    def _load_item(self, idx):
        if self.cache_in_ram and idx in self._cache:
            return self._cache[idx]
        wp, fp, f0p, item_sid = self.items[idx]
        wav, file_sr = sf.read(wp, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if file_sr != self.sr:
            wav = soxr.resample(wav, file_sr, self.sr, quality="HQ").astype(np.float32)

        c50 = np.load(fp).astype(np.float32)
        f0 = np.load(f0p).astype(np.float32)
        n_frames = min(len(wav) // self.hop_in, len(f0))
        if n_frames < 10:
            n_frames = max(10, len(wav) // self.hop_in)
            wav = np.pad(wav, (0, max(0, n_frames * self.hop_in - len(wav))))
            f0 = np.pad(f0, (0, max(0, n_frames - len(f0))), mode="edge")
        wav = wav[: n_frames * self.hop_in]
        f0 = f0[:n_frames]
        vuv_conf = (f0 > 1.0).astype(np.float32)
        content = linear_upsample_content(c50, n_frames)

        e_t, hf_t = compute_energy_100hz_torch(torch.from_numpy(wav).unsqueeze(0), self.sr, n_frames)
        energy_db = e_t[0].numpy()
        hf_energy_db = hf_t[0].numpy()
        loaded = (content, f0, vuv_conf, energy_db, hf_energy_db, wav, item_sid)
        if self.cache_in_ram:
            self._cache[idx] = loaded
        return loaded

    def __getitem__(self, idx):
        content, f0, vuv_conf, energy_db, hf_energy_db, wav, item_sid = self._load_item(idx)
        return _crop_and_augment(
            content, f0, vuv_conf, energy_db, hf_energy_db, wav, item_sid,
            self.hop_in, self.crop_frames, self.silence_aug_prob, self.gain_aug_db,
        )


class CachedHSVCDataset(Dataset):
    """Loads audio clips and aligned 100 Hz ``.npz`` features (flat or 256-bucket sharded)."""

    def __init__(
        self,
        items,
        feat_dir: str,
        sr: int = 48000,
        hop_in: int = 480,
        crop_frames: int = 80,
        silence_aug_prob: float = 0.18,
        gain_aug_db: float = 3.0,
        force_sid: Optional[int] = None,
        cache_in_ram: bool = False,
    ):
        self.items = []
        for it in items:
            cid = it["id"]
            b = hashlib.md5(cid.encode("utf-8")).hexdigest()[:2]
            fp = os.path.join(feat_dir, b, f"{cid}.npz")
            if not os.path.exists(fp):
                fp = os.path.join(feat_dir, f"{cid}.npz")
            if os.path.exists(fp):
                self.items.append((it, fp))
        self.sr = int(sr)
        self.hop_in = int(hop_in)
        self.crop_frames = int(crop_frames)
        self.silence_aug_prob = float(silence_aug_prob)
        self.gain_aug_db = float(gain_aug_db)
        self.force_sid = force_sid
        self.cache_in_ram = bool(cache_in_ram)
        self._cache = {}
        self.total_duration_s = float(sum(it.get("duration", 0.0) for it, _ in self.items))
        self.unique_sids = (
            [int(force_sid)]
            if force_sid is not None
            else sorted({int(it["sid"]) for it, _ in self.items})
        )
        self.max_sid = max(self.unique_sids) if self.unique_sids else 0

    def __len__(self):
        return len(self.items)

    def _load_item(self, idx):
        if self.cache_in_ram and idx in self._cache:
            return self._cache[idx]
        it, fp = self.items[idx]
        wav, file_sr = sf.read(it["path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if file_sr != self.sr:
            wav = soxr.resample(wav, file_sr, self.sr, quality="HQ").astype(np.float32)
        with np.load(fp) as d:
            n_frames = int(d["n_frames"])
            needed = n_frames * self.hop_in
            if len(wav) < needed:
                wav = np.pad(wav, (0, needed - len(wav)), mode="constant")
            wav = wav[:needed]
            if "content_q" in d.files:
                c50 = d["content_q"].astype(np.float32) * d["content_scale"].astype(np.float32)[:, None]
            else:
                c50 = d["content_50hz"].astype(np.float32)
            content = linear_upsample_content(c50, n_frames)
            f0 = d["f0_100hz"].astype(np.float32)[:n_frames]
            vuv_conf = d["vuv_conf"].astype(np.float32)[:n_frames]
            energy_db = d["energy_db"].astype(np.float32)[:n_frames]
            hf_energy_db = d["hf_energy_db"].astype(np.float32)[:n_frames]
        sid = self.force_sid if self.force_sid is not None else int(it["sid"])
        loaded = (content, f0, vuv_conf, energy_db, hf_energy_db, wav, sid)
        if self.cache_in_ram:
            self._cache[idx] = loaded
        return loaded

    def __getitem__(self, idx):
        content, f0, vuv_conf, energy_db, hf_energy_db, wav, sid = self._load_item(idx)
        return _crop_and_augment(
            content, f0, vuv_conf, energy_db, hf_energy_db, wav, sid,
            self.hop_in, self.crop_frames, self.silence_aug_prob, self.gain_aug_db,
        )


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995) -> None:
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        # Interpolate the difference so frozen layers stay bit-identical.
        # Scaling and adding two equal weights separately introduces drift.
        ep.lerp_(p, 1.0 - decay)


def _resolve_optional_checkpoint(spec: str, cache_dir: Optional[str] = None) -> str:
    if not spec or not str(spec).strip():
        return ""
    if os.path.isfile(spec):
        return spec
    if is_pretrained_variant(spec):
        return resolve_model_path(spec, cache_dir=cache_dir)
    return ""


def train_hsvc(
    output_dir: str,
    model_name: str = "hsvc_model",
    data_dir: str = "",
    exp_dir: str = "",
    manifest_path: str = "",
    feat_dir: str = "",
    config_path: str = "48000_v5",
    base_package: str = "v5",
    base_discriminator: str = "v5-disc",
    epochs: int = 0,
    steps: int = 800,
    save_every_epoch: int = 10,
    save_only_latest: bool = False,
    save_every_weights: bool = True,
    cleanup: bool = False,
    cache_data_in_gpu: bool = False,
    fp16_export: bool = False,
    sample_rate: Union[int, str] = 0,
    batch_size: int = 6,
    device: Optional[str] = None,
    embedder: str = "auto",
    rmvpe_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    content_anchor_weight: float = -1.0,
    content_anchor_hinge: float = -1.0,
    embed_index: bool = True,
    embed_index_k: int = 4096,
    embed_index_quant: str = "int8",
    precision: str = "auto",
    cudnn_benchmark: Optional[bool] = None,
    allow_rocm_amp: bool = False,
) -> str:
    """Fine-tune or pretrain an HSVC voice conversion model and export ``<model_name>.pth``."""
    from hsvc.runtime import configure_training_runtime

    resolved_dev = _resolve_device(device)
    rt = configure_training_runtime(
        resolved_dev,
        precision=precision,
        cudnn_benchmark=cudnn_benchmark,
        allow_rocm_amp=allow_rocm_amp,
    )
    print(f"[HSVC] Runtime: {rt.summary_line()}", flush=True)
    for note in rt.notes:
        print(f"[HSVC] Note: {note}", flush=True)

    resolved_cfg = get_config_path(config_path)
    with open(resolved_cfg, encoding="utf-8") as f:
        cfg_json = json.load(f)
    os.makedirs(output_dir, exist_ok=True)
    if cleanup:
        _cleanup_exp_dir(output_dir, model_name)

    _register_pid(exp_dir or output_dir, add=True)
    tb = None

    try:
        tcfg = cfg_json["train"]
        mcfg = HSVCConfig.from_dict(cfg_json["model"])
        torch.manual_seed(tcfg["seed"])
        np.random.seed(tcfg["seed"])

        resolved_base = _resolve_optional_checkpoint(base_package, cache_dir=cache_dir)
        resolved_disc = _resolve_optional_checkpoint(base_discriminator, cache_dir=cache_dir)
        finetune_mode = bool(resolved_base)

        # Auto-detect HSVC-native prepared dataset inside an experiment directory
        # (if the user later re-ran legacy 2-step Preprocess + Extract, honor the newer layout)
        resolved_manifest_path = manifest_path
        resolved_feat_dir = feat_dir
        if exp_dir and not resolved_manifest_path:
            hsvc_prep_manifest = os.path.join(exp_dir, "hsvc_prepared", "manifest.json")
            hsvc_prep_feats = os.path.join(exp_dir, "hsvc_prepared", "features")
            if os.path.isfile(hsvc_prep_manifest) and os.path.isdir(hsvc_prep_feats):
                legacy_filelist = os.path.join(exp_dir, "filelist.txt")
                legacy_extracted = os.path.join(exp_dir, "extracted")
                use_native_prep = True
                if os.path.isfile(legacy_filelist) and os.path.isdir(legacy_extracted):
                    try:
                        if os.path.getmtime(legacy_filelist) > os.path.getmtime(hsvc_prep_manifest):
                            use_native_prep = False
                    except OSError:
                        pass
                if use_native_prep:
                    resolved_manifest_path = hsvc_prep_manifest
                    resolved_feat_dir = hsvc_prep_feats

        # Auto-detect true effective vocal sample rate from actual dataset audio (ignoring upsampled noise floors)
        sr_int = 0
        if isinstance(sample_rate, str) and sample_rate.strip().lower() == "auto":
            from hsvc.audio import detect_dataset_sample_rate

            manifest_sr = 0
            if resolved_manifest_path and os.path.isfile(resolved_manifest_path):
                try:
                    with open(resolved_manifest_path, encoding="utf-8") as mf:
                        _m_sr = int(json.load(mf).get("sample_rate") or 0)
                    if 16000 <= _m_sr <= int(mcfg.ref_sample_rate):
                        manifest_sr = _m_sr
                except Exception:
                    manifest_sr = 0

            if manifest_sr:
                sr_int = manifest_sr
                print(
                    f"[HSVC Auto-SR] Using prepared dataset sample rate {sr_int} Hz from {resolved_manifest_path}",
                    flush=True,
                )
            else:
                sr_source = data_dir
                if not sr_source and exp_dir:
                    for sub in ("hsvc_prepared/audio", "sliced_audios", "sliced_audios_16k"):
                        cand = os.path.join(exp_dir, sub)
                        if os.path.isdir(cand):
                            sr_source = cand
                            break
                if sr_source:
                    sr_info = detect_dataset_sample_rate(sr_source, max_sr=int(mcfg.ref_sample_rate))
                    sr_int = int(sr_info["selected_sr"])
                    print(
                        f"[HSVC Auto-SR] Analyzed {sr_info['clips_analyzed']} clips: "
                        f"header={sr_info['median_header_sr']} Hz, effective voice BW={sr_info['median_effective_bw_hz']/1000:.2f} kHz "
                        f"-> adapting training to {sr_int} Hz",
                        flush=True,
                    )
                else:
                    sr_int = int(mcfg.sample_rate)
        else:
            sr_int = int(sample_rate) if sample_rate else 0

        if not finetune_mode:
            mcfg.use_spec_res = False
            if sr_int and sr_int != mcfg.sample_rate:
                for k, v in HSVCConfig.stft_params_for_sr(sr_int, ref_sr=mcfg.ref_sample_rate).items():
                    setattr(mcfg, k, v)

        eff_sr = sr_int if sr_int else mcfg.sample_rate
        eff_hop = int(round(eff_sr / 100.0))

        # Auto-match embedder to base checkpoint when embedder == "auto"
        if not embedder or str(embedder).strip().lower() == "auto":
            if resolved_base and os.path.isfile(resolved_base):
                _bmeta = torch.load(resolved_base, map_location="cpu", weights_only=False)
                embedder = str(
                    _bmeta.get("embedder_model")
                    or (_bmeta.get("config") or {}).get("embedder_model")
                    or mcfg.embedder_model
                    or "contentvec"
                )
            else:
                embedder = str(mcfg.embedder_model or "contentvec")

        # Standalone audio folder mode: auto-prepare slices + features into <output_dir>/prepared
        if data_dir and not exp_dir and not resolved_manifest_path:
            prep_root = os.path.join(output_dir, "prepared")
            prep_info = prepare_dataset_hsvc(
                dataset_dir=data_dir,
                output_dir=prep_root,
                sample_rate=eff_sr,
                device=resolved_dev,
                embedder=embedder,
                rmvpe_path=rmvpe_path,
                single_speaker_name=model_name if finetune_mode else None,
                cache_dir=cache_dir,
            )
            resolved_manifest_path = prep_info["manifest_path"]
            resolved_feat_dir = prep_info["feat_dir"]

        manifest_path = resolved_manifest_path
        feat_dir = resolved_feat_dir
        if exp_dir and manifest_path == os.path.join(exp_dir, "hsvc_prepared", "manifest.json"):
            print(
                f"[HSVC] Using HSVC-native prepared dataset (continuous vuv_conf + active-RMS): "
                f"{os.path.join(exp_dir, 'hsvc_prepared')}",
                flush=True,
            )

        speaker_map = {model_name: 0}
        if manifest_path:
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
            speaker_map = {model_name: 0} if finetune_mode else manifest.get("speaker_to_id", {model_name: 0})
            ds = CachedHSVCDataset(
                manifest["train"],
                feat_dir,
                sr=eff_sr,
                hop_in=eff_hop,
                crop_frames=tcfg["crop_frames"],
                silence_aug_prob=tcfg["silence_aug_prob"],
                gain_aug_db=float(tcfg.get("gain_aug_db", 3.0)),
                force_sid=0 if finetune_mode else None,
                cache_in_ram=bool(cache_data_in_gpu),
            )
            if len(ds) == 0:
                raise FileNotFoundError(
                    f"No matching .npz feature files found in '{feat_dir}' for manifest '{manifest_path}'."
                )
            if not finetune_mode:
                mcfg.num_speakers = max(mcfg.num_speakers, int(manifest.get("num_speakers", ds.max_sid + 1)) + 64)
            eff_bs = min(batch_size, len(ds))
            num_workers = 0 if cache_data_in_gpu else 2
            q_weights = [max(0.35, float(it.get("quality_score", 1.0))) for it, _ in ds.items]
            if len(ds.unique_sids) > 1:
                weights = [
                    (2.5 if str(it.get("domain", "")).startswith("singing") else 1.0) * qw
                    for (it, _), qw in zip(ds.items, q_weights)
                ]
                sampler = WeightedRandomSampler(weights, num_samples=max(len(ds) * 4, eff_bs * 4), replacement=True)
                loader = DataLoader(
                    ds,
                    batch_size=eff_bs,
                    sampler=sampler,
                    num_workers=num_workers,
                    pin_memory=resolved_dev.startswith("cuda"),
                    drop_last=True,
                )
            elif min(q_weights) < 0.85 and len(ds) >= eff_bs:
                sampler = WeightedRandomSampler(q_weights, num_samples=len(ds), replacement=True)
                print(
                    f"[HSVC] Quality-weighted sampling active (min_q={min(q_weights):.2f}, "
                    f"median_q={float(np.median(q_weights)):.2f})",
                    flush=True,
                )
                loader = DataLoader(
                    ds,
                    batch_size=eff_bs,
                    sampler=sampler,
                    num_workers=num_workers,
                    pin_memory=resolved_dev.startswith("cuda"),
                    drop_last=False,
                )
            else:
                loader = DataLoader(
                    ds,
                    batch_size=eff_bs,
                    shuffle=True,
                    num_workers=num_workers,
                    pin_memory=resolved_dev.startswith("cuda"),
                    drop_last=False,
                )
            use_swap = (not finetune_mode) and (len(ds.unique_sids) > 1)
            if epochs > 0:
                steps = max(1, epochs * max(1, len(loader)))
        elif exp_dir:
            print(
                "[HSVC] Using legacy extracted layout (sliced_audios/extracted/f0_voiced; "
                "binary vuv_conf fallback). Re-prepare with HSVC-native Prepare for continuous vuv_conf.",
                flush=True,
            )
            ds = LegacyExpHSVCDataset(
                exp_dir,
                sr=eff_sr,
                hop_in=eff_hop,
                crop_frames=tcfg["crop_frames"],
                silence_aug_prob=tcfg["silence_aug_prob"],
                gain_aug_db=float(tcfg.get("gain_aug_db", 3.0)),
                sid=0,
                cache_in_ram=bool(cache_data_in_gpu),
                multi_speaker=(not finetune_mode),
            )
            if (not finetune_mode) and len(ds.unique_sids) > 1:
                speaker_map = {f"spk_{s}": s for s in ds.unique_sids}
                mcfg.num_speakers = max(mcfg.num_speakers, ds.max_sid + 64)
            num_workers = 0 if cache_data_in_gpu else 2
            loader = DataLoader(
                ds,
                batch_size=min(batch_size, len(ds)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=resolved_dev.startswith("cuda"),
                drop_last=False,
            )
            use_swap = (not finetune_mode) and (len(ds.unique_sids) > 1)
            if epochs > 0:
                steps = max(1, epochs * max(1, len(loader)))
        else:
            raise ValueError("Provide one of: data_dir, (manifest_path + feat_dir), or exp_dir.")

        if finetune_mode:
            base_pkg_meta = torch.load(resolved_base, map_location="cpu", weights_only=True)
            base_embedder = str(base_pkg_meta.get("embedder_model") or "spin-v2").strip().lower()
            del base_pkg_meta
            net_g, spk_map = HSVCGenerator.from_package(resolved_base, device=resolved_dev)
            if sr_int and sr_int != net_g.config.sample_rate:
                net_g.adapt_sample_rate(sr_int)
                print(
                    f"[HSVC] Adapted universal pretrained ({net_g.config.ref_sample_rate} Hz) -> "
                    f"{net_g.config.sample_rate} Hz (hop={net_g.config.hop_in}/{net_g.config.hop_dec}, fft={net_g.config.n_fft_dec})",
                    flush=True,
                )
            mcfg = net_g.config
            net_g.train()
            n_trained = max(1, len(spk_map))
            with torch.no_grad():
                net_g.timbre_bank.global_emb.weight[0] = net_g.timbre_bank.global_emb.weight[:n_trained].mean(dim=0)
                net_g.timbre_bank.proto_values.weight[0] = net_g.timbre_bank.proto_values.weight[:n_trained].mean(dim=0)
            cur_embedder = str(embedder or "spin-v2").strip().lower()
            ft_content_lr = float(tcfg.get("finetune_content_lr", 0.0))
            if cur_embedder == base_embedder and ft_content_lr <= 0.0:
                for mod in (net_g.content_norm, net_g.content_down):
                    for p in mod.parameters():
                        p.requires_grad_(False)
            elif cur_embedder != base_embedder:
                print(
                    f"[HSVC] Warning: fine-tuning embedder '{cur_embedder}' differs from base checkpoint "
                    f"embedder '{base_embedder}'; keeping content_norm/content_down trainable for adaptation.",
                    flush=True,
                )
            else:
                print(
                    f"[HSVC] Lightly adapting content_norm/content_down at lr={ft_content_lr:.1e} for target-speaker projection.",
                    flush=True,
                )
            print(f"[HSVC] Fine-tuning from base package: {resolved_base}", flush=True)
        else:
            net_g = HSVCGenerator(mcfg).to(resolved_dev)
            print(
                f"[HSVC] Pretraining from scratch ({resolved_cfg}, sr={mcfg.sample_rate} Hz, "
                f"speakers={len(speaker_map)}, swap={'on' if use_swap else 'off'}, "
                f"use_spec_res={mcfg.use_spec_res})",
                flush=True,
            )

        if cfg_json["model"].get("use_soft_limiter", True):
            net_g.config.use_soft_limiter = True
        ema_g = copy.deepcopy(net_g).eval()
        for p in ema_g.parameters():
            p.requires_grad_(False)

        net_d = MultiDomainSANDiscriminator(sample_rate=mcfg.sample_rate).to(resolved_dev)
        disc_loaded = False
        if resolved_disc:
            d_ck = torch.load(resolved_disc, map_location="cpu", weights_only=False)
            d_state = d_ck.get("model", d_ck.get("net_d", d_ck))
            try:
                net_d.load_state_dict(d_state, strict=True)
                disc_loaded = True
                print(f"[HSVC] Loaded pretrained discriminator ({type(net_d).__name__}): {resolved_disc}", flush=True)
            except RuntimeError:
                cur_d_sd = net_d.state_dict()
                matched_sd = {
                    k: v
                    for k, v in d_state.items()
                    if k in cur_d_sd and tuple(v.shape) == tuple(cur_d_sd[k].shape)
                }
                if len(matched_sd) >= max(1, int(0.8 * len(cur_d_sd))):
                    net_d.load_state_dict(matched_sd, strict=False)
                    disc_loaded = True
                    print(
                        f"[HSVC] Loaded SR-adapted pretrained discriminator ({type(net_d).__name__}, "
                        f"{len(matched_sd)}/{len(cur_d_sd)} tensors matched): {resolved_disc}",
                        flush=True,
                    )
                else:
                    print(
                        f"[HSVC] Skipping incompatible pretrained discriminator {resolved_disc} "
                        f"for {type(net_d).__name__}; initializing discriminator fresh.",
                        flush=True,
                    )

        criterion = HSVCLoss(sr=mcfg.sample_rate, hop_in=mcfg.hop_in).to(resolved_dev)
        env_loss_weight = float(tcfg.get("subband_env_weight", 1.0))
        env_criterion = SubbandEnvelopeLoss(sample_rate=mcfg.sample_rate).to(resolved_dev) if env_loss_weight > 0.0 else None
        harm_valley_weight = float(tcfg.get("harmonic_peak_valley_weight", 5.0))
        harm_valley_crit = (
            HarmonicPeakValleyLoss(sample_rate=mcfg.sample_rate, hop_length=mcfg.hop_in).to(resolved_dev)
            if harm_valley_weight > 0.0
            else None
        )
        mel_w = float(tcfg.get("mel_weight", 28.0))
        stft_mag_w = float(tcfg.get("stft_mag_weight", 8.0))
        stft_sc_w = float(tcfg.get("stft_sc_weight", 4.0))
        delta_w = float(tcfg.get("delta_weight", 6.0))

        ca_weight = float(tcfg.get("content_anchor_weight", 6.0)) if content_anchor_weight < 0 else float(content_anchor_weight)
        ca_hinge = float(tcfg.get("content_anchor_hinge", 0.84)) if content_anchor_hinge < 0 else float(content_anchor_hinge)
        content_anchor = None
        cv_resampler = None
        spk_adv = None
        spk_critic = None
        optim_sc = None
        valid_sids_t = torch.tensor([0], dtype=torch.long, device=resolved_dev)
        spk_med_f0 = torch.full((mcfg.num_speakers,), 180.0, device=resolved_dev)

        use_fused = rt.use_fused_adamw
        if use_swap:
            spk_adv = UtteranceSpeakerAdversary(mcfg.bottleneck_dim, mcfg.num_speakers).to(resolved_dev)
            spk_critic = HardenedSpectralSpeakerCritic(mcfg.num_speakers, sr=mcfg.sample_rate).to(resolved_dev)
            optim_sc = torch.optim.AdamW(spk_critic.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=1e-4, fused=use_fused)
            spk_f0_lists = {}
            seen_per_spk = {}
            if isinstance(ds, LegacyExpHSVCDataset):
                for _, _, f0p, item_sid in ds.items:
                    if seen_per_spk.get(item_sid, 0) >= 12:
                        continue
                    seen_per_spk[item_sid] = seen_per_spk.get(item_sid, 0) + 1
                    f0_v = np.load(f0p).astype(np.float32)
                    v = f0_v[f0_v > 50.0]
                    if len(v) > 5:
                        spk_f0_lists.setdefault(int(item_sid), []).append(float(np.median(v)))
            else:
                for it, fp in ds.items:
                    item_sid = int(it["sid"])
                    if seen_per_spk.get(item_sid, 0) >= 12:
                        continue
                    seen_per_spk[item_sid] = seen_per_spk.get(item_sid, 0) + 1
                    f0_v = np.load(fp)["f0_100hz"]
                    v = f0_v[f0_v > 50.0]
                    if len(v) > 5:
                        spk_f0_lists.setdefault(item_sid, []).append(float(np.median(v)))
            for k, vals in spk_f0_lists.items():
                spk_med_f0[k] = float(np.median(vals))
            valid_sids_t = torch.tensor(sorted(spk_f0_lists.keys()) or ds.unique_sids, dtype=torch.long, device=resolved_dev)
            if ca_weight > 0.0:
                try:
                    content_anchor = load_embedder(embedder, cache_dir=cache_dir).to(resolved_dev).eval()
                    for p in content_anchor.parameters():
                        p.requires_grad_(False)
                    cv_resampler = torchaudio.transforms.Resample(mcfg.sample_rate, 16000).to(resolved_dev)
                    print(f"[HSVC] Hinged ContentVec phonetic anchor enabled (weight={ca_weight}, hinge={ca_hinge})", flush=True)
                except Exception as exc:
                    print(f"[HSVC] Could not load ContentVec anchor ({exc}); continuing without phonetic anchor.", flush=True)
            optim_g = torch.optim.AdamW(
                list(net_g.parameters()) + list(spk_adv.parameters()),
                lr=tcfg["learning_rate"],
                betas=tuple(tcfg["betas"]),
                weight_decay=tcfg["weight_decay"],
                fused=use_fused,
            )
        elif not finetune_mode:
            backbone_named_params = []
            backbone_init = None
            optim_g = torch.optim.AdamW(
                net_g.parameters(),
                lr=tcfg["learning_rate"],
                betas=tuple(tcfg["betas"]),
                weight_decay=tcfg["weight_decay"],
                fused=use_fused,
            )
        else:
            _dec_prefixes = (
                "dec_1d_blocks.",
                "latent_to_2d.",
                "src_to_2d.",
                "spec_2d_blocks.",
                "head_1d.",
                "head_2d.",
            )
            decoder_named_params = (
                [
                    (n, p)
                    for n, p in net_g.named_parameters()
                    if p.requires_grad and n.startswith(_dec_prefixes)
                ]
                if "finetune_decoder_lr" in tcfg
                else []
            )
            decoder_names = {n for n, _ in decoder_named_params}
            content_named_params = (
                [
                    (n, p)
                    for n, p in net_g.named_parameters()
                    if p.requires_grad and n.startswith(("content_norm.", "content_down."))
                ]
                if float(tcfg.get("finetune_content_lr", 0.0)) > 0.0
                else []
            )
            content_names = {n for n, _ in content_named_params}
            backbone_named_params = [
                (n, p)
                for n, p in net_g.named_parameters()
                if p.requires_grad
                and not n.startswith("timbre_bank.")
                and n not in decoder_names
                and n not in content_names
            ]
            backbone_init = {n: p.detach().clone() for n, p in backbone_named_params}
            content_init = {n: p.detach().clone() for n, p in content_named_params}
            content_l2_weight = float(tcfg.get("finetune_content_l2_sp_weight", 2e-4))
            decoder_init = {n: p.detach().clone() for n, p in decoder_named_params}
            decoder_l2_scale = float(tcfg.get("finetune_decoder_l2_sp_scale", 0.0))
            param_groups = [
                {"params": net_g.timbre_bank.parameters(), "lr": tcfg["finetune_timbre_lr"]},
                {
                    "params": [p for _, p in backbone_named_params],
                    "lr": tcfg["finetune_backbone_lr"],
                },
            ]
            if content_named_params:
                param_groups.append(
                    {"params": [p for _, p in content_named_params], "lr": float(tcfg["finetune_content_lr"])}
                )
            if decoder_named_params:
                dec_lr = float(tcfg["finetune_decoder_lr"])
                param_groups.append({"params": [p for _, p in decoder_named_params], "lr": dec_lr})
                print(
                    f"[HSVC] Fine-tuning spectral decoder ({sum(p.numel() for _, p in decoder_named_params):,} params) "
                    f"at lr={dec_lr:.1e}, l2_sp_scale={decoder_l2_scale:.2f}x",
                    flush=True,
                )
            if not use_swap:
                net_g._ft_f0_jitter_prob = float(tcfg.get("finetune_prosody_f0_jitter_prob", 0.0))
                net_g._ft_f0_jitter_semitones = float(tcfg.get("finetune_prosody_f0_jitter_semitones", 12.0))
                net_g._ft_src_mag_drop_prob = float(tcfg.get("finetune_src_mag_drop_prob", 0.0))
                net_g._ft_hf_drop_prob = float(tcfg.get("finetune_hf_drop_prob", 0.0))
                net_g._ft_content_noise_std = float(tcfg.get("finetune_content_noise_std", 0.0))
                net_g._ft_content_dropout = float(tcfg.get("finetune_content_dropout", 0.0))
                net_g._ft_bottleneck_noise_std = float(tcfg.get("finetune_bottleneck_noise_std", 0.0))
                net_g._ft_bottleneck_dropout = float(tcfg.get("finetune_bottleneck_dropout", 0.0))
                if (
                    net_g._ft_f0_jitter_prob > 0.0
                    or net_g._ft_src_mag_drop_prob > 0.0
                    or net_g._ft_hf_drop_prob > 0.0
                ):
                    print(
                        f"[HSVC] Domain-invariant FT aug enabled (prosody F0 jitter p={net_g._ft_f0_jitter_prob:.2f} "
                        f"±{net_g._ft_f0_jitter_semitones:.1f} st, src_mag drop p={net_g._ft_src_mag_drop_prob:.2f}, "
                        f"hf_db drop p={net_g._ft_hf_drop_prob:.2f}).",
                        flush=True,
                    )
                if (
                    net_g._ft_content_noise_std > 0.0
                    or net_g._ft_content_dropout > 0.0
                    or net_g._ft_bottleneck_noise_std > 0.0
                    or net_g._ft_bottleneck_dropout > 0.0
                ):
                    print(
                        f"[HSVC] Bottleneck De-Leak FT reg enabled ("
                        f"c_noise={net_g._ft_content_noise_std:.2f}, c_drop={net_g._ft_content_dropout:.2f}, "
                        f"z_noise={net_g._ft_bottleneck_noise_std:.2f}, z_drop={net_g._ft_bottleneck_dropout:.2f}).",
                        flush=True,
                    )
            optim_g = torch.optim.AdamW(
                param_groups,
                betas=tuple(tcfg["betas"]),
                weight_decay=tcfg["weight_decay"],
                fused=use_fused,
            )
        if use_swap:
            backbone_named_params = []
            backbone_init = None
            content_named_params = []
            content_init = None
            content_l2_weight = 0.0
            decoder_named_params = []
            decoder_init = None
            decoder_l2_scale = 0.0
        elif not finetune_mode:
            content_named_params = []
            content_init = None
            content_l2_weight = 0.0
            decoder_named_params = []
            decoder_init = None
            decoder_l2_scale = 0.0

        l2_sp_weight = float(tcfg.get("finetune_l2_sp_weight", 5e-4)) if finetune_mode else 0.0
        ft_adv_max = float(tcfg.get("finetune_adv_weight", 0.35))
        ft_disc_lr = float(tcfg.get("finetune_disc_lr", 6e-5))
        ft_lecam_weight = float(tcfg.get("finetune_lecam_weight", 0.30)) if finetune_mode else 0.0
        ft_d_gate_min = float(tcfg.get("finetune_d_gate_min", 0.35)) if finetune_mode else 0.0
        ft_d_gate_max = float(tcfg.get("finetune_d_gate_max", 0.85)) if finetune_mode else 0.0
        if finetune_mode and steps > 6000:
            long_d_scale = max(0.5, (6000.0 / float(steps)) ** 0.25)
            ft_disc_lr = ft_disc_lr * long_d_scale
            if l2_sp_weight <= 0.0:
                l2_sp_weight = 5e-5
            print(
                f"[HSVC] Long fine-tune ({steps:,} steps): scaled disc_lr={ft_disc_lr:.2e}, "
                f"backbone l2_sp={l2_sp_weight:.1e}, lecam={ft_lecam_weight:.2f}, "
                f"d_gate=[{ft_d_gate_min:.2f}, {ft_d_gate_max:.2f}].",
                flush=True,
            )

        optim_d = torch.optim.AdamW(
            net_d.parameters(),
            lr=ft_disc_lr if finetune_mode else tcfg["disc_learning_rate"],
            betas=tuple(tcfg["betas"]),
            weight_decay=tcfg["weight_decay"],
            fused=use_fused,
        )

        def _make_warmup_cosine(optimizer: torch.optim.Optimizer, total_steps: int, w_steps: int, min_ratio: float):
            total_s = max(1, int(total_steps))
            w = max(0, min(int(w_steps), max(0, total_s - 1)))
            floor = max(1e-4, min(1.0, float(min_ratio)))

            def _lr_lambda(cur_step: int) -> float:
                if w > 0 and cur_step < w:
                    return 0.1 + 0.9 * (float(cur_step + 1) / float(w))
                prog = float(max(0, cur_step - w)) / float(max(1, total_s - w))
                prog = min(1.0, prog)
                return floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * prog))

            return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

        if finetune_mode:
            ft_warmup = min(int(tcfg.get("finetune_warmup_steps", 150)), max(0, steps // 10))
            g_min_ratio = max(0.05, min(0.25, (tcfg["finetune_backbone_lr"] * 0.1) / max(tcfg["finetune_backbone_lr"], 1e-8)))
            d_min_ratio = max(0.05, min(0.25, 5e-6 / max(ft_disc_lr, 1e-8)))
            sched_g = _make_warmup_cosine(optim_g, steps, ft_warmup, g_min_ratio)
            sched_d = _make_warmup_cosine(optim_d, steps, ft_warmup, d_min_ratio)
        else:
            pt_warmup = min(int(tcfg.get("warmup_steps", 0)), max(0, steps // 10))
            lr_floor = float(tcfg.get("lr_final_ratio", 0.05))
            sched_g = _make_warmup_cosine(optim_g, steps, pt_warmup, lr_floor)
            sched_d = _make_warmup_cosine(optim_d, steps, pt_warmup // 2, lr_floor)

        step = 0
        epoch_idx = 0
        lowest_value = {"step": 0, "value": float("inf"), "epoch": 0}
        ema_loss_d: Optional[float] = None
        lecam_ema_real: Optional[List[float]] = None
        lecam_ema_fake: Optional[List[float]] = None
        ema_d_update_rate: float = 1.0
        resume_ckpt = os.path.join(output_dir, "G_hsvc_latest.pt")
        if (not cleanup) and os.path.isfile(resume_ckpt):
            try:
                ck = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
                net_g.load_state_dict(ck["net_g"])
                ema_g.load_state_dict(ck["ema_g"])
                net_d.load_state_dict(ck["net_d"])
                if use_swap and "spk_adv" in ck and "spk_critic" in ck:
                    spk_adv.load_state_dict(ck["spk_adv"])
                    spk_critic.load_state_dict(ck["spk_critic"])
                    if "optim_sc" in ck:
                        optim_sc.load_state_dict(ck["optim_sc"])
                optim_g.load_state_dict(ck["optim_g"])
                optim_d.load_state_dict(ck["optim_d"])
                for opt in (optim_g, optim_d, optim_sc):
                    if opt is not None:
                        for pg in opt.param_groups:
                            pg["fused"] = use_fused
                step = int(ck.get("step", 0))
                epoch_idx = int(ck.get("epoch", 0))
                if "sched_g" in ck:
                    try:
                        sched_g.load_state_dict(ck["sched_g"])
                    except Exception:
                        sched_g.last_epoch = step
                elif step > 0:
                    sched_g.last_epoch = step
                if "sched_d" in ck:
                    try:
                        sched_d.load_state_dict(ck["sched_d"])
                    except Exception:
                        sched_d.last_epoch = step
                elif step > 0:
                    sched_d.last_epoch = step
                if isinstance(ck.get("lowest_value"), dict):
                    lowest_value.update(ck["lowest_value"])
                if ck.get("ema_loss_d") is not None:
                    ema_loss_d = float(ck["ema_loss_d"])
                if isinstance(ck.get("lecam_ema_real"), list):
                    lecam_ema_real = [float(x) for x in ck["lecam_ema_real"]]
                if isinstance(ck.get("lecam_ema_fake"), list):
                    lecam_ema_fake = [float(x) for x in ck["lecam_ema_fake"]]
                if ck.get("ema_d_update_rate") is not None:
                    ema_d_update_rate = float(ck["ema_d_update_rate"])
                print(f"[HSVC] Resumed training from epoch {epoch_idx}, step {step}.", flush=True)
            except Exception as exc:
                print(f"[HSVC] Could not resume from {resume_ckpt} ({exc}); starting fresh.", flush=True)

        disc_samples = tcfg["disc_frames"] * mcfg.hop_in
        if finetune_mode and disc_loaded:
            adv_warmup = min(int(tcfg.get("finetune_adv_warmup_steps", 100)), max(0, steps // 10))
        elif finetune_mode:
            adv_warmup = min(150, max(0, steps // 5))
        else:
            adv_warmup = tcfg["adv_warmup_steps"]
        adv_ramp_steps = float(min(300, max(50, steps // 5))) if finetune_mode else 1000.0
        dataset_length_str = _format_duration(getattr(ds, "total_duration_s", 0.0))
        creation_date = datetime.datetime.now().isoformat()

        def _make_meta(ep: int, st: int) -> dict:
            return {
                "model_name": model_name,
                "epoch": ep,
                "step": st,
                "creation_date": creation_date,
                "dataset_length": dataset_length_str,
                "embedder_model": embedder,
                "author": "HSVC",
            }

        def _save_resume(ep: int, st: int) -> None:
            payload = {
                "epoch": ep,
                "step": st,
                "lowest_value": lowest_value,
                "net_g": net_g.state_dict(),
                "ema_g": ema_g.state_dict(),
                "net_d": net_d.state_dict(),
                "optim_g": optim_g.state_dict(),
                "optim_d": optim_d.state_dict(),
                "sched_g": sched_g.state_dict(),
                "sched_d": sched_d.state_dict(),
                "ema_loss_d": ema_loss_d,
                "lecam_ema_real": lecam_ema_real,
                "lecam_ema_fake": lecam_ema_fake,
                "ema_d_update_rate": ema_d_update_rate,
            }
            if use_swap and spk_adv is not None and spk_critic is not None and optim_sc is not None:
                payload["spk_adv"] = spk_adv.state_dict()
                payload["spk_critic"] = spk_critic.state_dict()
                payload["optim_sc"] = optim_sc.state_dict()
            torch.save(payload, resume_ckpt)
            if not save_only_latest:
                torch.save(payload, os.path.join(output_dir, f"G_hsvc_{ep}e_{st}s.pt"))

        def _export_disc(path: str, st: int) -> None:
            torch.save({"architecture": "hsvc_disc", "step": st, "model": net_d.state_dict()}, path)

        embedded_index_dict: Optional[dict] = None
        if finetune_mode and embed_index and int(embed_index_k) > 0:
            try:
                from hsvc.vc.index import EmbeddedFeatureIndex, _load_feature_file

                feat_arrays = []
                for item in getattr(ds, "items", []):
                    fp = item[1] if isinstance(item, tuple) and len(item) >= 2 else None
                    if isinstance(fp, str) and os.path.isfile(fp):
                        arr = _load_feature_file(fp, drop_silent_db=-52.0)
                        if arr is not None and arr.ndim == 2 and arr.shape[0] > 0:
                            feat_arrays.append(arr)
                if feat_arrays:
                    all_c50 = np.concatenate(feat_arrays, axis=0)
                    if all_c50.shape[0] > 250_000:
                        step_s = all_c50.shape[0] / 250_000.0
                        all_c50 = all_c50[np.floor(np.arange(250_000) * step_s).astype(np.int64)]
                    emb_idx = EmbeddedFeatureIndex.from_features(
                        all_c50,
                        max_vectors=int(embed_index_k),
                        quant=str(embed_index_quant),
                        embedder_model=embedder,
                        device=resolved_dev,
                    )
                    embedded_index_dict = emb_idx.to_dict()
                    info_idx = emb_idx.summary()
                    print(
                        f"[HSVC] Embedded native feature index: {info_idx['num_vectors']:,} "
                        f"{info_idx['quant'].upper()} centroids ({info_idx['size_mb']:.2f} MB) "
                        f"from {info_idx['num_source_frames']:,} frames.",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[HSVC] Warning: could not build embedded feature index ({exc}); continuing without it.", flush=True)

        t0 = time.time()
        tb_dir = os.path.join(output_dir, "eval")
        os.makedirs(tb_dir, exist_ok=True)
        tb = HSVCTensorBoardLogger(tb_dir, sample_rate=mcfg.sample_rate, hop_in=mcfg.hop_in)
        tb.log_run_summary(
            {
                "Model Name": model_name,
                "Architecture": f"HSVC ({'Fine-Tune' if finetune_mode else 'Pretrain from Scratch'})",
                "Sample Rate": f"{mcfg.sample_rate} Hz (use_spec_res={mcfg.use_spec_res})",
                "Parameters": f"G={sum(p.numel() for p in net_g.parameters())/1e6:.2f}M · D={sum(p.numel() for p in net_d.parameters())/1e6:.2f}M",
                "Dataset": f"{len(ds):,} clips ({dataset_length_str}) · {len(speaker_map)} speaker(s)",
                "Training": f"{steps:,} steps · batch_size={batch_size} · precision={rt.precision} · swap={'on' if use_swap else 'off'}",
                "Device": rt.summary_line(),
            },
            use_swap=use_swap,
        )
        print(
            f"[HSVC] Training '{model_name}' on {resolved_dev} ({rt.precision}) for {steps} steps "
            f"({len(ds)} clips, {dataset_length_str}, batch_size={batch_size})...",
            flush=True,
        )

        use_amp = rt.use_amp
        amp_dtype = rt.amp_dtype
        use_scaler = rt.use_scaler
        scaler_g = torch.amp.GradScaler("cuda", enabled=use_scaler)
        scaler_d = torch.amp.GradScaler("cuda", enabled=use_scaler)
        epoch_recorder = EpochRecorder()
        preview_sample = None
        last_swap_tb = {}
        last_loss_g_val = 0.0
        saved_ep_paths = set()
        while step < steps:
            epoch_idx += 1
            ep_loss_g_sum = 0.0
            ep_loss_recon_sum = 0.0
            ep_batches = 0
            with tqdm(
                total=min(len(loader), max(1, steps - step)),
                leave=False,
                mininterval=0.5,
            ) as pbar:
                for batch in loader:
                    if step >= steps:
                        break
                    step_t0 = time.perf_counter()
                    content, f0, vuv_conf, energy_db, hf_energy_db, wave, sid = [b.to(resolved_dev, non_blocking=True) for b in batch]
                    active_mask = (energy_db > -55.0).float()
                    if preview_sample is None:
                        preview_sample = (
                            content[:1].detach().cpu(),
                            f0[:1].detach().cpu(),
                            vuv_conf[:1].detach().cpu(),
                            energy_db[:1].detach().cpu(),
                            hf_energy_db[:1].detach().cpu(),
                            wave[:1].detach().cpu(),
                            sid[:1].detach().cpu(),
                        )

                    if use_swap and (step < 70000 or step % 2 == 0):
                        spk_critic.requires_grad_(True)
                        spk_critic.train()
                        sc_logits_real, _ = spk_critic(wave, active_mask, apply_specaug=True)
                        loss_sc = F.cross_entropy(sc_logits_real, sid, label_smoothing=0.1)
                        optim_sc.zero_grad(set_to_none=True)
                        loss_sc.backward()
                        optim_sc.step()
                        with torch.no_grad():
                            spk_critic.eval()
                            _, clean_emb = spk_critic(wave, active_mask, apply_specaug=False)
                            spk_critic.update_centroids(clean_emb, sid)
                        last_swap_tb["speaker_critic_acc"] = float((sc_logits_real.argmax(-1) == sid).float().mean().item())

                    content_aug_p = (
                        float(tcfg.get("finetune_content_aug_prob", 0.0))
                        if finetune_mode
                        else 0.35
                    )
                    if content_aug_p > 0.0 and np.random.rand() < content_aug_p:
                        c_scale = 1.0 + 0.05 * torch.randn(content.shape[0], 1, content.shape[-1], device=resolved_dev)
                        content_g = content * c_scale + 0.025 * torch.randn_like(content)
                    else:
                        content_g = content

                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        y_hat, z_content, _ = net_g(
                            content_g,
                            f0,
                            vuv_conf,
                            energy_db,
                            hf_energy_db,
                            sid,
                            return_bottleneck=True,
                            reduce_artifacts=False,
                        )

                    total_s = wave.shape[-1]
                    d_start = int(np.random.randint(0, total_s - disc_samples + 1)) if total_s > disc_samples else 0
                    wave_d, yhat_d = wave[..., d_start : d_start + disc_samples], y_hat[..., d_start : d_start + disc_samples]

                    if finetune_mode:
                        adv_weight = ft_adv_max * min(1.0, max(0.0, (step - adv_warmup) / adv_ramp_steps))
                    else:
                        adv_weight = min(1.0, max(0.0, (step - adv_warmup) / 1000.0))
                    loss_d_val = 0.0
                    lecam_val = 0.0
                    grad_norm_d = None
                    if step >= adv_warmup:
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            y_d_r, y_d_g, _, _ = net_d(wave_d, yhat_d.detach(), san_training=True)
                            loss_d, _, _ = bigvsan_discriminator_loss(y_d_r, y_d_g)
                        loss_d_val = float(loss_d.item())

                        do_d_step = bool(torch.isfinite(loss_d))
                        loss_d_opt = loss_d
                        if do_d_step and finetune_mode:
                            loss_lecam, r_means, f_means = lecam_discriminator_reg(
                                y_d_r, y_d_g, lecam_ema_real, lecam_ema_fake
                            )
                            lecam_val = float(loss_lecam.item())
                            ema_loss_d = loss_d_val if ema_loss_d is None else (0.90 * ema_loss_d + 0.10 * loss_d_val)
                            if ft_d_gate_min > 0.0 and (loss_d_val <= 0.15 or ema_loss_d <= ft_d_gate_min):
                                do_d_step = False
                            elif ft_d_gate_max > ft_d_gate_min and ema_loss_d < ft_d_gate_max:
                                p_d = (ema_loss_d - ft_d_gate_min) / max(1e-6, ft_d_gate_max - ft_d_gate_min)
                                do_d_step = bool(np.random.rand() < p_d)
                            if do_d_step and ft_lecam_weight > 0.0:
                                loss_d_opt = loss_d + ft_lecam_weight * loss_lecam
                            if all(math.isfinite(x) for x in r_means) and all(math.isfinite(x) for x in f_means):
                                if lecam_ema_real is None or len(lecam_ema_real) != len(r_means):
                                    lecam_ema_real = list(r_means)
                                    lecam_ema_fake = list(f_means)
                                else:
                                    lecam_ema_real = [0.98 * e + 0.02 * v for e, v in zip(lecam_ema_real, r_means)]
                                    lecam_ema_fake = [0.98 * e + 0.02 * v for e, v in zip(lecam_ema_fake, f_means)]
                            ema_d_update_rate = 0.95 * ema_d_update_rate + 0.05 * (1.0 if do_d_step else 0.0)
                        elif not do_d_step:
                            print(f"[HSVC] WARNING: skipped non-finite D loss at step {step}", flush=True)

                        if do_d_step and torch.isfinite(loss_d_opt):
                            optim_d.zero_grad(set_to_none=True)
                            if use_scaler:
                                scaler_d.scale(loss_d_opt).backward()
                                scaler_d.unscale_(optim_d)
                                grad_norm_d = float(torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0))
                                if math.isfinite(grad_norm_d):
                                    scaler_d.step(optim_d)
                                    scaler_d.update()
                                    net_d.normalize_san_weights()
                                else:
                                    optim_d.zero_grad(set_to_none=True)
                                    scaler_d.update()
                                    print(f"[HSVC] WARNING: skipped non-finite D grad at step {step}", flush=True)
                            else:
                                loss_d_opt.backward()
                                grad_norm_d = float(torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0))
                                if math.isfinite(grad_norm_d):
                                    optim_d.step()
                                    net_d.normalize_san_weights()
                                else:
                                    optim_d.zero_grad(set_to_none=True)
                                    print(f"[HSVC] WARNING: skipped non-finite D grad at step {step}", flush=True)

                    losses = criterion(wave, y_hat, energy_db=energy_db)
                    loss_g1 = (
                        mel_w * losses["mel"]
                        + stft_mag_w * losses["stft_mag"]
                        + stft_sc_w * losses["stft_sc"]
                        + delta_w * losses["delta"]
                        + 3.0 * losses["rms"]
                        + 35.0 * losses["silence"]
                    )
                    if env_criterion is not None and env_loss_weight > 0.0:
                        loss_env = env_criterion(y_hat, wave)
                        losses["envelope"] = loss_env
                        loss_g1 = loss_g1 + env_loss_weight * loss_env
                    if harm_valley_crit is not None and harm_valley_weight > 0.0:
                        loss_hv = harm_valley_crit(y_hat, wave, f0)
                        losses["harm_valley"] = loss_hv
                        loss_g1 = loss_g1 + harm_valley_weight * loss_hv
                    if finetune_mode:
                        loss_sub_f0 = _compute_sub_f0_noise_loss(y_hat, wave, f0, energy_db, mcfg.sample_rate, mcfg.hop_in)
                        loss_g1 = loss_g1 + 2.5 * loss_sub_f0
                    loss_recon_val = float(loss_g1.item())
                    if finetune_mode:
                        if backbone_init is not None and l2_sp_weight > 0.0:
                            l2_sp = sum((p - backbone_init[n]).pow(2).sum() for n, p in backbone_named_params)
                            if decoder_init is not None and decoder_named_params and decoder_l2_scale > 0.0:
                                l2_sp = l2_sp + decoder_l2_scale * sum(
                                    (p - decoder_init[n]).pow(2).sum() for n, p in decoder_named_params
                                )
                            loss_g1 = loss_g1 + l2_sp_weight * l2_sp
                        if content_init is not None and content_named_params and content_l2_weight > 0.0:
                            loss_g1 = loss_g1 + content_l2_weight * sum(
                                (p - content_init[n]).pow(2).sum() for n, p in content_named_params
                            )
                    if use_swap:
                        grl_ramp = min(1.0, step / 4000.0)
                        grl_lam = float(tcfg.get("grl_weight", 0.25)) * grl_ramp
                        u_logits = spk_adv(z_content.float(), active_mask, lambd=grl_lam)
                        loss_grl = F.cross_entropy(u_logits, sid)
                        spk_critic.requires_grad_(False)
                        spk_critic.eval()
                        sc_logits_r, sc_emb_r = spk_critic(y_hat, active_mask, apply_specaug=False)
                        loss_spk_r = (
                            0.35 * F.cross_entropy(sc_logits_r, sid, label_smoothing=0.1)
                            + 1.5 * (1.0 - F.cosine_similarity(sc_emb_r, spk_critic.centroids[sid], dim=-1)).mean()
                        )
                        loss_g1 = loss_g1 + 0.80 * loss_grl + (0.45 if adv_weight > 0.0 else 0.25) * loss_spk_r
                        last_swap_tb["grl_loss"] = float(loss_grl.item())
                        last_swap_tb["grl_lambda"] = float(grl_lam)

                    adv_gen_val = 0.0
                    feat_match_val = 0.0
                    if step >= adv_warmup and adv_weight > 0.0:
                        net_d.requires_grad_(False)
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            with torch.no_grad():
                                _, fmap_r = net_d.forward_single(wave_d, san_training=False, return_fmaps=True)
                            y_d_g, fmap_g = net_d.forward_single(yhat_d, san_training=False, return_fmaps=True)
                        l_gen = bigvsan_generator_loss(y_d_g)[0]
                        l_fm = relative_feature_loss(fmap_r, fmap_g)
                        adv_gen_val = float(l_gen.item())
                        feat_match_val = float(l_fm.item())
                        loss_g1 = loss_g1 + adv_weight * (4.0 * l_gen + 3.0 * l_fm)
                        net_d.requires_grad_(True)

                    optim_g.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler_g.scale(loss_g1).backward()
                    else:
                        loss_g1.backward()

                    if use_swap and step >= tcfg["swap_start_steps"] and (step % tcfg.get("swap_every", 2) == 0):
                        rand_idx = torch.randint(0, len(valid_sids_t), (sid.shape[0],), device=resolved_dev)
                        tgt_sid = valid_sids_t[rand_idx]
                        tgt_sid = torch.where(tgt_sid == sid, valid_sids_t[(rand_idx + 1) % len(valid_sids_t)], tgt_sid)
                        use_unshifted = ((step // max(1, int(tcfg.get("swap_every", 2)))) % 2 == 0)
                        if use_unshifted:
                            ratio = torch.ones_like(sid, dtype=torch.float32)
                        else:
                            ratio = (spk_med_f0[tgt_sid] / spk_med_f0[sid].clamp_min(60.0)).clamp(0.65, 1.55)
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            y_swap = net_g(
                                content_g,
                                f0 * ratio.unsqueeze(1),
                                vuv_conf,
                                energy_db,
                                hf_energy_db,
                                tgt_sid,
                                reduce_artifacts=False,
                            )
                        sc_logits_s, sc_emb_s = spk_critic(y_swap, active_mask, apply_specaug=True)
                        loss_swap_ce = F.cross_entropy(sc_logits_s, tgt_sid, label_smoothing=0.1)
                        loss_swap_cos = (1.0 - F.cosine_similarity(sc_emb_s, spk_critic.centroids[tgt_sid], dim=-1)).mean()
                        loss_swap_rms_48k = F.l1_loss(compute_10ms_log_rms(y_swap, mcfg.hop_in), compute_10ms_log_rms(wave, mcfg.hop_in))
                        if cv_resampler is not None:
                            ys_16k_all = cv_resampler(y_swap[:, 0].float())
                            with torch.no_grad():
                                w_16k_all = cv_resampler(wave[:, 0].float())
                            loss_swap_rms_16k = F.l1_loss(
                                compute_10ms_log_rms(ys_16k_all.unsqueeze(1), 160),
                                compute_10ms_log_rms(w_16k_all.unsqueeze(1), 160),
                            )
                            loss_swap_rms = 2.0 * loss_swap_rms_48k + 1.5 * loss_swap_rms_16k
                        else:
                            ys_16k_all = w_16k_all = None
                            loss_swap_rms = 2.0 * loss_swap_rms_48k
                        e_sub_s, e_low_s, e_mid_s, e_hf_s = compute_band_log_energy(y_swap, sr=mcfg.sample_rate, frame_mask_bt=active_mask)
                        with torch.no_grad():
                            e_sub_w, e_low_w, e_mid_w, e_hf_w = compute_band_log_energy(wave, sr=mcfg.sample_rate, frame_mask_bt=active_mask)
                        hf_tilt_s, hf_tilt_w = e_hf_s - e_mid_s, e_hf_w - e_mid_w
                        loss_swap_hf = (
                            1.2 * F.relu(hf_tilt_s - hf_tilt_w - 2.0).mean()
                            + 0.4 * F.relu(hf_tilt_w - hf_tilt_s - 6.0).mean()
                            + 0.8 * F.relu(e_hf_s - e_hf_w - 3.0).mean()
                        )
                        if use_unshifted:
                            voiced_mask = ((f0 > 50.0) & (energy_db > -45.0)).float()
                            ev_sub_s, ev_low_s, _, _ = compute_band_log_energy(y_swap, sr=mcfg.sample_rate, frame_mask_bt=voiced_mask)
                            with torch.no_grad():
                                ev_sub_w, ev_low_w, _, _ = compute_band_log_energy(wave, sr=mcfg.sample_rate, frame_mask_bt=voiced_mask)
                            f0_has_sub = ((f0 > 50.0) & (f0 < 165.0) & (energy_db > -45.0)).float().mean(dim=1) > 0.12
                            f0_has_low = voiced_mask.mean(dim=1) > 0.15
                            loss_sub = (F.relu((ev_sub_w - ev_sub_s) - 9.0) * f0_has_sub.float()).sum() / f0_has_sub.float().sum().clamp_min(1.0)
                            loss_low = (F.relu((ev_low_w - ev_low_s) - 6.0) * f0_has_low.float()).sum() / f0_has_low.float().sum().clamp_min(1.0)
                            loss_swap_low = 1.0 * loss_sub + 0.6 * loss_low
                            last_swap_tb["swap_sub_gap_db"] = float((ev_sub_s - ev_sub_w).mean().item())
                        else:
                            loss_swap_low = torch.tensor(0.0, device=resolved_dev)
                        net_d.requires_grad_(False)
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            y_d_s, _ = net_d.forward_single(
                                y_swap[..., d_start : d_start + disc_samples],
                                san_training=False,
                                return_fmaps=False,
                            )
                        loss_swap_adv = 4.0 * bigvsan_generator_loss(y_d_s)[0]
                        net_d.requires_grad_(True)
                        swap_ramp = min(1.0, (step - tcfg["swap_start_steps"]) / 3000.0)
                        swap_loss = (
                            0.70 * loss_swap_ce
                            + 2.8 * loss_swap_cos
                            + loss_swap_rms
                            + 1.5 * loss_swap_adv
                            + 1.5 * loss_swap_hf
                            + 1.2 * loss_swap_low
                        )
                        if content_anchor is not None and ys_16k_all is not None:
                            n_ca = min(6, y_swap.shape[0])
                            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                                cv_swap = content_anchor(ys_16k_all[:n_ca])["last_hidden_state"]
                                with torch.no_grad():
                                    cv_ref = content_anchor(w_16k_all[:n_ca])["last_hidden_state"]
                            m_cv = F.interpolate(active_mask[:n_ca].unsqueeze(1), size=cv_swap.shape[1], mode="nearest")[:, 0]
                            cos_c = F.cosine_similarity(cv_swap.float(), cv_ref.float(), dim=-1)
                            loss_swap_content = (F.relu(ca_hinge - cos_c) * m_cv).sum() / m_cv.sum().clamp_min(1.0)
                            swap_loss = swap_loss + ca_weight * loss_swap_content
                            last_swap_tb["swap_phonetic_cos"] = float((cos_c * m_cv).sum().item() / m_cv.sum().clamp_min(1.0).item())
                        last_swap_tb["swap_target_acc"] = float((sc_logits_s.argmax(-1) == tgt_sid).float().mean().item())
                        last_swap_tb["swap_hf_gap_db"] = float((e_hf_s - e_hf_w).mean().item())
                        last_swap_tb["swap_rms_loss"] = float(loss_swap_rms.item())
                        last_swap_tb["swap_adv_loss"] = float(loss_swap_adv.item())
                        if use_scaler:
                            scaler_g.scale(swap_ramp * swap_loss).backward()
                        else:
                            (swap_ramp * swap_loss).backward()

                    if use_scaler:
                        scaler_g.unscale_(optim_g)
                        grad_norm_g = float(torch.nn.utils.clip_grad_norm_(net_g.parameters(), 10.0))
                        if math.isfinite(grad_norm_g) and torch.isfinite(loss_g1):
                            scaler_g.step(optim_g)
                            scaler_g.update()
                        else:
                            optim_g.zero_grad(set_to_none=True)
                            scaler_g.update()
                            print(f"[HSVC] WARNING: skipped non-finite G step at step {step}", flush=True)
                    else:
                        grad_norm_g = float(torch.nn.utils.clip_grad_norm_(net_g.parameters(), 10.0))
                        if math.isfinite(grad_norm_g) and torch.isfinite(loss_g1):
                            optim_g.step()
                        else:
                            optim_g.zero_grad(set_to_none=True)
                            print(f"[HSVC] WARNING: skipped non-finite G step at step {step}", flush=True)
                    sched_g.step()
                    if step >= adv_warmup:
                        sched_d.step()
                    ema_target = float(tcfg.get("finetune_ema_decay", 0.995)) if finetune_mode else float(tcfg["ema_decay"])
                    if math.isfinite(grad_norm_g) and torch.isfinite(loss_g1):
                        update_ema(ema_g, net_g, decay=min(ema_target, (1.0 + step) / (10.0 + step)))
                    step += 1
                    step_ms = (time.perf_counter() - step_t0) * 1000.0
                    last_loss_g_val = float(loss_g1.item())
                    ep_loss_g_sum += last_loss_g_val
                    ep_loss_recon_sum += loss_recon_val
                    ep_batches += 1

                    if tb.enabled and (step == 1 or step % 25 == 0 or step == steps):
                        tb.log_step_scalars(
                            step=step,
                            losses=losses,
                            loss_g_total=last_loss_g_val,
                            loss_d=loss_d_val,
                            adv_gen=adv_gen_val,
                            feat_match=feat_match_val,
                            adv_weight=adv_weight,
                            loss_recon=loss_recon_val,
                            lecam_loss=lecam_val if finetune_mode else None,
                            d_update_rate=ema_d_update_rate if finetune_mode else None,
                            optim_g=optim_g,
                            optim_d=optim_d,
                            grad_norm_g=grad_norm_g,
                            grad_norm_d=grad_norm_d,
                            step_ms=step_ms,
                            batch_audio_sec=float(wave.shape[0] * wave.shape[-1]) / float(mcfg.sample_rate),
                            epoch=epoch_idx,
                            wave_sample=wave[0],
                            yhat_sample=y_hat[0],
                            energy_sample=energy_db[0],
                            swap_metrics=last_swap_tb if use_swap else None,
                        )

                    if tb.enabled and preview_sample is not None and (step == 1 or step % 500 == 0 or step == steps):
                        swap_sid_p = None
                        if use_swap and len(valid_sids_t) > 1:
                            src_s = int(preview_sample[6][0].item())
                            alt = [int(x) for x in valid_sids_t.tolist() if int(x) != src_s]
                            if alt:
                                swap_sid_p = torch.tensor([alt[0]], dtype=torch.long)
                        tb.log_media_preview(step, ema_g, *preview_sample, swap_sid_1=swap_sid_p)

                    pbar.set_description_str(f"epoch={epoch_idx} | step={step}", refresh=False)
                    pbar.update(1)
                pbar.refresh()

            avg_ep_loss_recon = ep_loss_recon_sum / max(1, ep_batches)
            if math.isfinite(avg_ep_loss_recon) and avg_ep_loss_recon < lowest_value["value"]:
                lowest_value["value"] = avg_ep_loss_recon
                lowest_value["epoch"] = epoch_idx
                lowest_value["step"] = step
            lowest_value_rounded = round(lowest_value["value"], 3)
            record = f"{model_name} | epoch={epoch_idx} | step={step} | {epoch_recorder.record()}"
            if epoch_idx > 1:
                record = (
                    record
                    + f" | lowest_value={lowest_value_rounded} (epoch {lowest_value['epoch']} and step {lowest_value['step']})"
                )
            print(record, flush=True)

            if save_every_epoch > 0 and epoch_idx % save_every_epoch == 0:
                _save_resume(epoch_idx, step)
                if tb.enabled and preview_sample is not None and (step % 500 != 0):
                    swap_sid_p = None
                    if use_swap and len(valid_sids_t) > 1:
                        src_s = int(preview_sample[6][0].item())
                        alt = [int(x) for x in valid_sids_t.tolist() if int(x) != src_s]
                        if alt:
                            swap_sid_p = torch.tensor([alt[0]], dtype=torch.long)
                    tb.log_media_preview(step, ema_g, *preview_sample, swap_sid_1=swap_sid_p)
                if save_every_weights:
                    ep_path = os.path.join(output_dir, f"{model_name}_{epoch_idx}e_{step}s.pth")
                    ema_g.export_package(
                        ep_path,
                        speaker_map=speaker_map,
                        fp16=fp16_export,
                        metadata=_make_meta(epoch_idx, step),
                        feature_index=embedded_index_dict,
                    )
                    saved_ep_paths.add(ep_path)
                    if not finetune_mode:
                        d_ep_path = os.path.join(output_dir, f"{model_name}_{epoch_idx}e_{step}s_d.pth")
                        _export_disc(d_ep_path, step)

        _save_resume(epoch_idx, step)
        final_meta = _make_meta(epoch_idx, step)
        final_ep_path = os.path.join(output_dir, f"{model_name}_{epoch_idx}e_{step}s.pth")
        if final_ep_path not in saved_ep_paths:
            ema_g.export_package(
                final_ep_path,
                speaker_map=speaker_map,
                fp16=fp16_export,
                metadata=final_meta,
                feature_index=embedded_index_dict,
            )
        pkg_path = os.path.join(output_dir, f"{model_name}.pth")
        ema_g.export_package(
            pkg_path,
            speaker_map=speaker_map,
            fp16=fp16_export,
            metadata=final_meta,
            feature_index=embedded_index_dict,
        )
        if not finetune_mode:
            disc_path = os.path.join(output_dir, f"{model_name}_d.pth")
            _export_disc(disc_path, step)
            print(f"[HSVC] Exported pretrained Discriminator -> {disc_path}", flush=True)
        try:
            sr_label = "44.1k" if mcfg.sample_rate == 44100 else f"{mcfg.sample_rate // 1000}k"
            with open(os.path.join(output_dir, "model_info.json"), "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        **final_meta,
                        "architecture": "HSVC",
                        "vocoder": "HSVC",
                        "sr": sr_label,
                        "embedder_model": embedder,
                    },
                    mf,
                    indent=2,
                )
        except Exception:
            pass
        lowest_value_rounded = round(lowest_value["value"], 3)
        print(
            f"Training has been successfully completed with {epoch_idx} epoch, {step} steps and {round(last_loss_g_val, 3)} loss gen.",
            flush=True,
        )
        print(
            f"Lowest generator loss: {lowest_value_rounded} at epoch {lowest_value['epoch']}, step {lowest_value['step']}",
            flush=True,
        )
        print(f"Model {model_name} trained successfully.", flush=True)
        return pkg_path
    finally:
        if tb is not None:
            tb.close()
        _register_pid(exp_dir or output_dir, add=False)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="HSVC Standalone Trainer & Fine-Tuner")
    p.add_argument("--data-dir", default="", help="Folder of target voice WAV/FLAC/OGG files (auto-prepares features)")
    p.add_argument("--exp-dir", default="", help="Experiment directory (e.g. logs/my-voice)")
    p.add_argument("--model-name", default="hsvc_model")
    p.add_argument("--manifest", default="")
    p.add_argument("--feat-dir", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument("--config", default="48000_v5", help="Bundled config name (48000_v5) or JSON path")
    p.add_argument("--base-package", default="v5", help="Pretrained variant ('v5', 'v5-fp16') or local .pth path ('' with --from-scratch)")
    p.add_argument("--base-discriminator", default="v5-disc", help="Pretrained discriminator ('v5-disc') or local _d.pth path")
    p.add_argument("--from-scratch", action="store_true", help="Train from scratch instead of fine-tuning from pretrained base")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--save-every-epoch", type=int, default=10)
    p.add_argument("--save-only-latest", action="store_true", default=False)
    p.add_argument("--save-every-weights", action="store_true", default=False)
    p.add_argument("--cleanup", action="store_true", default=False)
    p.add_argument("--cache-data-in-gpu", action="store_true", default=False)
    p.add_argument("--fp16-export", action="store_true", default=False)
    p.add_argument("--sample-rate", type=str, default="0", help="Target sample rate (16000..48000, e.g. 34000/40000/44100/48000), 'auto' to detect true voice bandwidth, or '0' to keep base SR")
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--gpu", default="", help="GPU index specifier (e.g. '0', '0-1', or '-' for CPU)")
    p.add_argument("--device", default=None)
    p.add_argument("--embedder", default="auto", help="Speech embedder ('auto' matches base checkpoint)")
    p.add_argument("--rmvpe-path", default=None)
    p.add_argument("--content-anchor-weight", type=float, default=-1.0)
    p.add_argument("--content-anchor-hinge", type=float, default=-1.0)
    p.add_argument("--embed-index", action=argparse.BooleanOptionalAction, default=True, help="Embed a compact pure-tensor retrieval index inside exported fine-tune checkpoints (default: enabled).")
    p.add_argument("--embed-index-k", type=int, default=4096, help="Max prototype vectors for the embedded feature index (default: 4096, ~3 MB INT8).")
    p.add_argument("--embed-index-quant", choices=("int8", "fp16"), default="int8", help="Storage precision for the embedded feature index (default: int8).")
    p.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto", help="Training compute precision (default: auto; reads HSVC_PRECISION env var; safe fp32 on AMD ROCm/ZLUDA, bf16/fp16 on NVIDIA CUDA).")
    p.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=None, help="Override cuDNN/MIOpen auto-tuner (default: auto — enabled on NVIDIA CUDA, disabled on AMD ROCm/ZLUDA).")
    p.add_argument("--allow-rocm-amp", action="store_true", default=False, help="Allow experimental fp16/bf16 AMP on Windows AMD ROCm (disabled by default to prevent MIOpen driver crashes).")
    args = p.parse_args(argv)

    out_dir = args.output_dir or args.exp_dir or os.path.join("logs", args.model_name)
    resolved_dev = _resolve_device(args.device, args.gpu)
    base_pkg = "" if args.from_scratch else args.base_package
    base_disc = "" if args.from_scratch else args.base_discriminator

    train_hsvc(
        output_dir=out_dir,
        model_name=args.model_name,
        data_dir=args.data_dir,
        exp_dir=args.exp_dir,
        manifest_path=args.manifest,
        feat_dir=args.feat_dir,
        config_path=args.config,
        base_package=base_pkg,
        base_discriminator=base_disc,
        epochs=args.epochs,
        steps=args.steps,
        save_every_epoch=args.save_every_epoch,
        save_only_latest=args.save_only_latest,
        save_every_weights=args.save_every_weights,
        cleanup=args.cleanup,
        cache_data_in_gpu=args.cache_data_in_gpu,
        fp16_export=args.fp16_export,
        sample_rate=args.sample_rate,
        batch_size=args.batch_size,
        device=resolved_dev,
        embedder=args.embedder,
        rmvpe_path=args.rmvpe_path,
        content_anchor_weight=args.content_anchor_weight,
        content_anchor_hinge=args.content_anchor_hinge,
        embed_index=args.embed_index,
        embed_index_k=args.embed_index_k,
        embed_index_quant=args.embed_index_quant,
        precision=args.precision,
        cudnn_benchmark=args.cudnn_benchmark,
        allow_rocm_amp=args.allow_rocm_amp,
    )


if __name__ == "__main__":
    main()
