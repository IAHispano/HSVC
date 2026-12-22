"""HSVC Multi-Speaker & Multilingual Base Pretraining Pipeline.

Trains a universal 48 kHz (or any configured sample rate) HSVC base model from scratch
or warm-started from an existing HSVC checkpoint on any multi-speaker, multilingual,
speech, or singing corpus.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as scipy_signal
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from hsvc.vocoder.aperiodicity import compute_aperiodicity_tension_100hz
from hsvc.vocoder.glottal_losses import (
    GlottalCycleEnvelopeLoss,
    HarmonicPeakValleyLoss,
    PhaseAlignedSpectralLoss,
)
from hsvc.vocoder.discriminators import (
    DualDomainDiscriminator,
    HardenedSpectralSpeakerCritic,
    MultiDomainSANDiscriminator,
    UtteranceSpeakerAdversary,
)
from hsvc.hub import get_config_path, load_embedder, resolve_model_path
from hsvc.vocoder.losses import (
    HSVCLoss,
    SubbandEnvelopeLoss,
    bigvsan_discriminator_loss,
    bigvsan_generator_loss,
    compute_10ms_log_rms,
    compute_band_log_energy,
    compute_f0_fundamental_loss,
    compute_five_band_log_energy,
    compute_sub_f0_noise_loss,
    discriminator_loss,
    feature_loss,
    five_band_log_energy_from_power,
    generator_loss,
    relative_feature_loss,
)
from hsvc.vc.model import HSVCConfig, HSVCGenerator
from hsvc.tensorboard_logger import HSVCTensorBoardLogger


def load_content_50hz(npz_data) -> np.ndarray:
    if "content_q" in npz_data.files:
        cq = npz_data["content_q"].astype(np.float32)
        sc = npz_data["content_scale"].astype(np.float32)[:, None]
        return cq * sc
    return npz_data["content_50hz"].astype(np.float32)


def linear_upsample_content(c50: np.ndarray, n_frames: int) -> np.ndarray:
    t = torch.from_numpy(c50).T.unsqueeze(0)
    return F.interpolate(t, size=n_frames, mode="linear", align_corners=False)[0].T.numpy()


def linear_upsample_content_slice(c50: np.ndarray, n_frames: int, start: int, end: int) -> np.ndarray:
    """Exact align_corners=False linear upsampling of 50 Hz content strictly over ``[start, end)``."""
    L = int(c50.shape[0])
    if L == 0 or end <= start:
        return np.zeros((max(0, end - start), c50.shape[1]), dtype=np.float32)
    if L == 1:
        return np.repeat(c50, end - start, axis=0).astype(np.float32)
    idx = (np.arange(start, end, dtype=np.float32) + 0.5) * (float(L) / float(n_frames)) - 0.5
    idx = np.clip(idx, 0.0, float(L - 1))
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, L - 1)
    w = (idx - i0)[:, None]
    return (c50[i0] * (1.0 - w) + c50[i1] * w).astype(np.float32)


class PretrainHSVCDataset(Dataset):
    def __init__(
        self,
        items: List[dict],
        feat_dir: str,
        fallback_feat_dir: str = "",
        sample_rate: int = 48000,
        hop_in: int = 480,
        crop_frames: int = 80,
        silence_aug_prob: float = 0.18,
        gain_aug_db: float = 4.0,
        highpass_hz: float = 0.0,
    ):
        self.items: List[Tuple[dict, str]] = []
        self.sample_rate = sample_rate
        self.hop_in = hop_in
        self.crop_frames = crop_frames
        self.silence_aug_prob = silence_aug_prob
        self.gain_aug_db = gain_aug_db
        self.highpass_hz = float(highpass_hz)
        self._hp_sos = (
            scipy_signal.butter(4, self.highpass_hz, btype="high", fs=sample_rate, output="sos")
            if self.highpass_hz > 0.0 and self.highpass_hz < 0.45 * sample_rate
            else None
        )
        for it in items:
            if it.get("quarantine_reason"):
                continue
            cid = it["id"]
            b = hashlib.md5(cid.encode("utf-8")).hexdigest()[:2]
            fp = os.path.join(feat_dir, b, f"{cid}.npz")
            if not os.path.exists(fp):
                fp = os.path.join(feat_dir, f"{cid}.npz")
            if not os.path.exists(fp) and fallback_feat_dir:
                fp = os.path.join(fallback_feat_dir, b, f"{cid}.npz")
                if not os.path.exists(fp):
                    fp = os.path.join(fallback_feat_dir, f"{cid}.npz")
            if os.path.exists(fp):
                self.items.append((it, fp))

    def __len__(self) -> int:
        return len(self.items)

    def _read_crop_audio(
        self, path: str, start_frame: int, num_frames: int, gain_db: float = 0.0
    ) -> np.ndarray:
        target_samples = num_frames * self.hop_in
        margin_frames = 5 if self._hp_sos is not None else 0
        read_start_f = max(0, start_frame - margin_frames)
        left_lead_f = start_frame - read_start_f
        read_frames = left_lead_f + num_frames + margin_frames
        read_samples = read_frames * self.hop_in

        with sf.SoundFile(path) as f:
            sr = f.samplerate
            if sr == self.sample_rate:
                s0 = read_start_f * self.hop_in
                if s0 < len(f):
                    f.seek(s0)
                    wav = f.read(read_samples, dtype="float32")
                else:
                    wav = np.zeros(0, dtype=np.float32)
            else:
                src_hop = sr / 100.0
                s0 = int(round(read_start_f * src_hop))
                n_src = int(round(read_frames * src_hop)) + 16
                if s0 < len(f):
                    f.seek(s0)
                    wav = f.read(n_src, dtype="float32")
                else:
                    wav = np.zeros(0, dtype=np.float32)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if wav.size > 0:
                    wav = soxr.resample(wav, sr, self.sample_rate, quality="HQ").astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if self._hp_sos is not None and wav.size >= 32:
            padlen = min(3 * (2 * len(self._hp_sos) + 1), max(0, wav.size - 1))
            if padlen >= 1:
                wav = scipy_signal.sosfiltfilt(self._hp_sos, wav, padlen=padlen).astype(np.float32)
        if left_lead_f > 0:
            wav = wav[left_lead_f * self.hop_in :]
        if len(wav) < target_samples:
            wav = np.pad(wav, (0, target_samples - len(wav)), mode="constant")
        wav = wav[:target_samples].astype(np.float32)
        if gain_db != 0.0:
            wav = np.clip(wav * float(10.0 ** (gain_db / 20.0)), -0.99, 0.99).astype(np.float32)
        return wav

    def __getitem__(self, idx: int):
        for attempt in range(5):
            try:
                return self._load_item(idx)
            except Exception:
                if attempt == 4:
                    raise
                idx = int(np.random.randint(0, len(self.items)))

    def _load_item(self, idx: int):
        it, fp = self.items[idx]
        with np.load(fp) as d:
            n_frames = int(d["n_frames"])
            c50 = load_content_50hz(d)
            f0_all = d["f0_100hz"].astype(np.float32)
            vuv_all = d["vuv_conf"].astype(np.float32)
            energy_all = d["energy_db"].astype(np.float32)
            hf_energy_all = d["hf_energy_db"].astype(np.float32)
        C = self.crop_frames
        item_gain_db = float(it.get("gain_db", 0.0))

        if n_frames >= C:
            start = np.random.randint(0, n_frames - C + 1)
            end = start + C
            wav = self._read_crop_audio(it["path"], start, C, gain_db=item_gain_db)
            content = linear_upsample_content_slice(c50, n_frames, start, end)
            f0 = f0_all[start:end]
            vuv_conf = vuv_all[start:end]
            energy_db = energy_all[start:end]
            hf_energy_db = hf_energy_all[start:end]
        else:
            wav = self._read_crop_audio(it["path"], 0, n_frames, gain_db=item_gain_db)
            content = linear_upsample_content_slice(c50, n_frames, 0, n_frames)
            f0 = f0_all[:n_frames]
            vuv_conf = vuv_all[:n_frames]
            energy_db = energy_all[:n_frames]
            hf_energy_db = hf_energy_all[:n_frames]
            pad = C - n_frames
            content = np.pad(content, ((0, pad), (0, 0)), mode="constant")
            f0 = np.pad(f0, (0, pad), mode="constant")
            vuv_conf = np.pad(vuv_conf, (0, pad), mode="constant")
            energy_db = np.pad(energy_db, (0, pad), mode="constant", constant_values=-100.0)
            hf_energy_db = np.pad(hf_energy_db, (0, pad), mode="constant", constant_values=-100.0)
            wav = np.pad(wav, (0, pad * self.hop_in), mode="constant")

        if self.gain_aug_db > 0.0:
            peak = float(np.max(np.abs(wav)))
            max_gain_db = min(self.gain_aug_db, 20.0 * np.log10(0.96 / max(peak, 1e-4)))
            g_db = float(np.random.uniform(-self.gain_aug_db, max(-self.gain_aug_db, max_gain_db)))
            lin_g = float(10.0 ** (g_db / 20.0))
            wav = (wav * lin_g).astype(np.float32)
            energy_db = np.clip(energy_db + g_db, -120.0, 0.0).astype(np.float32)
            hf_energy_db = np.clip(hf_energy_db + g_db, -120.0, 0.0).astype(np.float32)

        if np.random.rand() < self.silence_aug_prob and C >= 30:
            sil_len = np.random.randint(12, min(26, C - 4))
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
            fade_n = min(240, (sil_end - sil_start) * self.hop_in // 4)
            s_s, e_s = sil_start * self.hop_in, sil_end * self.hop_in
            wav[s_s:e_s] = 0.0
            if s_s >= fade_n:
                wav[s_s - fade_n : s_s] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            if e_s + fade_n <= len(wav):
                wav[e_s : e_s + fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)

        return (
            torch.from_numpy(content.copy()),
            torch.from_numpy(f0.copy()),
            torch.from_numpy(vuv_conf.copy()),
            torch.from_numpy(energy_db.copy()),
            torch.from_numpy(hf_energy_db.copy()),
            torch.from_numpy(wav.copy()).unsqueeze(0),
            int(it["sid"]),
        )


def compute_xlsr_sampling_weights(
    items: List[Tuple[dict, str]],
    sampling_alpha: float = 0.5,
    singing_ratio: float = 0.25,
) -> Tuple[List[float], Dict[str, float], Dict[str, int]]:
    """Compute hierarchical XLS-R temperature-sampled clip weights across languages and speech/singing modes."""

    def _infer_lang_and_mode(it: dict) -> Tuple[str, str]:
        lang = str(it.get("lang", "")).lower().strip()
        dom = str(it.get("domain", "speech_custom"))
        if not lang:
            sty = str(it.get("style", "")).lower()
            spk = str(it.get("speaker", "")).lower()
            if dom == "singing_multilingual":
                prefix = sty.split("_")[0]
                lang = {
                    "english": "en", "spanish": "es", "chinese": "zh", "japanese": "ja",
                    "korean": "ko", "french": "fr", "german": "de", "italian": "it", "russian": "ru",
                }.get(prefix, "en")
            elif dom == "singing_lyrical":
                lang = "zh"
            elif spk.startswith(("es_", "ru_", "ar_", "hi_", "ta_", "tr_", "vi_", "th_", "pt_")):
                lang = spk.split("_")[0]
            else:
                lang = "en"
        mode = "singing" if dom.lower().startswith("singing") else "speech"
        return lang, mode

    hours_by_ml: Dict[Tuple[str, str], float] = {}
    counts_by_mld: Dict[Tuple[str, str, str], int] = {}
    dom_counts: Dict[str, int] = {}
    item_meta: List[Tuple[str, str, str]] = []

    for it, _ in items:
        lang, mode = _infer_lang_and_mode(it)
        dom = str(it.get("domain", "speech_custom"))
        dur_h = float(it.get("duration", 4.0)) / 3600.0
        hours_by_ml[(mode, lang)] = hours_by_ml.get((mode, lang), 0.0) + dur_h
        counts_by_mld[(mode, lang, dom)] = counts_by_mld.get((mode, lang, dom), 0) + 1
        dom_counts[dom] = dom_counts.get(dom, 0) + 1
        item_meta.append((mode, lang, dom))

    has_speech = any(m == "speech" for (m, _) in hours_by_ml)
    has_singing = any(m == "singing" for (m, _) in hours_by_ml)
    if has_speech and has_singing:
        mode_share = {"speech": 1.0 - singing_ratio, "singing": singing_ratio}
    elif has_singing:
        mode_share = {"speech": 0.0, "singing": 1.0}
    else:
        mode_share = {"speech": 1.0, "singing": 0.0}

    lang_prob_by_ml: Dict[Tuple[str, str], float] = {}
    for mode in ("speech", "singing"):
        langs = {l: h for (m, l), h in hours_by_ml.items() if m == mode and h > 0.0}
        if not langs:
            continue
        raw_w = {l: (h ** sampling_alpha) for l, h in langs.items()}
        tot_w = sum(raw_w.values())
        for l, rw in raw_w.items():
            lang_prob_by_ml[(mode, l)] = mode_share[mode] * (rw / tot_w)

    en_speech_style_share = {
        "speech_ears_expressive": 0.36,
        "speech_vctk": 0.22,
        "speech_studio_hifi": 0.20,
        "speech_expressive": 0.16,
        "speech_uk_dialects": 0.06,
    }
    en_singing_style_share = {
        "singing_techniques": 0.45,
        "singing_multilingual": 0.55,
    }

    mld_prob: Dict[Tuple[str, str, str], float] = {}
    for mode, lang in lang_prob_by_ml:
        p_ml = lang_prob_by_ml[(mode, lang)]
        doms = [d for (m, l, d) in counts_by_mld if m == mode and l == lang]
        if mode == "speech" and lang == "en" and len(doms) > 1 and any(d in en_speech_style_share for d in doms):
            sub = {d: en_speech_style_share.get(d, 0.08) for d in doms}
            s_tot = sum(sub.values())
            for d, sw in sub.items():
                mld_prob[(mode, lang, d)] = p_ml * (sw / s_tot)
        elif mode == "singing" and lang == "en" and len(doms) > 1 and any(d in en_singing_style_share for d in doms):
            sub = {d: en_singing_style_share.get(d, 0.20) for d in doms}
            s_tot = sum(sub.values())
            for d, sw in sub.items():
                mld_prob[(mode, lang, d)] = p_ml * (sw / s_tot)
        else:
            tot_c = sum(counts_by_mld[(mode, lang, d)] for d in doms)
            for d in doms:
                mld_prob[(mode, lang, d)] = p_ml * (counts_by_mld[(mode, lang, d)] / max(tot_c, 1))

    weights = [
        (mld_prob[(m, l, d)] / max(counts_by_mld[(m, l, d)], 1))
        * max(0.35, float(it.get("quality_score", 1.0)))
        for (it, _), (m, l, d) in zip(items, item_meta)
    ]
    eff_lang_pct: Dict[str, float] = {}
    for (_, l), p in lang_prob_by_ml.items():
        eff_lang_pct[l] = eff_lang_pct.get(l, 0.0) + p * 100.0
    return weights, eff_lang_pct, dom_counts


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def warm_start_checkpoint(
    net_g: HSVCGenerator,
    net_d: torch.nn.Module,
    g_path: str,
    d_path: str = "",
    preserve_speakers: bool = False,
) -> None:
    """Load compatible pretrained backbone/decoder weights while cleanly initializing new or expanded tables."""
    ck = torch.load(g_path, map_location="cpu", weights_only=False)
    sd = ck.get("weight", ck.get("model", ck))
    cur = net_g.state_dict()
    loaded = 0
    skipped = []
    for k, v in sd.items():
        is_spk = ("global_emb" in k or "proto_values" in k or "spk_emb" in k)
        if k in cur and cur[k].shape == v.shape and (preserve_speakers or not is_spk):
            cur[k].copy_(v.to(dtype=cur[k].dtype))
            loaded += 1
        elif k in cur and ("global_emb.weight" in k or "proto_values.weight" in k) and cur[k].shape[1:] == v.shape[1:]:
            vf = v.to(device=cur[k].device, dtype=torch.float32)
            mean = vf.mean(dim=0, keepdim=True)
            std = vf.std(dim=0, keepdim=True).clamp_min(1e-3)
            init = mean + 0.15 * std * torch.randn_like(cur[k], dtype=torch.float32)
            if preserve_speakers:
                n_copy = min(cur[k].shape[0], vf.shape[0])
                init[:n_copy] = vf[:n_copy]
            cur[k].copy_(init.to(dtype=cur[k].dtype))
            skipped.append(f"{k}({'preserved+' if preserve_speakers else 'reinit:'}{tuple(cur[k].shape)})")
        else:
            skipped.append(k)
    net_g.load_state_dict(cur)
    print(f"[WarmStart] Loaded {loaded} generator tensors from {g_path} (reinit/skipped {len(skipped)})", flush=True)
    if d_path and os.path.exists(d_path):
        ck_d = torch.load(d_path, map_location="cpu", weights_only=False)
        sd_d = ck_d.get("model", ck_d.get("weight", ck_d))
        try:
            net_d.load_state_dict(sd_d, strict=True)
            print(f"[WarmStart] Loaded discriminator weights from {d_path}", flush=True)
        except RuntimeError:
            print(
                f"[WarmStart] Skipping incompatible discriminator {d_path} for {type(net_d).__name__}; initializing fresh.",
                flush=True,
            )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Pretrain an HSVC multi-speaker base model on any prepared manifest.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to manifest.json built by `hsvc prepare`.")
    parser.add_argument("--feat-dir", type=str, required=True, help="Directory with sharded .npz features.")
    parser.add_argument("--fallback-feat-dir", type=str, default="", help="Optional secondary feature lookup directory.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints and exported packages.")
    parser.add_argument("--export-prefix", type=str, default="hsvc_base_48k", help="Base filename for exported .pth packages.")
    parser.add_argument("--config", type=str, default="48000_base", help="Bundled config name (48000_base, 48000) or JSON path.")
    parser.add_argument("--steps", type=int, default=150000)
    parser.add_argument("--batch-size", type=int, default=None, help="Override config batch_size.")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--init-from", type=str, default="", help="Optional generator .pth or pretrained variant to warm-start from.")
    parser.add_argument("--init-disc", type=str, default="", help="Optional discriminator .pth or 'v3-disc' / 'v2-disc' to warm-start from.")
    parser.add_argument("--preserve-speakers", action="store_true", help="Keep matching speaker embeddings when warm-starting on the same corpus.")
    parser.add_argument("--resume", action="store_true", help="Resume from <out-dir>/latest_ckpt.pt.")
    parser.add_argument("--reset-scheduler", action="store_true", help="Start a fresh monotonic cosine LR schedule on resume (e.g. for Stage-2 continuation).")
    parser.add_argument("--lr-g", type=float, default=0.0, help="Optional override for generator learning rate (0 = config default).")
    parser.add_argument("--lr-d", type=float, default=0.0, help="Optional override for discriminator learning rate (0 = config default).")
    parser.add_argument("--encoder-lr-scale", type=float, default=0.0, help="LR multiplier for warm-started encoder/timbre weights when training HSVC-v4 (0 = config default).")
    parser.add_argument("--warmup-steps", type=int, default=-1, help="Linear LR warmup steps before cosine decay (-1 = config default).")
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--tb-log-every", type=int, default=50, help="TensorBoard scalar logging interval (steps).")
    parser.add_argument("--tb-media-every", type=int, default=2000, help="TensorBoard audio/spectrogram preview interval (steps).")
    parser.add_argument("--swap-every", type=int, default=2)
    parser.add_argument("--adv-warmup", type=int, default=-1, help="Override adversarial warmup steps (-1 = auto).")
    parser.add_argument("--swap-start", type=int, default=-1, help="Override cross-speaker swap start step (-1 = auto).")
    parser.add_argument("--swap-disc-weight", type=float, default=0.30, help="Weight of discriminator update on detached cross-speaker swaps y_swap (0 = disable).")
    parser.add_argument("--content-noise", type=float, default=0.05)
    parser.add_argument("--content-anchor-weight", type=float, default=6.0)
    parser.add_argument("--content-anchor-hinge", type=float, default=0.84)
    parser.add_argument("--content-anchor-embedder", type=str, default="", help="Optional separate speaker-invariant embedder for swap content anchoring (default: same as --embedder).")
    parser.add_argument("--swap-spk-scale", type=float, default=1.0, help="Multiplier on cross-speaker swap speaker CE & cosine losses (default: 1.0).")
    parser.add_argument("--grl-lambda", type=float, default=0.25)
    parser.add_argument("--embedder", type=str, default="contentvec")
    parser.add_argument("--sampling-alpha", type=float, default=0.5, help="XLS-R language temperature alpha (0.5 balanced, 1.0 proportional).")
    parser.add_argument("--singing-ratio", type=float, default=0.25, help="Global sampling share reserved for singing domains.")
    parser.add_argument("--highpass-hz", type=float, default=0.0, help="Optional on-the-fly zero-phase Butterworth high-pass cutoff in Hz (0 = auto from manifest).")
    parser.add_argument("--sub-f0-weight", type=float, default=1.5, help="Sub-fundamental noise penalty weight on voiced singing frames (f0 > 220 Hz).")
    parser.add_argument("--no-keep-milestones", action="store_true", help="Do not keep per-milestone <prefix>_<step>k.pth snapshots.")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile on the discriminator when Triton is available.")
    args = parser.parse_args(argv)

    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    with open(get_config_path(args.config), encoding="utf-8") as f:
        cfg_json = json.load(f)
    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)

    tcfg = cfg_json["train"]
    if args.batch_size is not None:
        tcfg["batch_size"] = int(args.batch_size)
    mcfg = HSVCConfig.from_dict(cfg_json["model"])
    mcfg.use_spec_res = False
    mcfg.embedder_model = str(args.embedder or mcfg.embedder_model or "contentvec").strip()
    mcfg.num_speakers = max(mcfg.num_speakers, int(manifest["num_speakers"]) + 64)

    torch.manual_seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])

    net_g = HSVCGenerator(mcfg).to(device)
    net_g._ft_hf_drop_prob = float(tcfg.get("pretrain_hf_drop_prob", 0.0))
    net_g._ft_src_mag_drop_prob = float(tcfg.get("pretrain_src_mag_drop_prob", 0.0))
    use_v4_disc = bool(tcfg.get("use_v4_disc", mcfg.use_v4_vocoder))
    net_d = (
        MultiDomainSANDiscriminator(sample_rate=mcfg.sample_rate).to(device)
        if use_v4_disc
        else DualDomainDiscriminator().to(device)
    )
    net_d_pair = net_d
    net_d_single = net_d.forward_single
    if args.compile and device == "cuda":
        if importlib.util.find_spec("triton") is not None:
            try:
                net_d_pair = torch.compile(net_d, mode="default")
                net_d_single = torch.compile(net_d.forward_single, mode="default")
                print("[HSVC-Pretrain] Enabled torch.compile on discriminator (Triton detected).", flush=True)
            except Exception as exc:
                print(f"[HSVC-Pretrain] torch.compile unavailable ({exc}); continuing in eager mode.", flush=True)
        else:
            print("[HSVC-Pretrain] Triton not installed; skipping --compile and running eager mode.", flush=True)
    ckpt_path = os.path.join(args.out_dir, "latest_ckpt.pt")
    resume_ck = (
        torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if (args.resume and os.path.exists(ckpt_path))
        else None
    )
    has_warm = False
    if (resume_ck is None) and args.init_from:
        g_init = resolve_model_path(args.init_from)
        d_init = resolve_model_path(args.init_disc) if args.init_disc else ""
        warm_start_checkpoint(net_g, net_d, g_init, d_init, preserve_speakers=bool(args.preserve_speakers))
        has_warm = True

    ema_g = copy.deepcopy(net_g).eval()
    for p in ema_g.parameters():
        p.requires_grad_(False)

    spk_adv = UtteranceSpeakerAdversary(mcfg.bottleneck_dim, mcfg.num_speakers).to(device)
    spk_critic = HardenedSpectralSpeakerCritic(mcfg.num_speakers, sr=mcfg.sample_rate).to(device)
    criterion = HSVCLoss(sr=mcfg.sample_rate, hop_in=mcfg.hop_in).to(device)
    env_loss_weight = float(tcfg.get("subband_env_weight", 1.0 if mcfg.use_v4_vocoder else 0.0))
    env_criterion = SubbandEnvelopeLoss(sample_rate=mcfg.sample_rate).to(device) if env_loss_weight > 0.0 else None
    phase_spec_weight = float(tcfg.get("phase_aligned_spec_weight", 200.0)) if mcfg.use_v4_vocoder else 0.0
    cycle_env_weight = float(tcfg.get("glottal_cycle_env_weight", 30.0)) if mcfg.use_v4_vocoder else 0.0
    harm_valley_weight = float(tcfg.get("harmonic_peak_valley_weight", 10.0 if mcfg.use_v4_vocoder else 0.0))
    phase_max_hz = float(tcfg.get("phase_aligned_max_hz", 6000.0))
    phase_spec_crit = (
        PhaseAlignedSpectralLoss(sample_rate=mcfg.sample_rate, hop_length=mcfg.hop_in, max_hz=phase_max_hz).to(device)
        if phase_spec_weight > 0.0
        else None
    )
    cycle_env_crit = (
        GlottalCycleEnvelopeLoss(sample_rate=mcfg.sample_rate, hop_length=mcfg.hop_in).to(device)
        if cycle_env_weight > 0.0
        else None
    )
    harm_valley_crit = (
        HarmonicPeakValleyLoss(sample_rate=mcfg.sample_rate, hop_length=mcfg.hop_in).to(device)
        if harm_valley_weight > 0.0
        else None
    )
    mel_w = float(tcfg.get("mel_weight", 28.0))
    stft_mag_w = float(tcfg.get("stft_mag_weight", 8.0))
    stft_sc_w = float(tcfg.get("stft_sc_weight", 4.0))
    delta_w = float(tcfg.get("delta_weight", 6.0))

    content_anchor = None
    cv_resampler = None
    if args.content_anchor_weight > 0.0:
        ca_name = str(args.content_anchor_embedder or args.embedder).strip()
        content_anchor = load_embedder(ca_name).to(device).eval()
        for p in content_anchor.parameters():
            p.requires_grad_(False)
        cv_resampler = torchaudio.transforms.Resample(mcfg.sample_rate, 16000).to(device)
        print(f"[HSVC-Pretrain] Content anchor: {ca_name} (w={args.content_anchor_weight}, hinge={args.content_anchor_hinge}) | swap_spk_scale={args.swap_spk_scale}", flush=True)

    params_g = sum(p.numel() for p in net_g.parameters()) / 1e6
    params_d = sum(p.numel() for p in net_d.parameters()) / 1e6
    print(f"[HSVC-Pretrain] Params G={params_g:.2f}M, D={params_d:.2f}M | Speakers={manifest['num_speakers']}", flush=True)

    eff_hp_hz = float(args.highpass_hz) if float(args.highpass_hz) > 0.0 else float(manifest.get("highpass_hz", 0.0))
    ds = PretrainHSVCDataset(
        manifest["train"],
        args.feat_dir,
        fallback_feat_dir=args.fallback_feat_dir,
        sample_rate=mcfg.sample_rate,
        hop_in=mcfg.hop_in,
        crop_frames=tcfg["crop_frames"],
        silence_aug_prob=tcfg["silence_aug_prob"],
        gain_aug_db=4.0,
        highpass_hz=eff_hp_hz,
    )
    if len(ds) == 0:
        raise RuntimeError(f"No matching .npz feature files found in {args.feat_dir} for manifest {args.manifest}")
    print(f"[HSVC-Pretrain] Cached training clips: {len(ds):,} (highpass_hz={eff_hp_hz:.1f}, sub_f0_w={args.sub_f0_weight:.2f})", flush=True)

    weights, eff_lang_pct, dom_counts = compute_xlsr_sampling_weights(
        ds.items,
        sampling_alpha=float(args.sampling_alpha),
        singing_ratio=float(args.singing_ratio),
    )
    print(
        f"[HSVC-Pretrain] XLS-R Sampling (alpha={args.sampling_alpha:.2f}, singing={args.singing_ratio * 100:.0f}%): "
        + ", ".join(f"{l}:{pct:.1f}%" for l, pct in sorted(eff_lang_pct.items(), key=lambda kv: -kv[1])),
        flush=True,
    )
    sampler = WeightedRandomSampler(weights, num_samples=max(500000, len(ds)), replacement=True)
    loader = DataLoader(
        ds,
        batch_size=tcfg["batch_size"],
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(4 if args.num_workers > 0 else None),
    )

    spk_f0_lists: Dict[int, List[float]] = {}
    seen_per_spk: Dict[int, int] = {}
    for it, fp in ds.items:
        s = int(it["sid"])
        if seen_per_spk.get(s, 0) >= 12:
            continue
        seen_per_spk[s] = seen_per_spk.get(s, 0) + 1
        with np.load(fp) as npz:
            f0_v = npz["f0_100hz"]
        v = f0_v[f0_v > 50.0]
        if len(v) > 5:
            spk_f0_lists.setdefault(s, []).append(float(np.median(v)))
    spk_med_f0 = torch.full((mcfg.num_speakers,), 180.0, device=device)
    for k, vals in spk_f0_lists.items():
        spk_med_f0[k] = float(np.median(vals))
    valid_sids_t = torch.tensor(sorted(spk_f0_lists.keys()) or [0], dtype=torch.long, device=device)
    print(f"[HSVC-Pretrain] Domains: {dom_counts} | Active F0 speakers: {len(valid_sids_t)}", flush=True)

    lr_g = float(args.lr_g) if float(args.lr_g) > 0.0 else float(tcfg["learning_rate"])
    lr_d = float(args.lr_d) if float(args.lr_d) > 0.0 else float(tcfg["disc_learning_rate"])
    enc_lr_scale = (
        float(args.encoder_lr_scale)
        if float(args.encoder_lr_scale) > 0.0
        else float(tcfg.get("encoder_lr_scale", 1.0))
    )
    warmup_steps = int(args.warmup_steps) if int(args.warmup_steps) >= 0 else int(tcfg.get("warmup_steps", 0))
    lr_final_ratio = float(tcfg.get("lr_final_ratio", 0.05))

    resume_has_two_groups = bool(
        resume_ck is not None and len(resume_ck.get("optim_g", {}).get("param_groups", [])) == 2
    )
    if mcfg.use_v4_vocoder and ((has_warm and enc_lr_scale < 1.0) or resume_has_two_groups):
        v4_dec_params = [
            p for n, p in net_g.named_parameters() if n.startswith(("fir_vocoder.", "v4_prosody_proj."))
        ]
        enc_params = [
            p for n, p in net_g.named_parameters() if not n.startswith(("fir_vocoder.", "v4_prosody_proj."))
        ]
        g_param_groups = [
            {"params": v4_dec_params + list(spk_adv.parameters()), "lr": lr_g},
            {"params": enc_params, "lr": lr_g * enc_lr_scale},
        ]
        print(
            f"[HSVC-Pretrain] Differential warm-start LR: v4_decoder={lr_g:.2e}, "
            f"v3_encoder={lr_g * enc_lr_scale:.2e} (scale={enc_lr_scale:.2f}), warmup={warmup_steps}",
            flush=True,
        )
    else:
        g_param_groups = [{"params": list(net_g.parameters()) + list(spk_adv.parameters()), "lr": lr_g}]

    use_fused = (device == "cuda") and torch.cuda.is_bf16_supported()
    optim_g = torch.optim.AdamW(
        g_param_groups,
        lr=lr_g,
        betas=tuple(tcfg["betas"]),
        weight_decay=tcfg["weight_decay"],
        fused=use_fused,
    )
    optim_d = torch.optim.AdamW(
        net_d.parameters(),
        lr=lr_d,
        betas=tuple(tcfg["betas"]),
        weight_decay=tcfg["weight_decay"],
        fused=use_fused,
    )
    optim_sc = torch.optim.AdamW(
        spk_critic.parameters(),
        lr=1e-3,
        betas=(0.9, 0.99),
        weight_decay=1e-4,
        fused=use_fused,
    )

    def _make_warmup_cosine(optimizer: torch.optim.Optimizer, total_steps: int, w_steps: int, min_ratio: float):
        w = max(0, min(int(w_steps), max(0, total_steps - 1)))
        def _lr_lambda(cur_step: int) -> float:
            if w > 0 and cur_step < w:
                return min_ratio + (1.0 - min_ratio) * (float(cur_step + 1) / float(w))
            prog = float(max(0, cur_step - w)) / float(max(1, total_steps - w))
            prog = min(1.0, prog)
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    sched_g = _make_warmup_cosine(optim_g, args.steps, warmup_steps, lr_final_ratio)
    sched_d = _make_warmup_cosine(optim_d, args.steps, warmup_steps // 2, lr_final_ratio)

    step = 0
    if resume_ck is not None:
        ck = resume_ck
        net_g.load_state_dict(ck["net_g"])
        ema_g.load_state_dict(ck["ema_g"])
        net_d.load_state_dict(ck["net_d"])
        spk_adv.load_state_dict(ck["spk_adv"])
        spk_critic.load_state_dict(ck["spk_critic"], strict=False)
        optim_g.load_state_dict(ck["optim_g"])
        optim_d.load_state_dict(ck["optim_d"])
        optim_sc.load_state_dict(ck["optim_sc"])
        for opt in (optim_g, optim_d, optim_sc):
            for pg in opt.param_groups:
                pg["fused"] = use_fused
        step = int(ck["step"])
        if args.reset_scheduler:
            remaining = max(1, args.steps - step)
            for idx_pg, pg in enumerate(optim_g.param_groups):
                base_lr = lr_g if idx_pg == 0 else lr_g * enc_lr_scale
                pg["lr"] = base_lr
                pg["initial_lr"] = base_lr
            for pg in optim_d.param_groups:
                pg["lr"] = lr_d
                pg["initial_lr"] = lr_d
            sched_g = _make_warmup_cosine(optim_g, remaining, min(warmup_steps // 2, remaining // 10), lr_final_ratio)
            sched_d = _make_warmup_cosine(optim_d, remaining, min(warmup_steps // 4, remaining // 10), lr_final_ratio)
            print(f"[HSVC-Pretrain] Resumed from step {step} with fresh cosine schedule (G={lr_g:.2e}, D={lr_d:.2e}, rem={remaining})!", flush=True)
        else:
            sched_g.load_state_dict(ck["sched_g"])
            sched_d.load_state_dict(ck["sched_d"])
            print(f"[HSVC-Pretrain] Resumed from step {step}!", flush=True)
        resume_ck = ck = None
        if int(spk_critic.centroid_init.sum().item()) < int(0.8 * len(valid_sids_t)):
            print("[HSVC-Pretrain] Warm-populating spk_critic centroids after resume...", flush=True)
            spk_critic.eval()
            with torch.no_grad():
                for wi, wbatch in enumerate(loader):
                    if wi >= 80:
                        break
                    _, _, _, e_w, _, wav_w, sid_w = [b.to(device, non_blocking=True) for b in wbatch]
                    _, emb_w = spk_critic(wav_w, (e_w > -55.0).float(), apply_specaug=False)
                    spk_critic.update_centroids(emb_w, sid_w, momentum=0.85)
            print(f"[HSVC-Pretrain] Populated {int(spk_critic.centroid_init.sum().item())}/{len(valid_sids_t)} speaker centroids.", flush=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net_g.train()
    net_d.train()
    spk_adv.train()

    disc_samples = tcfg["disc_frames"] * mcfg.hop_in
    adv_warmup = int(args.adv_warmup) if int(args.adv_warmup) >= 0 else (1500 if has_warm else tcfg["adv_warmup_steps"])
    swap_start = int(args.swap_start) if int(args.swap_start) >= 0 else (4000 if has_warm else tcfg["swap_start_steps"])
    can_swap = len(valid_sids_t) >= 2

    t_start = time.time()
    step_times: List[float] = []
    last_swap_acc = 0.0
    last_swap_csim = 0.0
    last_sc_acc = 0.0
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = (device == "cuda") and (amp_dtype == torch.float16)
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_scaler)

    tb = HSVCTensorBoardLogger(args.out_dir, sample_rate=mcfg.sample_rate, hop_in=mcfg.hop_in)
    lang_summary = ", ".join(f"{l}:{pct:.1f}%" for l, pct in sorted(eff_lang_pct.items(), key=lambda kv: -kv[1])[:8])
    tb.log_run_summary(
        {
            "Export Prefix": args.export_prefix,
            "Architecture": "HSVC Base Pretrain (Multi-Speaker)",
            "Sample Rate": f"{mcfg.sample_rate} Hz (use_spec_res={mcfg.use_spec_res})",
            "Parameters": f"G={params_g:.2f}M · D={params_d:.2f}M",
            "Dataset": f"{len(ds):,} clips · {manifest['num_speakers']} speakers",
            "Language Mix": lang_summary or "single",
            "Training": f"{args.steps:,} steps · batch_size={tcfg['batch_size']} · swap={'on' if can_swap else 'off'}",
            "Device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        },
        use_swap=can_swap,
    )

    preview_sample = None
    last_swap_tb: Dict[str, float] = {}

    try:
        while step < args.steps:
            for batch in loader:
                if step >= args.steps:
                    break
                ts = time.time()
                content, f0, vuv_conf, energy_db, hf_energy_db, wave, sid = [b.to(device, non_blocking=True) for b in batch]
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

                if step < 70000 or (step % 2 == 0):
                    spk_critic.requires_grad_(True)
                    spk_critic.train()
                    sc_logits_real, _ = spk_critic(wave, active_mask, apply_specaug=True)
                    loss_sc = F.cross_entropy(sc_logits_real, sid, label_smoothing=0.1)
                    optim_sc.zero_grad(set_to_none=True)
                    loss_sc.backward()
                    optim_sc.step()
                    if (step % 2 == 0) or (int(spk_critic.centroid_init.sum().item()) < int(0.95 * len(valid_sids_t))):
                        with torch.no_grad():
                            spk_critic.eval()
                            _, clean_emb = spk_critic(wave, active_mask, apply_specaug=False)
                            spk_critic.update_centroids(clean_emb, sid)
                    last_sc_acc = (sc_logits_real.argmax(-1) == sid).float().mean().item()
                    last_swap_tb["speaker_critic_acc"] = float(last_sc_acc)

                if args.content_noise > 0.0 and np.random.rand() < 0.35:
                    c_scale = 1.0 + args.content_noise * torch.randn(content.shape[0], 1, content.shape[-1], device=device)
                    content_g = content * c_scale + (0.5 * args.content_noise) * torch.randn_like(content)
                else:
                    content_g = content

                if mcfg.use_v4_vocoder:
                    aper_t, tens_t = compute_aperiodicity_tension_100hz(
                        wave[:, 0], mcfg.sample_rate, f0, f0.shape[1]
                    )
                else:
                    aper_t = tens_t = None

                v4_aux = None
                with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                    if mcfg.use_v4_vocoder:
                        y_hat, z_content, _, v4_aux = net_g(
                            content_g,
                            f0,
                            vuv_conf,
                            energy_db,
                            hf_energy_db,
                            sid,
                            aperiodicity=aper_t,
                            tension=tens_t,
                            target_wave=wave,
                            return_v4_aux=True,
                            return_bottleneck=True,
                            reduce_artifacts=False,
                        )
                    else:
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
                wave_d = wave[..., d_start : d_start + disc_samples]
                yhat_d = y_hat[..., d_start : d_start + disc_samples]

                adv_weight = min(1.0, max(0.0, (step - adv_warmup) / 1000.0))
                loss_d_val = 0.0
                grad_norm_d = None
                if step >= adv_warmup:
                    with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                        if use_v4_disc:
                            y_d_r, y_d_g, _, _ = net_d_pair(wave_d, yhat_d.detach(), san_training=True)
                            loss_d, _, _ = bigvsan_discriminator_loss(y_d_r, y_d_g)
                        else:
                            y_d_r, y_d_g, _, _ = net_d_pair(wave_d, yhat_d.detach())
                            loss_d, _, _ = discriminator_loss(y_d_r, y_d_g)
                    if torch.isfinite(loss_d):
                        optim_d.zero_grad(set_to_none=True)
                        scaler_d.scale(loss_d).backward()
                        scaler_d.unscale_(optim_d)
                        grad_norm_d = float(torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0))
                        if math.isfinite(grad_norm_d):
                            scaler_d.step(optim_d)
                            scaler_d.update()
                            if use_v4_disc:
                                net_d.normalize_san_weights()
                        else:
                            optim_d.zero_grad(set_to_none=True)
                            scaler_d.update()
                            print(f"[HSVC-Pretrain] WARNING: skipped non-finite D grad at step {step}", flush=True)
                        loss_d_val = float(loss_d.item())
                    else:
                        print(f"[HSVC-Pretrain] WARNING: skipped non-finite D loss at step {step}", flush=True)

                losses = criterion(wave, y_hat, energy_db=energy_db)
                loss_spec = (
                    mel_w * losses["mel"]
                    + stft_mag_w * losses["stft_mag"]
                    + stft_sc_w * losses["stft_sc"]
                    + delta_w * losses["delta"]
                    + 3.5 * losses["rms"]
                    + 35.0 * losses["silence"]
                )
                if env_criterion is not None and env_loss_weight > 0.0:
                    loss_env = env_criterion(y_hat, wave)
                    losses["envelope"] = loss_env
                    loss_spec = loss_spec + env_loss_weight * loss_env
                if v4_aux is not None:
                    if phase_spec_crit is not None and phase_spec_weight > 0.0:
                        loss_ps = phase_spec_crit(v4_aux["wav_harm"], wave, f0)
                        losses["phase_spec"] = loss_ps
                        loss_spec = loss_spec + phase_spec_weight * loss_ps
                    if cycle_env_crit is not None and cycle_env_weight > 0.0:
                        loss_ce = cycle_env_crit(y_hat, wave, v4_aux["aligned_turns"], f0)
                        losses["cycle_env"] = loss_ce
                        loss_spec = loss_spec + cycle_env_weight * loss_ce
                if harm_valley_crit is not None and harm_valley_weight > 0.0:
                    loss_hv = harm_valley_crit(y_hat, wave, f0)
                    losses["harm_valley"] = loss_hv
                    loss_spec = loss_spec + harm_valley_weight * loss_hv
                if float(args.sub_f0_weight) > 0.0 and step >= 5000:
                    sub_f0_w = float(args.sub_f0_weight) * min(1.0, (step - 5000) / 5000.0)
                    loss_spec = loss_spec + sub_f0_w * compute_sub_f0_noise_loss(
                        y_hat, wave, f0, energy_db, mcfg.sample_rate, mcfg.hop_in
                    )
                grl_ramp = min(1.0, step / 4000.0)
                grl_lam = args.grl_lambda * grl_ramp
                u_logits = spk_adv(z_content.float(), active_mask, lambd=grl_lam)
                loss_grl = F.cross_entropy(u_logits, sid)
                last_swap_tb["grl_loss"] = float(loss_grl.item())
                last_swap_tb["grl_lambda"] = float(grl_lam)

                spk_critic.requires_grad_(False)
                spk_critic.eval()
                sc_logits_r, sc_emb_r = spk_critic(y_hat, active_mask, apply_specaug=False)
                c_init_r = spk_critic.centroid_init[sid].float()
                cos_r = 1.0 - F.cosine_similarity(sc_emb_r, spk_critic.centroids[sid], dim=-1)
                loss_spk_cos_r = (cos_r * c_init_r).sum() / c_init_r.sum().clamp_min(1.0)
                loss_spk_r = 0.35 * F.cross_entropy(sc_logits_r, sid, label_smoothing=0.1) + 1.5 * loss_spk_cos_r

                loss_adv_val = 0.0
                feat_match_val = 0.0
                if adv_weight > 0.0:
                    net_d.requires_grad_(False)
                    with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                        with torch.no_grad():
                            _, fmap_r = net_d_single(wave_d, san_training=False, return_fmaps=True)
                        y_d_g, fmap_g = net_d_single(yhat_d, san_training=False, return_fmaps=True)
                    if use_v4_disc:
                        l_gen, _ = bigvsan_generator_loss(y_d_g)
                        l_fm = relative_feature_loss(fmap_r, fmap_g)
                        loss_g1 = loss_spec + 0.80 * loss_grl + 0.45 * loss_spk_r + adv_weight * (4.0 * l_gen + 3.0 * l_fm)
                    else:
                        l_gen, _ = generator_loss(y_d_g)
                        l_fm = feature_loss(fmap_r, fmap_g)
                        loss_g1 = loss_spec + 0.80 * loss_grl + 0.45 * loss_spk_r + adv_weight * (l_gen + 1.5 * l_fm)
                    loss_adv_val = float(l_gen.item())
                    feat_match_val = float(l_fm.item())
                    net_d.requires_grad_(True)
                else:
                    loss_g1 = loss_spec + 0.80 * loss_grl + 0.25 * loss_spk_r

                optim_g.zero_grad(set_to_none=True)
                scaler_g.scale(loss_g1).backward()

                if can_swap and step >= swap_start and (step % args.swap_every == 0):
                    rand_idx = torch.randint(0, len(valid_sids_t), (sid.shape[0],), device=device)
                    tgt_sid = valid_sids_t[rand_idx]
                    tgt_sid = torch.where(tgt_sid == sid, valid_sids_t[(rand_idx + 1) % len(valid_sids_t)], tgt_sid)
                    use_unshifted = ((step // max(1, args.swap_every)) % 2 == 0)
                    if use_unshifted:
                        ratio = torch.ones_like(sid, dtype=torch.float32)
                    else:
                        ratio = (spk_med_f0[tgt_sid] / spk_med_f0[sid].clamp_min(60.0)).clamp(0.65, 1.55)
                    f0_swap = f0 * ratio.unsqueeze(1)
                    swap_v4_aux = None
                    with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                        if mcfg.use_v4_vocoder:
                            y_swap, swap_v4_aux = net_g(
                                content_g,
                                f0_swap,
                                vuv_conf,
                                energy_db,
                                hf_energy_db,
                                tgt_sid,
                                aperiodicity=aper_t,
                                tension=tens_t,
                                reduce_artifacts=False,
                                return_v4_aux=True,
                            )
                        else:
                            y_swap = net_g(
                                content_g,
                                f0_swap,
                                vuv_conf,
                                energy_db,
                                hf_energy_db,
                                tgt_sid,
                                aperiodicity=aper_t,
                                tension=tens_t,
                                reduce_artifacts=False,
                            )
                    # Train discriminator on detached cross-speaker swaps so 48 kHz discriminators
                    # actively suppress periodic 4-10 kHz glottal-spike blind spots on y_swap.
                    if float(args.swap_disc_weight) > 0.0 and adv_weight > 0.0:
                        with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                            if use_v4_disc:
                                y_d_r2, y_d_s2, _, _ = net_d_pair(
                                    wave_d, y_swap[..., d_start : d_start + disc_samples].detach(), san_training=True
                                )
                                loss_d_sw, _, _ = bigvsan_discriminator_loss(y_d_r2, y_d_s2)
                            else:
                                y_d_r2, y_d_s2, _, _ = net_d_pair(wave_d, y_swap[..., d_start : d_start + disc_samples].detach())
                                loss_d_sw, _, _ = discriminator_loss(y_d_r2, y_d_s2)
                        optim_d.zero_grad(set_to_none=True)
                        scaler_d.scale(float(args.swap_disc_weight) * adv_weight * loss_d_sw).backward()
                        scaler_d.unscale_(optim_d)
                        torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0)
                        scaler_d.step(optim_d)
                        scaler_d.update()
                        if use_v4_disc:
                            net_d.normalize_san_weights()

                    sc_logits_s, sc_emb_s = spk_critic(y_swap, active_mask, apply_specaug=True)
                    loss_swap_ce = F.cross_entropy(sc_logits_s, tgt_sid, label_smoothing=0.1)
                    c_init_s = spk_critic.centroid_init[tgt_sid].float()
                    cos_s = 1.0 - F.cosine_similarity(sc_emb_s, spk_critic.centroids[tgt_sid], dim=-1)
                    loss_swap_cos = (cos_s * c_init_s).sum() / c_init_s.sum().clamp_min(1.0)
                    last_swap_acc = (sc_logits_s.argmax(-1) == tgt_sid).float().mean().item()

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

                    sil_mask = (energy_db < -62.0).float()
                    if sil_mask.sum() > 0:
                        ys_rms_lin = (y_swap[:, 0].float().unfold(1, mcfg.hop_in, mcfg.hop_in).pow(2).mean(dim=-1) + 1e-10).sqrt()
                        loss_swap_sil = (ys_rms_lin * sil_mask[:, : ys_rms_lin.shape[1]]).sum() / sil_mask[:, : ys_rms_lin.shape[1]].sum().clamp_min(1.0)
                    else:
                        loss_swap_sil = wave.new_tensor(0.0)

                    e_sub_s, e_low_s, e_mid_s, e_hi48_s, e_hf_s, pwr_s, freqs = compute_five_band_log_energy(
                        y_swap, sr=mcfg.sample_rate, frame_mask_bt=active_mask
                    )
                    with torch.no_grad():
                        e_sub_w, e_low_w, e_mid_w, e_hi48_w, e_hf_w, pwr_w, _ = compute_five_band_log_energy(
                            wave, sr=mcfg.sample_rate, frame_mask_bt=active_mask
                        )
                    hi48_tilt_s, hi48_tilt_w = e_hi48_s - e_mid_s, e_hi48_w - e_mid_w
                    hf_tilt_s, hf_tilt_w = e_hf_s - e_mid_s, e_hf_w - e_mid_w
                    loss_swap_hf = (
                        1.4 * F.relu(hi48_tilt_s - hi48_tilt_w - 2.0).mean()
                        + 1.0 * F.relu(e_hi48_s - e_hi48_w - 2.5).mean()
                        + 0.6 * F.relu(hi48_tilt_w - hi48_tilt_s - 4.0).mean()
                        + 1.2 * F.relu(hf_tilt_s - hf_tilt_w - 2.0).mean()
                        + 0.4 * F.relu(hf_tilt_w - hf_tilt_s - 6.0).mean()
                        + 0.8 * F.relu(e_hf_s - e_hf_w - 3.0).mean()
                    )
                    if use_unshifted:
                        loss_f0_fund = compute_f0_fundamental_loss(pwr_s, pwr_w, freqs, f0, energy_db, margin_db=3.0)
                        voiced_mask = ((f0 > 50.0) & (energy_db > -45.0)).float()
                        ev_sub_s, ev_low_s, _, _, _ = five_band_log_energy_from_power(
                            pwr_s, freqs, sr=mcfg.sample_rate, frame_mask_bt=voiced_mask
                        )
                        with torch.no_grad():
                            ev_sub_w, ev_low_w, _, _, _ = five_band_log_energy_from_power(
                                pwr_w, freqs, sr=mcfg.sample_rate, frame_mask_bt=voiced_mask
                            )
                        f0_has_sub = ((f0 > 50.0) & (f0 < 165.0) & (energy_db > -45.0)).float().mean(dim=1) > 0.12
                        f0_has_low = voiced_mask.mean(dim=1) > 0.15
                        loss_sub = (F.relu((ev_sub_w - ev_sub_s) - 5.0) * f0_has_sub.float()).sum() / f0_has_sub.float().sum().clamp_min(1.0)
                        loss_low = (F.relu((ev_low_w - ev_low_s) - 4.0) * f0_has_low.float()).sum() / f0_has_low.float().sum().clamp_min(1.0)
                        loss_swap_low = 1.0 * loss_sub + 0.6 * loss_low + 1.5 * loss_f0_fund
                        last_swap_tb["swap_sub_gap_db"] = float((ev_sub_s - ev_sub_w).mean().item())
                    else:
                        loss_swap_low = torch.tensor(0.0, device=device)

                    net_d.requires_grad_(False)
                    with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                        y_d_s, _ = net_d_single(
                            y_swap[..., d_start : d_start + disc_samples],
                            san_training=False,
                            return_fmaps=False,
                        )
                    loss_swap_adv = (
                        4.0 * bigvsan_generator_loss(y_d_s)[0]
                        if use_v4_disc
                        else generator_loss(y_d_s)[0]
                    )
                    net_d.requires_grad_(True)
                    swap_hnr_weight = float(tcfg.get("swap_hnr_weight", 10.0 if mcfg.use_v4_vocoder else 0.0))
                    loss_swap_hnr = (
                        harm_valley_crit.swap_contrast_loss(y_swap, wave, f0_swap, f0, margin=0.15)
                        if (harm_valley_crit is not None and swap_hnr_weight > 0.0)
                        else wave.new_tensor(0.0)
                    )
                    # Direct non-harmonic-to-harmonic ratio guard on voiced swaps:
                    # prevents speech target speakers from collapsing wav_harm and flooding
                    # Path B (wav_noise) + Path C (wav_res) on high-F0 singing conversions.
                    loss_swap_nhr = wave.new_tensor(0.0)
                    if mcfg.use_v4_vocoder and v4_aux is not None and swap_v4_aux is not None:
                        v_nhr = ((f0_swap > 140.0) & (f0 > 140.0) & (energy_db > -50.0)).float()
                        if v_nhr.sum() > 4.0:
                            hop_n = mcfg.hop_in
                            h_sw = swap_v4_aux["wav_harm"][:, 0].float().unfold(1, hop_n, hop_n)
                            n_sw = (y_swap[:, 0].float() - swap_v4_aux["wav_harm"][:, 0].float()).unfold(1, hop_n, hop_n)
                            with torch.no_grad():
                                h_rf = v4_aux["wav_harm"][:, 0].detach().float().unfold(1, hop_n, hop_n)
                                n_rf = (y_hat[:, 0].detach().float() - v4_aux["wav_harm"][:, 0].detach().float()).unfold(1, hop_n, hop_n)
                                t_m = min(v_nhr.shape[1], h_sw.shape[1], h_rf.shape[1])
                                vm = v_nhr[:, :t_m]
                                log_nhr_rf = 0.5 * (
                                    torch.log(n_rf[:, :t_m].square().mean(dim=-1) + 1e-10)
                                    - torch.log(h_rf[:, :t_m].square().mean(dim=-1) + 1e-10)
                                )
                            t_m = min(v_nhr.shape[1], h_sw.shape[1], h_rf.shape[1])
                            vm = v_nhr[:, :t_m]
                            log_nhr_sw = 0.5 * (
                                torch.log(n_sw[:, :t_m].square().mean(dim=-1) + 1e-10)
                                - torch.log(h_sw[:, :t_m].square().mean(dim=-1) + 1e-10)
                            )
                            # Allow +0.25 nepers (~2.2 dB) tolerance above source non-harmonic ratio
                            loss_swap_nhr = (F.relu(log_nhr_sw - log_nhr_rf - 0.25) * vm).sum() / vm.sum().clamp_min(1.0)
                    loss_swap_sub_f0 = (
                        compute_sub_f0_noise_loss(y_swap, wave, f0_swap, energy_db, mcfg.sample_rate, mcfg.hop_in)
                        if (use_unshifted and float(args.sub_f0_weight) > 0.0)
                        else wave.new_tensor(0.0)
                    )
                    swap_ramp = min(1.0, (step - swap_start) / 3000.0)
                    spk_sc = float(args.swap_spk_scale)
                    swap_loss = (
                        (0.70 * spk_sc) * loss_swap_ce
                        + (2.8 * spk_sc) * loss_swap_cos
                        + loss_swap_rms
                        + 25.0 * loss_swap_sil
                        + 1.5 * loss_swap_adv
                        + 1.8 * loss_swap_hf
                        + 1.2 * loss_swap_low
                        + swap_hnr_weight * loss_swap_hnr
                        + 4.0 * loss_swap_nhr
                        + float(args.sub_f0_weight) * loss_swap_sub_f0
                    )
                    if content_anchor is not None and ys_16k_all is not None:
                        n_ca = min(6, y_swap.shape[0])
                        with torch.amp.autocast(device, dtype=amp_dtype, enabled=(device == "cuda")):
                            cv_swap = content_anchor(ys_16k_all[:n_ca])["last_hidden_state"]
                            with torch.no_grad():
                                cv_ref = content_anchor(w_16k_all[:n_ca])["last_hidden_state"]
                        m_cv = F.interpolate(active_mask[:n_ca].unsqueeze(1), size=cv_swap.shape[1], mode="nearest")[:, 0]
                        cos_c = F.cosine_similarity(cv_swap.float(), cv_ref.float(), dim=-1)
                        loss_swap_content = (F.relu(args.content_anchor_hinge - cos_c) * m_cv).sum() / m_cv.sum().clamp_min(1.0)
                        last_swap_csim = float((cos_c * m_cv).sum().item() / m_cv.sum().clamp_min(1.0).item())
                        swap_loss = swap_loss + args.content_anchor_weight * loss_swap_content
                        last_swap_tb["swap_phonetic_cos"] = last_swap_csim
                    last_swap_tb["swap_target_acc"] = float(last_swap_acc)
                    last_swap_tb["swap_hf_gap_db"] = float((e_hf_s - e_hf_w).mean().item())
                    last_swap_tb["swap_rms_loss"] = float(loss_swap_rms.item())
                    last_swap_tb["swap_adv_loss"] = float(loss_swap_adv.item())
                    last_swap_tb["swap_hnr_loss"] = float(loss_swap_hnr.item())
                    last_swap_tb["swap_nhr_loss"] = float(loss_swap_nhr.item())
                    last_swap_tb["swap_sub_f0_loss"] = float(loss_swap_sub_f0.item())
                    scaler_g.scale(swap_ramp * swap_loss).backward()

                scaler_g.unscale_(optim_g)
                grad_norm_g = float(torch.nn.utils.clip_grad_norm_(net_g.parameters(), 10.0))
                if math.isfinite(grad_norm_g) and torch.isfinite(loss_g1):
                    scaler_g.step(optim_g)
                    scaler_g.update()
                    sched_g.step()
                    if step >= adv_warmup:
                        sched_d.step()
                    update_ema(ema_g, net_g, decay=min(tcfg["ema_decay"], (1.0 + step) / (20.0 + step)))
                else:
                    optim_g.zero_grad(set_to_none=True)
                    scaler_g.update()
                    print(f"[HSVC-Pretrain] WARNING: skipped non-finite G step at step {step}", flush=True)

                step += 1
                step_dt = time.time() - ts
                step_times.append(step_dt)

                if tb.enabled and (step == 1 or step % max(1, args.tb_log_every) == 0 or step == args.steps):
                    tb.log_step_scalars(
                        step=step,
                        losses=losses,
                        loss_g_total=float(loss_g1.item()),
                        loss_d=loss_d_val,
                        adv_gen=loss_adv_val,
                        feat_match=feat_match_val,
                        adv_weight=adv_weight,
                        optim_g=optim_g,
                        optim_d=optim_d,
                        grad_norm_g=grad_norm_g,
                        grad_norm_d=grad_norm_d,
                        step_ms=step_dt * 1000.0,
                        batch_audio_sec=float(wave.shape[0] * wave.shape[-1]) / float(mcfg.sample_rate),
                        wave_sample=wave[0],
                        yhat_sample=y_hat[0],
                        energy_sample=energy_db[0],
                        swap_metrics=last_swap_tb if can_swap else None,
                    )

                if tb.enabled and preview_sample is not None and (step == 1 or step % max(1, args.tb_media_every) == 0 or step == args.steps):
                    swap_sid_p = None
                    swap_ratio_p = 1.0
                    if can_swap and len(valid_sids_t) > 1:
                        src_s = int(preview_sample[6][0].item())
                        alt = [int(x) for x in valid_sids_t.tolist() if int(x) != src_s]
                        if alt:
                            tgt_s = alt[0]
                            swap_sid_p = torch.tensor([tgt_s], dtype=torch.long)
                            swap_ratio_p = float((spk_med_f0[tgt_s] / spk_med_f0[src_s].clamp_min(60.0)).clamp(0.65, 1.55).item())
                    tb.log_media_preview(step, ema_g, *preview_sample, swap_sid_1=swap_sid_p, swap_f0_ratio=swap_ratio_p)

                if step % args.log_every == 0 or step == args.steps:
                    vram_mb = (torch.cuda.max_memory_allocated() / (1024**2)) if device == "cuda" else 0.0
                    ms = 1000.0 * float(np.mean(step_times[-100:]))
                    eta_h = ((args.steps - step) * (ms / 1000.0)) / 3600.0
                    print(
                        f"[HSVC-Pretrain] step={step}/{args.steps} mel={losses['mel'].item():.3f} "
                        f"stft={losses['stft_mag'].item():.3f} sil={losses['silence'].item():.5f} "
                        f"sc={last_sc_acc:.2f} swap={last_swap_acc:.2f} csw={last_swap_csim:.3f} "
                        f"adv={loss_adv_val:.2f} d={loss_d_val:.2f} ms={ms:.1f} vram={vram_mb:.0f}MB ETA={eta_h:.1f}h",
                        flush=True,
                    )

                if step % args.save_every == 0 or step == args.steps:
                    export_meta = {"embedder_model": mcfg.embedder_model, "step": step}
                    ema_g.export_package(
                        os.path.join(args.out_dir, f"{args.export_prefix}.pth"),
                        speaker_map=manifest["speaker_to_id"],
                        metadata=export_meta,
                    )
                    if not args.no_keep_milestones:
                        tag = f"{step // 1000}k" if step % 1000 == 0 else str(step)
                        ema_g.export_package(
                            os.path.join(args.out_dir, f"{args.export_prefix}_{tag}.pth"),
                            speaker_map=manifest["speaker_to_id"],
                            metadata=export_meta,
                        )
                    ema_g.export_package(
                        os.path.join(args.out_dir, f"{args.export_prefix}_fp16.pth"),
                        speaker_map=manifest["speaker_to_id"],
                        fp16=True,
                        metadata=export_meta,
                    )
                    torch.save(
                        {"architecture": "hsvc_disc", "step": step, "model": net_d.state_dict()},
                        os.path.join(args.out_dir, f"{args.export_prefix}_d.pth"),
                    )
                    torch.save(
                        {
                            "step": step,
                            "net_g": net_g.state_dict(),
                            "ema_g": ema_g.state_dict(),
                            "net_d": net_d.state_dict(),
                            "spk_adv": spk_adv.state_dict(),
                            "spk_critic": spk_critic.state_dict(),
                            "optim_g": optim_g.state_dict(),
                            "optim_d": optim_d.state_dict(),
                            "optim_sc": optim_sc.state_dict(),
                            "sched_g": sched_g.state_dict(),
                            "sched_d": sched_d.state_dict(),
                        },
                        ckpt_path,
                    )
                    print(f"  [Saved milestone @ step {step}] -> {args.out_dir}", flush=True)
    finally:
        tb.close()

    print(f"[HSVC-Pretrain] COMPLETE ({args.steps} steps in {(time.time() - t_start) / 3600:.2f}h)!", flush=True)


if __name__ == "__main__":
    main()
