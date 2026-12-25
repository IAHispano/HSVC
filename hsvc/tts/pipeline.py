"""End-to-end Text -> HSVC-TTS -> HSVC 48 kHz synthesis pipeline (trained voices + one-shot)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from hsvc.hub import resolve_model_path
from hsvc.vc.model import HSVCGenerator
from hsvc.vc.speaker_encoder import HSVCReferenceEncoder
from hsvc.tts.catalog import (
    builtin_voice_pitch,
    default_tts_pitch,
    default_tts_speaker,
    paired_tts_decoder,
    resolve_tts_model_path,
)
from hsvc.tts.lora import inject_style_lora, load_style_lora_state
from hsvc.tts.model import HSVCTTS
from hsvc.tts.text import LANG_TO_ID, MultilingualTextFrontend


@torch.no_grad()
def pack_hsvc_targets(
    hsvc_model: torch.nn.Module,
    content_50hz: torch.Tensor,
    f0_100hz: torch.Tensor,
    vuv_100hz: torch.Tensor,
    energy_db_100hz: torch.Tensor,
    hf_energy_db_100hz: torch.Tensor,
    spk_median_f0: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """Pack HSVC controls into 50 Hz ``[T_50, 260]`` targets for ``HSVCTTS``."""
    device = next(hsvc_model.parameters()).device
    c50 = content_50hz.to(device=device, dtype=torch.float32)
    if c50.dim() == 2:
        c50 = c50.unsqueeze(0)
    T_50 = c50.shape[1]

    was_training = hsvc_model.training
    if was_training:
        hsvc_model.eval()
    z_50 = hsvc_model.encode_content(c50)[0].float()  # [T_50, 256]
    if was_training:
        hsvc_model.train()

    def _down50(x_100: torch.Tensor) -> torch.Tensor:
        t = x_100.to(device=device, dtype=torch.float32).view(1, 1, -1)
        return F.interpolate(t, size=T_50, mode="linear", align_corners=False)[0, 0]

    f0_100 = f0_100hz.to(device=device, dtype=torch.float32).view(-1)
    voiced_100 = f0_100 > 40.0
    if spk_median_f0 is None or spk_median_f0 <= 40.0:
        med_f0 = float(torch.median(f0_100[voiced_100]).item()) if voiced_100.any() else 180.0
    else:
        med_f0 = float(spk_median_f0)

    # Continuously interpolate log2(f0 / med_f0) across unvoiced gaps at 100 Hz BEFORE
    # downsampling to 50 Hz. Avoids octave-halving boundary artifacts and gives OT-CFM
    # a smooth continuous pitch trajectory while vuv_50 handles voicing on/off cleanly.
    if voiced_100.any():
        v_idx = torch.nonzero(voiced_100, as_tuple=False).view(-1).cpu().numpy()
        v_vals = torch.log2(f0_100[voiced_100].clamp_min(40.0) / max(med_f0, 40.0)).clamp(-2.0, 2.0).cpu().numpy()
        grid = np.arange(len(f0_100), dtype=np.float32)
        log_f0_cont = torch.from_numpy(np.interp(grid, v_idx.astype(np.float32), v_vals).astype(np.float32)).to(device)
        rel_log_f0 = _down50(log_f0_cont).clamp(-2.0, 2.0)
    else:
        rel_log_f0 = torch.zeros(T_50, device=device, dtype=torch.float32)

    vuv_50 = _down50(vuv_100hz).clamp(0.0, 1.0)
    e_50 = _down50(energy_db_100hz).clamp(-80.0, 0.0)
    hf_50 = _down50(hf_energy_db_100hz).clamp(-80.0, 0.0)
    e_norm = ((e_50 + 80.0) / 80.0).clamp(0.0, 1.0)
    hf_norm = ((hf_50 + 80.0) / 80.0).clamp(0.0, 1.0)

    prosody_50 = torch.stack([rel_log_f0, vuv_50, e_norm, hf_norm], dim=-1)
    return torch.cat([z_50, prosody_50], dim=-1), med_f0


def unpack_latents_to_100hz(
    latents: Dict[str, torch.Tensor],
    target_f0_hz: float = 180.0,
    pitch_shift_semitones: float = 0.0,
    vuv_threshold: float = 0.45,
    voiced_hf_trim_db: float = 1.5,
    unvoiced_hf_boost_db: float = 2.0,
    smooth_prosody: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upsample 50 Hz ``HSVCTTS`` latents to 100 Hz ``HSVCGenerator.decode_from_content`` inputs."""
    z_50 = latents["z_content_50hz"].float()
    rel_50 = latents["rel_log_f0_50hz"].float()
    vuv_50 = latents["vuv_50hz"].float()
    e_50 = latents["energy_db_50hz"].float()
    hf_50 = latents["hf_energy_db_50hz"].float()

    if smooth_prosody and z_50.shape[1] >= 3:
        # 2-pass Gaussian smoothing on 50 Hz pitch removes 50 Hz FM buzz from OT-CFM frame jitter
        w_f0 = torch.tensor([0.2, 0.6, 0.2], dtype=rel_50.dtype, device=rel_50.device).view(1, 1, 3)
        r = F.conv1d(F.pad(rel_50.unsqueeze(1), (1, 1), mode="replicate"), w_f0)
        rel_50 = F.conv1d(F.pad(r, (1, 1), mode="replicate"), w_f0).squeeze(1)
        # Median-3 filter on 50 Hz VUV eliminates 1-frame voicing chatter while keeping
        # z_content unblurred so fast 20 ms sibilant and plosive bursts stay crisp.
        vp = F.pad(vuv_50.unsqueeze(1), (1, 1), mode="replicate").squeeze(1)
        vuv_50 = torch.stack([vp[:, :-2], vp[:, 1:-1], vp[:, 2:]], dim=-1).median(dim=-1).values

    T_100 = z_50.shape[1] * 2
    z_100 = F.interpolate(z_50.transpose(1, 2), size=T_100, mode="linear", align_corners=False).transpose(1, 2)
    rel_100 = F.interpolate(rel_50.unsqueeze(1), size=T_100, mode="linear", align_corners=False).squeeze(1)
    vuv_100 = F.interpolate(vuv_50.unsqueeze(1), size=T_100, mode="linear", align_corners=False).squeeze(1).clamp(0.0, 1.0)
    e_100 = F.interpolate(e_50.unsqueeze(1), size=T_100, mode="linear", align_corners=False).squeeze(1).clamp(-100.0, 0.0)
    hf_100 = F.interpolate(hf_50.unsqueeze(1), size=T_100, mode="linear", align_corners=False).squeeze(1).clamp(-100.0, 0.0)

    base_f0 = float(target_f0_hz) * (2.0 ** (float(pitch_shift_semitones) / 12.0))
    f0_cont = (base_f0 * torch.pow(2.0, rel_100.clamp(-2.0, 2.0))).clamp(45.0, 1400.0)
    if voiced_hf_trim_db != 0.0:
        # Gently trim excess >3 kHz noise control on voiced frames without de-essing voiced fricatives
        voiced_w = ((vuv_100 - float(vuv_threshold)) / 0.35).clamp(0.0, 1.0)
        hf_100 = (hf_100 - voiced_w * float(voiced_hf_trim_db)).clamp(-100.0, 0.0)
    if unvoiced_hf_boost_db != 0.0:
        # Lift unvoiced consonant >3 kHz energy slightly to restore natural 48 kHz sibilant presence
        unv_w = (1.0 - vuv_100 / max(float(vuv_threshold), 1e-3)).clamp(0.0, 1.0)
        hf_100 = (hf_100 + unv_w * float(unvoiced_hf_boost_db)).clamp(-100.0, 0.0)
    voiced = (vuv_100 >= float(vuv_threshold)) & (e_100 > -62.0)
    f0_100 = torch.where(voiced, f0_cont, torch.zeros_like(f0_cont))
    return z_100, f0_100, vuv_100, e_100, hf_100


class HSVCTTSPipeline:
    """Unified multilingual Text -> 48 kHz Audio pipeline reusing any trained HSVC voice checkpoint.

    Supports three voice modes with zero retraining of the HSVC decoder:
      1. **Trained voice ID / fine-tuned model** (``speaker="exp_ex01"`` or ``speaker=0``)
      2. **Zero-shot one-shot** (``ref_audio="voice.wav"`` via ``HSVCReferenceEncoder`` + ``StylePromptEncoder``)
      3. **Rapid style LoRA** (``load_style_lora("speaker_style_lora.pth")``)
    """

    def __init__(
        self,
        tts_model: Optional[Union[HSVCTTS, str, Path]] = None,
        hsvc_checkpoint: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        target_sr: Optional[int] = None,
        use_phonemizer: Optional[bool] = None,
        ref_encoder_path: Optional[Union[str, Path]] = None,
        rmvpe_path: Optional[str] = None,
        embedder_name: str = "auto",
        cache_dir: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if isinstance(tts_model, HSVCTTS):
            self.tts = tts_model.to(self.device).eval()
        else:
            path = resolve_tts_model_path(tts_model, cache_dir)
            self.tts = HSVCTTS.from_package(path, device=self.device)

        metadata = self.tts.package_metadata
        self._decoder = paired_tts_decoder(metadata, hsvc_checkpoint)
        phonemizer_expected = metadata.get("phonemizer_active")
        if use_phonemizer is None:
            use_phonemizer = phonemizer_expected is not False
        self.frontend = MultilingualTextFrontend(use_phonemizer=use_phonemizer)
        if phonemizer_expected is True and not self.frontend.phonemizer_active:
            raise ValueError("This TTS package expects eSpeak IPA. Install the HSVC tts extra and enable the phonemizer.")
        if phonemizer_expected is False and self.frontend.phonemizer_active:
            raise ValueError("This TTS package expects UTF-8 byte encoding. Disable the phonemizer.")
        resolved_hsvc = resolve_model_path(str(self._decoder), cache_dir=cache_dir)
        self.hsvc_model, self.speaker_map = HSVCGenerator.from_package(
            resolved_hsvc, device=self.device, target_sr=target_sr
        )
        self.sample_rate = int(self.hsvc_model.config.sample_rate)
        self._builtin_pitch = builtin_voice_pitch(self._decoder)
        self._hsvc_ckpt = resolved_hsvc
        self._rmvpe_path = rmvpe_path
        resolved_emb = (
            str(getattr(self.hsvc_model.config, "embedder_model", "contentvec") or "contentvec")
            if (not embedder_name or str(embedder_name).strip().lower() == "auto")
            else str(embedder_name)
        )
        self._embedder_name = resolved_emb
        self._cache_dir = cache_dir
        self._feat_pipe = None
        self._ref_encoder: Optional[HSVCReferenceEncoder] = None

        if ref_encoder_path is not None:
            self._ref_encoder = HSVCReferenceEncoder.from_package(str(ref_encoder_path), device=self.device)

    def load_style_lora(self, lora_path: Union[str, Path], rank: int = 8, alpha: float = 16.0) -> None:
        """Attach and load a lightweight (<1 MB) per-speaker rhythm/intonation LoRA adapter."""
        state = torch.load(str(lora_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "rank" in state:
            rank = int(state["rank"])
            alpha = float(rank * 2.0)
        inject_style_lora(self.tts, rank=rank, alpha=alpha, dropout=0.0)
        sd = state.get("weight", state) if isinstance(state, dict) else state
        load_style_lora_state(self.tts, sd, strict=False)
        self.tts.to(self.device).eval()

    def resolve_speaker(self, speaker: Union[int, str]) -> int:
        if isinstance(speaker, int):
            sid = speaker
        elif speaker in self.speaker_map:
            sid = int(self.speaker_map[speaker])
        elif str(speaker).lstrip("-").isdigit():
            sid = int(speaker)
        else:
            raise ValueError(f"Unknown HSVC speaker '{speaker}'. Run with --list-speakers to see the available names.")
        if not 0 <= sid < self.hsvc_model.config.num_speakers:
            raise ValueError(f"Speaker ID {sid} is outside 0–{self.hsvc_model.config.num_speakers - 1}.")
        return sid

    def _get_feature_pipeline(self):
        if self._feat_pipe is None:
            from hsvc.vc.pipeline import HSVCPipeline

            self._feat_pipe = HSVCPipeline(
                self._hsvc_ckpt,
                device=self.device,
                rmvpe_path=self._rmvpe_path,
                embedder_name=self._embedder_name,
                cache_dir=self._cache_dir,
            )
        return self._feat_pipe

    @torch.inference_mode()
    def extract_reference_prompt(
        self, ref_audio: Union[str, Path, np.ndarray], ref_sr: Optional[int] = None
    ) -> Tuple[torch.Tensor, float, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Extract ``(ref_latents [1, T_50, 260], ref_median_f0_hz, optional ref_timbre)`` from 3-10 s audio."""
        if isinstance(ref_audio, (str, Path)):
            wav, sr = sf.read(str(ref_audio), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
        else:
            wav = np.asarray(ref_audio, dtype=np.float32).reshape(-1)
            sr = int(ref_sr or self.sample_rate)

        pipe = self._get_feature_pipeline()
        c_100, f0_100, vuv_100, e_100, hf_100 = pipe.extract_features(wav, sr)
        c_50 = torch.from_numpy(c_100[::2]).float()
        latents_50, med_f0 = pack_hsvc_targets(
            self.hsvc_model,
            c_50,
            torch.from_numpy(f0_100),
            torch.from_numpy(vuv_100),
            torch.from_numpy(e_100),
            torch.from_numpy(hf_100),
        )
        ref_timbre = None
        if self._ref_encoder is not None:
            ref_timbre = self._ref_encoder.encode_audio(wav, sr)
        return latents_50.unsqueeze(0).to(self.device), med_f0, ref_timbre

    @torch.inference_mode()
    def synthesize(
        self,
        text: str,
        lang: str = "en",
        speaker: Optional[Union[int, str]] = None,
        ref_audio: Optional[Union[str, Path, np.ndarray]] = None,
        ref_sr: Optional[int] = None,
        ref_latents: Optional[torch.Tensor] = None,
        ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        target_f0_hz: Optional[float] = None,
        pitch_shift: float = 0.0,
        n_steps: int = 12,
        cfg_scale: float = 2.0,
        length_scale: float = 1.0,
        temperature: float = 0.30,
        noise_scale: float = 0.85,
        voiced_hf_trim_db: float = 1.5,
        unvoiced_hf_boost_db: float = 2.0,
        reduce_artifacts: bool = True,
        sway_coef: float = 0.0,
        solver: str = "midpoint",
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """Synthesize 48 kHz (or adapted-rate) mono speech from text using any HSVC voice."""
        if not text.strip():
            raise ValueError("Provide text to synthesize.")
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1.")
        if not math.isfinite(length_scale) or length_scale <= 0:
            raise ValueError("length_scale must be positive and finite.")
        for name, value in (("cfg_scale", cfg_scale), ("temperature", temperature), ("noise_scale", noise_scale)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not math.isfinite(pitch_shift) or abs(pitch_shift) > 120:
            raise ValueError("pitch_shift must be between -120 and 120 semitones.")
        if not math.isfinite(voiced_hf_trim_db):
            raise ValueError("voiced_hf_trim_db must be finite.")
        if target_f0_hz is not None and (not math.isfinite(target_f0_hz) or target_f0_hz <= 0):
            raise ValueError("target_f0_hz must be positive and finite.")

        lang_code = lang.strip().lower().replace("_", "-").split("-", 1)[0]
        if lang_code not in LANG_TO_ID or LANG_TO_ID[lang_code] >= self.tts.config.num_languages:
            raise ValueError(f"Language '{lang}' is outside this TTS checkpoint's language table.")
        metadata = self.tts.package_metadata
        package_languages = metadata.get("languages")
        if package_languages and lang_code not in package_languages:
            raise ValueError(f"This TTS package supports {', '.join(package_languages)}. Got '{lang}'.")
        language_scale = float(metadata.get("length_scale_by_language", {}).get(lang_code, 1.0))
        effective_length_scale = length_scale * language_scale
        if not math.isfinite(effective_length_scale) or effective_length_scale <= 0:
            raise ValueError(f"Invalid duration scale for language '{lang_code}'.")
        num_speakers = int(self.hsvc_model.config.num_speakers)
        if speaker is None:
            speaker = default_tts_speaker(
                metadata, lang_code, self._decoder, self.speaker_map, num_speakers
            )
        med_f0 = None

        if seed is not None:
            torch.manual_seed(int(seed))
        if ref_latents is None and ref_audio is not None:
            ref_latents, med_f0, extracted_timbre = self.extract_reference_prompt(ref_audio, ref_sr=ref_sr)
            if ref_timbre is None:
                ref_timbre = extracted_timbre
        elif ref_latents is not None:
            ref_latents = ref_latents.to(self.device)
            if ref_latents.dim() == 2:
                ref_latents = ref_latents.unsqueeze(0)

        sid_int = self.resolve_speaker(speaker) if ref_timbre is None else 0
        if med_f0 is None:
            med_f0 = default_tts_pitch(
                metadata, lang_code, self.speaker_map, num_speakers,
                sid_int, self._builtin_pitch,
            )
        f0_base = float(target_f0_hz) if target_f0_hz is not None else med_f0
        toks, lang_id = self.frontend.encode(text, lang=lang)
        tokens_t = torch.tensor([toks], dtype=torch.long, device=self.device)
        lang_t = torch.tensor([lang_id], dtype=torch.long, device=self.device)

        latents = self.tts.synthesize_latents(
            tokens_t,
            lang_t,
            ref_latents=ref_latents,
            n_steps=n_steps,
            cfg_scale=cfg_scale,
            length_scale=effective_length_scale,
            temperature=temperature,
            sway_coef=sway_coef,
            solver=solver,
        )
        z_100, f0_100, vuv_100, e_100, hf_100 = unpack_latents_to_100hz(
            latents,
            target_f0_hz=f0_base,
            pitch_shift_semitones=pitch_shift,
            voiced_hf_trim_db=voiced_hf_trim_db,
            unvoiced_hf_boost_db=unvoiced_hf_boost_db,
        )

        sid_t = torch.tensor([sid_int], dtype=torch.long, device=self.device)
        audio, _ = self.hsvc_model.decode_from_content(
            z_100,
            f0_100,
            vuv_100,
            e_100,
            hf_100,
            sid_t,
            noise_scale=noise_scale,
            ref_timbre=ref_timbre,
            reduce_artifacts=reduce_artifacts,
        )
        wav_np = audio[0, 0].detach().cpu().float().numpy()
        meta = {
            "sample_rate": self.sample_rate,
            "duration_sec": len(wav_np) / float(self.sample_rate),
            "n_tokens": len(toks),
            "n_frames_50hz": int(latents["z_content_50hz"].shape[1]),
            "target_f0_hz": f0_base,
            "lang": lang,
            "one_shot_timbre": ref_timbre is not None,
        }
        return wav_np, self.sample_rate, meta
