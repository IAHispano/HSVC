"""End-to-end audio-to-audio inference, GPU tensor feature extraction, FAISS retrieval & streaming for HSVC."""

from __future__ import annotations

import glob
import os
from typing import List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from hsvc.audio import (
    apply_soft_noise_gate,
    clean_hsvc_controls,
    cleanup_audio,
    compute_broadband_noise_prob,
    compute_energy_100hz_torch,
    estimate_auto_pitch_shift,
    match_integrated_loudness,
)
from hsvc.hub import download_hspe, download_rmvpe, load_embedder, resolve_model_path
from hsvc.vc.adapt import adapt_reference_timbre
from hsvc.vc.index import EmbeddedFeatureIndex
from hsvc.vc.model import HSVCGenerator
from hsvc.vc.predictors.hspe import HSPEPredictor
from hsvc.vc.predictors.rmvpe import RMVPE0Predictor
from hsvc.vc.speaker_encoder import HSVCReferenceEncoder
from hsvc.vc.streaming import HSVCStreamer, StatefulHSVCStreamer

AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")


class HSVCPipeline:
    """Complete universal multi-sample-rate voice conversion pipeline for HSVC V5.

    Accepts either a local ``.pth`` checkpoint path or an official V5 pretrained variant
    name (``"v5"``, ``"v5-fp16"``) which is downloaded and cached automatically.
    RMVPE and SpIn v2 embedder weights are also downloaded automatically when omitted.
    """

    def __init__(
        self,
        model_path: str = "v5",
        device: Optional[str] = None,
        embedder_name: str = "auto",
        rmvpe_path: Optional[str] = None,
        index_path: Optional[str] = None,
        target_sr: Optional[int] = None,
        ref_encoder_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        f0_method: str = "hspe",
        hspe_path: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = cache_dir

        resolved_model = resolve_model_path(model_path, cache_dir=cache_dir)
        self.model_path = resolved_model
        self.model, self.speaker_map = HSVCGenerator.from_package(
            resolved_model, device=self.device, target_sr=target_sr
        )
        self.sr = self.model.config.sample_rate
        self.hop = self.model.config.hop_in
        self.streamer = HSVCStreamer(self.model, device=self.device)
        self.stateful_streamer: Optional[StatefulHSVCStreamer] = (
            StatefulHSVCStreamer(self.model, device=self.device)
            if getattr(self.model.config, "spec_2d_causal_norm", False)
            else None
        )
        self._cached_ref_f0_hz: Optional[float] = None
        self.f0_method = (f0_method or "hspe").strip().lower().replace("-", "_")
        self.rmvpe: Optional[RMVPE0Predictor] = None
        self.hspe: Optional[HSPEPredictor] = None

        if self.f0_method in ("hspe", "hspe_fast"):
            variant = "fast" if self.f0_method == "hspe_fast" else "offline"
            resolved_hspe = (
                hspe_path
                if (hspe_path and os.path.isfile(hspe_path))
                else download_hspe(variant=variant, cache_dir=cache_dir)
            )
            self.hspe = HSPEPredictor(resolved_hspe, device=self.device)
        elif self.f0_method == "rmvpe":
            resolved_rmvpe = (
                rmvpe_path
                if (rmvpe_path and os.path.isfile(rmvpe_path))
                else download_rmvpe(cache_dir=cache_dir)
            )
            self.rmvpe = RMVPE0Predictor(resolved_rmvpe, device=self.device)
        else:
            raise ValueError(
                f"Unsupported HSVCPipeline f0_method '{f0_method}'. Choose 'rmvpe', 'hspe', or 'hspe_fast'."
            )
        resolved_embedder = (
            str(getattr(self.model.config, "embedder_model", "spin-v2") or "spin-v2")
            if (not embedder_name or str(embedder_name).strip().lower() == "auto")
            else str(embedder_name)
        )
        self.embedder_name = resolved_embedder
        self.contentvec = load_embedder(resolved_embedder, cache_dir=cache_dir).to(self.device).eval()

        self.ref_encoder: Optional[HSVCReferenceEncoder] = None
        self._cached_ref_timbre: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if ref_encoder_path and os.path.isfile(ref_encoder_path):
            self.load_reference_encoder(ref_encoder_path)

        self.faiss_index = None
        self.faiss_feats = None
        self.embedded_index: Optional[EmbeddedFeatureIndex] = None
        embedded_raw = getattr(self.model, "_embedded_index_dict", None)
        if isinstance(embedded_raw, dict):
            try:
                self.embedded_index = EmbeddedFeatureIndex.from_dict(embedded_raw, device=self.device)
            except Exception:
                self.embedded_index = None
        if index_path and os.path.isfile(index_path):
            self.load_index(index_path)

    @property
    def has_index(self) -> bool:
        """True if either an external FAISS index or an embedded checkpoint index is available."""
        return (self.faiss_index is not None and self.faiss_feats is not None) or (
            self.embedded_index is not None
        )

    @classmethod
    def from_pretrained(
        cls,
        variant: str = "v5",
        device: Optional[str] = None,
        target_sr: Optional[int] = None,
        embedder_name: str = "auto",
        cache_dir: Optional[str] = None,
        f0_method: str = "hspe",
        hspe_path: Optional[str] = None,
    ) -> "HSVCPipeline":
        """Create an ``HSVCPipeline`` backed by an official pretrained HSVC checkpoint."""
        return cls(
            model_path=variant,
            device=device,
            embedder_name=embedder_name,
            target_sr=target_sr,
            cache_dir=cache_dir,
            f0_method=f0_method,
            hspe_path=hspe_path,
        )

    def load_reference_encoder(self, ref_encoder_path: str) -> None:
        """Load an optional one-shot ``HSVCReferenceEncoder`` sidecar checkpoint."""
        self.ref_encoder = HSVCReferenceEncoder.from_package(ref_encoder_path, device=self.device)

    @torch.inference_mode()
    def extract_reference_timbre(
        self, ref_audio: Union[str, Tuple[np.ndarray, int]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract one-shot ``(global_emb, proto_values)`` from a reference clip."""
        if self.ref_encoder is None:
            raise RuntimeError(
                "One-shot conversion requires a loaded HSVCReferenceEncoder (pass ref_encoder_path / --ref-encoder)."
            )
        if isinstance(ref_audio, str):
            wav, sr = sf.read(ref_audio, dtype="float32")
        else:
            wav, sr = ref_audio
        return self.ref_encoder.encode_audio(wav, sr)

    def set_oneshot_reference(
        self,
        ref_audio: Union[str, Tuple[np.ndarray, int]],
        inject_sid: Optional[int] = None,
        *,
        adapt_steps: int = 0,
        use_film_lora: bool = False,
        lora_rank: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cache one-shot reference timbre once for repeated offline or real-time streaming calls.

        When ``adapt_steps > 0`` (recommended: ``60``), runs fast test-time micro-adaptation on
        ``ref_audio`` (~6 s on GPU for 17 KB timbre-only mode, leaving the 21.8M generator frozen)
        to close the unseen-speaker verification gap. When ``inject_sid`` is given (e.g. ``0``),
        also writes ``(global_emb, proto_values)`` directly into ``self.model.timbre_bank``.
        """
        if isinstance(ref_audio, str):
            ref_wav, ref_sr = sf.read(ref_audio, dtype="float32")
        else:
            ref_wav, ref_sr = ref_audio
        if ref_wav.ndim > 1:
            ref_wav = ref_wav.mean(axis=1)
        ref_wav = ref_wav.astype(np.float32)

        timbre = self.extract_reference_timbre((ref_wav, ref_sr))
        ref_feats = self.extract_features(ref_wav, ref_sr, index_rate=0.0)
        voiced_f0 = ref_feats[1][ref_feats[1] > 40.0]
        self._cached_ref_f0_hz = float(np.median(voiced_f0)) if len(voiced_f0) >= 5 else None

        if int(adapt_steps) > 0:
            ref_wav_sr = (
                soxr.resample(ref_wav, ref_sr, self.sr, quality="HQ").astype(np.float32)
                if ref_sr != self.sr
                else ref_wav
            )
            timbre, adapted_model, _ = adapt_reference_timbre(
                self.model,
                ref_wav_sr,
                ref_feats,
                timbre,
                steps=int(adapt_steps),
                use_film_lora=bool(use_film_lora),
                lora_rank=int(lora_rank),
            )
            if adapted_model is not None:
                self.model = adapted_model
                self.streamer = HSVCStreamer(self.model, device=self.device)
                if getattr(self.model.config, "spec_2d_causal_norm", False):
                    self.stateful_streamer = StatefulHSVCStreamer(self.model, device=self.device)

        self._cached_ref_timbre = timbre
        if inject_sid is not None:
            self.model.inject_reference_timbre(timbre[0], timbre[1], sid=int(inject_sid))
        return timbre

    def clear_oneshot_reference(self) -> None:
        """Clear any cached one-shot reference timbre and median pitch."""
        self._cached_ref_timbre = None
        self._cached_ref_f0_hz = None

    @torch.inference_mode()
    def convert_oneshot(
        self,
        audio: np.ndarray,
        orig_sr: int,
        ref_audio: Optional[Union[str, Tuple[np.ndarray, int]]] = None,
        pitch_shift: float = 0.0,
        streaming: bool = False,
        chunk_frames: int = 8,
        noise_scale: float = 1.0,
        cleanup_mode: str = "off",
        cleanup_strength: float = 12.0,
        cleanup_stage: str = "input",
        noise_gate_db: float = -100.0,
        *,
        reduce_artifacts: Optional[bool] = None,
        auto_pitch: float = 0.0,
        broadband_noise_guard: bool = True,
        stateful_streaming: bool = True,
    ) -> np.ndarray:
        """One-shot voice-to-voice conversion (offline or real-time streaming) from a 3-30 s reference."""
        if ref_audio is None and self._cached_ref_timbre is None:
            raise ValueError("Provide ref_audio or call set_oneshot_reference(...) first.")
        return self.convert_array(
            audio,
            orig_sr,
            speaker_id="oneshot" if ref_audio is None else 0,
            pitch_shift=pitch_shift,
            noise_scale=noise_scale,
            streaming=streaming,
            chunk_frames=chunk_frames,
            ref_audio=ref_audio,
            cleanup_mode=cleanup_mode,
            cleanup_strength=cleanup_strength,
            cleanup_stage=cleanup_stage,
            noise_gate_db=noise_gate_db,
            reduce_artifacts=reduce_artifacts,
            auto_pitch=auto_pitch,
            broadband_noise_guard=broadband_noise_guard,
            stateful_streaming=stateful_streaming,
        )

    def convert_oneshot_file(
        self,
        input_path: str,
        output_path: str,
        ref_audio: Optional[str] = None,
        pitch_shift: float = 0.0,
        streaming: bool = False,
        chunk_frames: int = 8,
        noise_scale: float = 1.0,
        cleanup_mode: str = "off",
        cleanup_strength: float = 12.0,
        cleanup_stage: str = "input",
        noise_gate_db: float = -100.0,
        subtype: str = "PCM_16",
        *,
        reduce_artifacts: Optional[bool] = None,
        auto_pitch: float = 0.0,
        broadband_noise_guard: bool = True,
        stateful_streaming: bool = True,
    ) -> str:
        """Convert an audio file on disk using one-shot reference timbre (offline or streaming)."""
        wav, sr = sf.read(input_path, dtype="float32")
        out = self.convert_oneshot(
            wav,
            sr,
            ref_audio=ref_audio,
            pitch_shift=pitch_shift,
            streaming=streaming,
            chunk_frames=chunk_frames,
            noise_scale=noise_scale,
            cleanup_mode=cleanup_mode,
            cleanup_strength=cleanup_strength,
            cleanup_stage=cleanup_stage,
            noise_gate_db=noise_gate_db,
            reduce_artifacts=reduce_artifacts,
            auto_pitch=auto_pitch,
            broadband_noise_guard=broadband_noise_guard,
            stateful_streaming=stateful_streaming,
        )
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sf.write(output_path, out, self.sr, subtype=subtype)
        return output_path

    def load_index(self, index_path: str) -> None:
        """Load a FAISS ``.index`` file and cache its feature vectors for retrieval."""
        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "FAISS index retrieval requires faiss-cpu. Install with: pip install 'hsvc[faiss]'"
            ) from exc

        self.faiss_index = faiss.read_index(index_path)
        self.faiss_feats = self.faiss_index.reconstruct_n(0, self.faiss_index.ntotal)

    def list_speakers(self) -> List[Tuple[str, int]]:
        """Return ``(speaker_name, speaker_id)`` pairs sorted by ID."""
        return sorted(self.speaker_map.items(), key=lambda kv: kv[1])

    def resolve_speaker(self, speaker: Union[int, str]) -> int:
        """Resolve an integer speaker ID, numeric string, or speaker name in ``speaker_map``."""
        if isinstance(speaker, int):
            return speaker
        if speaker.isdigit():
            return int(speaker)
        if speaker in self.speaker_map:
            return int(self.speaker_map[speaker])
        preview = [k for k, _ in self.list_speakers()[:20]]
        raise KeyError(f"Unknown speaker '{speaker}'. Available ({len(self.speaker_map)}): {preview}...")

    def _apply_index_retrieval(
        self,
        c50: np.ndarray,
        index_rate: float,
        k: int = 8,
        *,
        f0_100: Optional[np.ndarray] = None,
        adaptive: bool = False,
        cos_lo: float = 0.72,
        cos_hi: float = 0.92,
        protect: float = 0.35,
        norm_preserve: bool = True,
    ) -> np.ndarray:
        """Blend 50/100 Hz content frames with top-k inverse-distance weighted neighbors.

        Uses an explicitly loaded external FAISS ``.index`` when present, otherwise falls back
        automatically to the pure-tensor ``EmbeddedFeatureIndex`` stored inside the ``.pth``
        checkpoint (zero FAISS dependency, GPU-native cosine + norm-preserving retrieval).

        When ``adaptive=True``, gates the blend ratio per frame by squared cosine similarity
        between the query and retrieved neighbor (plus voiced-frame protection when ``f0_100``
        is supplied) and preserves input feature norm so in-language vowels retrieve strongly
        while out-of-language phonemes and unvoiced consonants stay clean.
        """
        if index_rate <= 0.0:
            return c50
        if self.faiss_index is None or self.faiss_feats is None:
            if self.embedded_index is not None:
                return self.embedded_index.retrieve(
                    c50,
                    index_rate=index_rate,
                    k=k,
                    f0_100=f0_100,
                    adaptive=adaptive,
                    cos_lo=cos_lo,
                    cos_hi=cos_hi,
                    protect=protect,
                    norm_preserve=norm_preserve,
                )
            return c50
        k = min(k, self.faiss_index.ntotal)
        if k <= 0:
            return c50

        npy = np.ascontiguousarray(c50.astype(np.float32))
        score, ix = self.faiss_index.search(npy, k=k)
        # Sparse IVF cells can return padding for some or all neighbors.
        # Exclude those IDs from the lookup and preserve unmatched frames.
        valid = (ix >= 0) & (ix < len(self.faiss_feats)) & np.isfinite(score)
        weight = np.square(1.0 / np.maximum(np.where(valid, score, np.inf), 1e-6))
        total = weight.sum(axis=1, keepdims=True)
        weight /= np.where(total > 0, total, 1.0)
        retrieved = np.sum(self.faiss_feats[np.where(valid, ix, 0)] * weight[:, :, None], axis=1)

        if adaptive:
            q_mag = np.linalg.norm(npy, axis=1, keepdims=True)
            r_mag = np.linalg.norm(retrieved, axis=1, keepdims=True)
            q_norm = npy / np.maximum(q_mag, 1e-8)
            r_norm = retrieved / np.maximum(r_mag, 1e-8)
            cos_sim = np.sum(q_norm * r_norm, axis=1, keepdims=True)
            if norm_preserve:
                retrieved = retrieved * (q_mag / np.maximum(r_mag, 1e-8))
            gate = np.clip((cos_sim - float(cos_lo)) / max(float(cos_hi - cos_lo), 1e-5), 0.0, 1.0) ** 2
            if f0_100 is not None and len(f0_100) > 0:
                v100 = (np.asarray(f0_100, dtype=np.float32) > 1.0).astype(np.float32)
                v50 = np.interp(np.linspace(0, len(v100) - 1, len(npy)), np.arange(len(v100)), v100)[:, None]
                p_unv = float(max(0.0, min(1.0, protect)))
                voice_mult = p_unv + (1.0 - p_unv) * v50
            else:
                voice_mult = 1.0
            eff_rate = (float(index_rate) * gate * voice_mult).astype(np.float32)
        else:
            eff_rate = float(index_rate)

        result = (eff_rate * retrieved + (1.0 - eff_rate) * npy).astype(np.float32)
        np.copyto(result, npy, where=total == 0)
        return result

    @torch.inference_mode()
    def extract_features(
        self,
        audio: np.ndarray,
        orig_sr: int,
        index_rate: float = 0.0,
        *,
        adaptive_index: bool = True,
        tta2x: bool = False,
    ):
        """Extract aligned 100 Hz SpIn v2 / HuBERT, RMVPE F0/VUV confidence, and fullband/HF energy curves.

        When ``tta2x=True`` (offline mode), runs a second half-stride (160-sample / 10 ms) shifted
        embedder pass and interleaves the two 50 Hz streams into native 100 Hz content features.
        """
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        wav_sr = (
            soxr.resample(audio.astype(np.float32), orig_sr, self.sr, quality="HQ")
            if orig_sr != self.sr
            else audio.astype(np.float32)
        )
        n_frames = len(wav_sr) // self.hop
        if n_frames == 0:
            raise ValueError("Input audio is too short (<10 ms).")
        wav_sr = wav_sr[: n_frames * self.hop]
        wav_16k = soxr.resample(wav_sr, self.sr, 16000, quality="HQ").astype(np.float32)

        audio_t = torch.from_numpy(wav_16k).to(self.device).unsqueeze(0)
        if getattr(self, "hspe", None) is not None:
            f0, vuv_conf = self.hspe.infer_100hz(wav_16k, n_frames)
        else:
            assert self.rmvpe is not None
            mel = self.rmvpe.mel_extractor(audio_t, center=True)
            hidden = self.rmvpe.mel2hidden(mel).squeeze(0).cpu().numpy()
            vuv_conf = np.max(hidden, axis=1).astype(np.float32)
            f0 = self.rmvpe.decode(hidden, thred=0.03).astype(np.float32)

        def _fit(arr: np.ndarray) -> np.ndarray:
            if len(arr) >= n_frames:
                return arr[:n_frames]
            return np.pad(arr, (0, n_frames - len(arr)), mode="edge")

        f0 = _fit(f0)
        vuv_conf = _fit(vuv_conf)

        c50_raw = self.contentvec(audio_t)["last_hidden_state"][0].float().cpu().numpy()
        if tta2x:
            c50_shift = self.contentvec(F.pad(audio_t, (160, 160)))["last_hidden_state"][0].float().cpu().numpy()
            t_raw = len(c50_raw)
            t_sh = len(c50_shift)
            if t_raw > 0 and t_sh > 0:
                # Interleave half-stride (10 ms) shifted frames [shift[0], raw[0], shift[1], raw[1], ...]
                # into native 100 Hz resolution aligned with RMVPE center=True frames.
                t_pair = min(t_raw, t_sh)
                has_tail = t_sh > t_pair
                inter = np.empty((2 * t_pair + (1 if has_tail else 0), c50_raw.shape[1]), dtype=np.float32)
                inter[0 : 2 * t_pair : 2] = c50_shift[:t_pair]
                inter[1 : 2 * t_pair : 2] = c50_raw[:t_pair]
                if has_tail:
                    inter[-1] = c50_shift[t_pair]
                c_raw = inter
            else:
                c_raw = c50_raw
        else:
            c_raw = c50_raw

        c_use = c_raw
        if index_rate > 0.0 and self.has_index:
            c_use = self._apply_index_retrieval(
                c_raw, index_rate=index_rate, f0_100=f0, adaptive=adaptive_index
            )

        def _align_content(arr: np.ndarray) -> np.ndarray:
            if len(arr) == n_frames:
                return arr
            if tta2x and abs(len(arr) - n_frames) <= 2:
                if len(arr) > n_frames:
                    return arr[:n_frames]
                return np.pad(arr, ((0, n_frames - len(arr)), (0, 0)), mode="edge")
            arr_t = torch.from_numpy(arr).T.unsqueeze(0)
            return F.interpolate(arr_t, size=n_frames, mode="linear", align_corners=False)[0].T.numpy()

        content = _align_content(c_use)

        wav_sr_t = torch.from_numpy(wav_sr).to(self.device).unsqueeze(0)
        e_t, hf_t = compute_energy_100hz_torch(wav_sr_t, self.sr, n_frames)
        f0_t = torch.from_numpy(f0).to(self.device).unsqueeze(0)
        vuv_t = torch.from_numpy(vuv_conf).to(self.device).unsqueeze(0)
        f0_t, vuv_t, e_t, hf_t, voice_floor_db = clean_hsvc_controls(f0_t, vuv_t, e_t, hf_t)

        # Protect low-energy unvoiced frames (room noise / pauses) from retrieval consonant hallucinations
        if index_rate > 0.0 and self.has_index:
            content_raw = _align_content(c_raw)
            unv_keep = torch.sigmoid((e_t - (voice_floor_db + 6.0)) / 3.0)
            keep_mask = torch.where(f0_t > 1.0, torch.ones_like(unv_keep), unv_keep)[0].cpu().numpy()[:, None]
            content = (content * keep_mask + content_raw * (1.0 - keep_mask)).astype(np.float32)

        f0 = f0_t[0].cpu().numpy()
        vuv_conf = vuv_t[0].cpu().numpy()
        energy_db = e_t[0].cpu().numpy()
        hf_energy_db = hf_t[0].cpu().numpy()

        return content, f0, vuv_conf, energy_db, hf_energy_db

    @torch.inference_mode()
    def convert_array(
        self,
        audio: np.ndarray,
        orig_sr: int,
        speaker_id: Union[int, str] = 0,
        pitch_shift: float = 0.0,
        index_rate: float = 0.0,
        noise_scale: float = 1.0,
        streaming: bool = False,
        chunk_frames: int = 8,
        ref_audio: Optional[Union[str, Tuple[np.ndarray, int]]] = None,
        cleanup_mode: str = "off",
        cleanup_strength: float = 12.0,
        cleanup_stage: str = "input",
        noise_gate_db: float = -100.0,
        *,
        reduce_artifacts: Optional[bool] = None,
        adaptive_index: bool = True,
        auto_pitch: float = 0.0,
        broadband_noise_guard: bool = True,
        stateful_streaming: bool = True,
        tta2x: bool = False,
        match_loudness: bool = False,
        min_loudness_lufs: float = -18.0,
    ) -> np.ndarray:
        """Convert an in-memory waveform to the target speaker at ``self.sr``."""
        work_audio = audio
        if cleanup_mode != "off" and cleanup_stage in ("input", "both"):
            work_audio = cleanup_audio(
                work_audio, orig_sr, cleanup_mode, cleanup_strength, cache_dir=self.cache_dir
            )
        if float(noise_gate_db) > -95.0:
            work_audio = apply_soft_noise_gate(work_audio, orig_sr, threshold_db=float(noise_gate_db))

        ref_med_f0 = self._cached_ref_f0_hz
        if ref_audio is not None:
            ref_timbre = self.extract_reference_timbre(ref_audio)
            if float(auto_pitch) > 0.0:
                if isinstance(ref_audio, str):
                    rw, rsr = sf.read(ref_audio, dtype="float32")
                else:
                    rw, rsr = ref_audio
                rf = self.extract_features(rw, rsr, index_rate=0.0)[1]
                vf = rf[rf > 40.0]
                ref_med_f0 = float(np.median(vf)) if len(vf) >= 5 else None
        elif speaker_id == "oneshot" and self._cached_ref_timbre is not None:
            ref_timbre = self._cached_ref_timbre
        else:
            ref_timbre = None
        sid = 0 if ref_timbre is not None else self.resolve_speaker(speaker_id)

        content, f0, vuv_conf, energy_db, hf_energy_db = self.extract_features(
            work_audio,
            orig_sr,
            index_rate=index_rate,
            adaptive_index=adaptive_index,
            tta2x=(bool(tta2x) and not streaming),
        )

        eff_pitch = float(pitch_shift)
        if float(auto_pitch) > 0.0 and ref_med_f0 is not None:
            eff_pitch = eff_pitch + estimate_auto_pitch_shift(f0, ref_med_f0, strength=float(auto_pitch))
        if eff_pitch != 0.0:
            f0 = np.where(f0 > 1.0, f0 * (2.0 ** (eff_pitch / 12.0)), 0.0)

        bb_prob: Optional[np.ndarray] = None
        apply_ra = True if reduce_artifacts is None else bool(reduce_artifacts)
        if broadband_noise_guard and apply_ra:
            mono_work = work_audio.mean(axis=1) if work_audio.ndim > 1 else work_audio
            wav_sr_guard = (
                soxr.resample(mono_work.astype(np.float32), orig_sr, self.sr, quality="HQ")
                if orig_sr != self.sr
                else mono_work.astype(np.float32)
            )
            bb_prob = compute_broadband_noise_prob(
                wav_sr_guard, self.sr, len(f0), vuv_conf, energy_db, smooth_frames=5, causal=True
            )

        # Auto-chunk long waveforms (>20s) via phase-continuous chunks to prevent GPU OOM
        if streaming or len(f0) > 2000:
            eff_chunk = chunk_frames if streaming else 1000
            if streaming and stateful_streaming and self.stateful_streamer is not None:
                out = self.stateful_streamer.stream_full_features(
                    content,
                    f0,
                    vuv_conf,
                    energy_db,
                    hf_energy_db,
                    sid=sid,
                    chunk_frames=eff_chunk,
                    noise_scale=noise_scale,
                    ref_timbre=ref_timbre,
                    reduce_artifacts=reduce_artifacts,
                    broadband_noise_prob=bb_prob,
                )
            else:
                out = self.streamer.stream_full_features(
                    content,
                    f0,
                    vuv_conf,
                    energy_db,
                    hf_energy_db,
                    sid,
                    chunk_frames=eff_chunk,
                    noise_scale=noise_scale,
                    ref_timbre=ref_timbre,
                    reduce_artifacts=reduce_artifacts,
                )
        else:
            c_t = torch.from_numpy(content).unsqueeze(0).to(self.device)
            f0_t = torch.from_numpy(f0).unsqueeze(0).to(self.device)
            vc_t = torch.from_numpy(vuv_conf).unsqueeze(0).to(self.device)
            e_t = torch.from_numpy(energy_db).unsqueeze(0).to(self.device)
            hf_t = torch.from_numpy(hf_energy_db).unsqueeze(0).to(self.device)
            sid_t = torch.tensor([sid], dtype=torch.long, device=self.device)
            bb_t = (
                torch.from_numpy(bb_prob).unsqueeze(0).to(self.device)
                if bb_prob is not None
                else None
            )
            out = self.model(
                c_t, f0_t, vc_t, e_t, hf_t, sid_t,
                noise_scale=noise_scale,
                ref_timbre=ref_timbre,
                reduce_artifacts=reduce_artifacts,
                broadband_noise_prob=bb_t,
            )[0, 0].cpu().float().numpy()

        if cleanup_mode != "off" and cleanup_stage in ("output", "both"):
            out = cleanup_audio(
                out, self.sr, cleanup_mode, cleanup_strength, cache_dir=self.cache_dir
            )
        if match_loudness:
            ref_mono = work_audio.mean(axis=1) if work_audio.ndim > 1 else work_audio
            ref_sr_wav = (
                soxr.resample(ref_mono.astype(np.float32), orig_sr, self.sr, quality="HQ")
                if orig_sr != self.sr
                else ref_mono.astype(np.float32)
            )
            out = match_integrated_loudness(
                out, ref_sr_wav, self.sr, min_loudness_lufs=float(min_loudness_lufs)
            )
        return np.clip(out, -1.0, 1.0)

    def convert_file(
        self,
        input_path: str,
        output_path: str,
        speaker_id: Union[int, str] = 0,
        pitch_shift: float = 0.0,
        index_rate: float = 0.0,
        noise_scale: float = 1.0,
        streaming: bool = False,
        chunk_frames: int = 8,
        ref_audio: Optional[str] = None,
        cleanup_mode: str = "off",
        cleanup_strength: float = 12.0,
        cleanup_stage: str = "input",
        noise_gate_db: float = -100.0,
        subtype: str = "PCM_16",
        *,
        reduce_artifacts: Optional[bool] = None,
        adaptive_index: bool = True,
        auto_pitch: float = 0.0,
        broadband_noise_guard: bool = True,
        stateful_streaming: bool = True,
        tta2x: bool = False,
        match_loudness: bool = False,
        min_loudness_lufs: float = -18.0,
    ) -> str:
        """Convert an audio file on disk and write the converted waveform to ``output_path``."""
        wav, sr = sf.read(input_path, dtype="float32")
        out = self.convert_array(
            wav,
            sr,
            speaker_id=speaker_id,
            pitch_shift=pitch_shift,
            index_rate=index_rate,
            noise_scale=noise_scale,
            streaming=streaming,
            chunk_frames=chunk_frames,
            ref_audio=ref_audio,
            cleanup_mode=cleanup_mode,
            cleanup_strength=cleanup_strength,
            cleanup_stage=cleanup_stage,
            noise_gate_db=noise_gate_db,
            reduce_artifacts=reduce_artifacts,
            adaptive_index=adaptive_index,
            auto_pitch=auto_pitch,
            broadband_noise_guard=broadband_noise_guard,
            stateful_streaming=stateful_streaming,
            tta2x=tta2x,
            match_loudness=match_loudness,
            min_loudness_lufs=min_loudness_lufs,
        )
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sf.write(output_path, out, self.sr, subtype=subtype)
        return output_path

    def convert_directory(
        self,
        input_dir: str,
        output_dir: str,
        output_ext: str = ".wav",
        **convert_kwargs,
    ) -> List[str]:
        """Batch-convert every supported audio file in ``input_dir`` into ``output_dir``."""
        in_root = os.path.abspath(input_dir)
        out_root = os.path.abspath(output_dir)
        os.makedirs(out_root, exist_ok=True)
        files = sorted(
            p
            for p in glob.glob(os.path.join(in_root, "**", "*"), recursive=True)
            if os.path.isfile(p) and os.path.splitext(p)[1].lower() in AUDIO_EXTS
        )
        outputs: List[str] = []
        ext = output_ext if output_ext.startswith(".") else f".{output_ext}"
        for src in files:
            rel = os.path.relpath(src, in_root)
            stem = os.path.splitext(rel)[0]
            dst = os.path.join(out_root, f"{stem}{ext}")
            outputs.append(self.convert_file(src, dst, **convert_kwargs))
        return outputs
