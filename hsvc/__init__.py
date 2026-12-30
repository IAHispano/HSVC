"""HSVC — Unified Harmonic-Spectral Voice Conversion, Multilingual TTS, and Vocoder DSP package.

Subpackages:
    - ``hsvc.vc``: Voice conversion (offline + real-time + one-shot)
    - ``hsvc.tts``: Multilingual flow-matching TTS (``HSTTS``)
    - ``hsvc.vocoder``: Harmonic-spectral DSP core (excitation, spectral filters, losses, discriminators)
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from typing import Dict

__version__ = "5.2.5"

_LEGACY_MODULE_MAP: Dict[str, str] = {
    "hsvc.convert": "hsvc.vc.convert",
    "hsvc.model": "hsvc.vc.model",
    "hsvc.pipeline": "hsvc.vc.pipeline",
    "hsvc.predictors": "hsvc.vc.predictors",
    "hsvc.predictors.hspe": "hsvc.vc.predictors.hspe",
    "hsvc.predictors.rmvpe": "hsvc.vc.predictors.rmvpe",
    "hsvc.predictors.swiftf0": "hsvc.vc.predictors.swiftf0",
    "hsvc.prepare": "hsvc.vc.prepare",
    "hsvc.prepare_pretrain": "hsvc.vc.prepare_pretrain",
    "hsvc.pretrain": "hsvc.vc.pretrain",
    "hsvc.speaker_encoder": "hsvc.vc.speaker_encoder",
    "hsvc.streaming": "hsvc.vc.streaming",
    "hsvc.train": "hsvc.vc.train",
    "hsvc.discriminators": "hsvc.vocoder.discriminators",
    "hsvc.losses": "hsvc.vocoder.losses",
    "hsvc.source": "hsvc.vocoder.source",
    "hsvc.spectral": "hsvc.vocoder.spectral",
}


class _LegacyAliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str):
        self.target_name = target_name

    def create_module(self, spec):
        mod = importlib.import_module(self.target_name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module):
        return None


class _LegacySubmoduleFinder(importlib.abc.MetaPathFinder):
    """Transparently aliases legacy flat ``hsvc.<mod>`` imports to ``hsvc.{vc,vocoder}.<mod>``."""

    def find_spec(self, fullname, path, target=None):
        mapped = _LEGACY_MODULE_MAP.get(fullname)
        if mapped is None:
            return None
        is_pkg = fullname == "hsvc.predictors"
        return importlib.machinery.ModuleSpec(fullname, _LegacyAliasLoader(mapped), is_package=is_pkg)


if not any(isinstance(f, _LegacySubmoduleFinder) for f in sys.meta_path):
    sys.meta_path.append(_LegacySubmoduleFinder())

from hsvc.audio import (
    apply_soft_noise_gate,
    cleanup_audio,
    compute_broadband_noise_prob,
    compute_energy_100hz_torch,
    detect_clip_effective_bandwidth,
    detect_dataset_sample_rate,
    estimate_auto_pitch_shift,
    match_integrated_loudness,
    mel_filterbank,
    mel_frequencies,
    quantize_hsvc_sample_rate,
)
from hsvc.hub import (
    download_hspe,
    download_pretrained,
    download_rmvpe,
    download_swiftf0,
    download_tts_base,
    get_cache_dir,
    get_config_path,
    is_pretrained_variant,
    load_embedder,
    resolve_model_path,
)
from hsvc.runtime import (
    GPUEnvironment,
    TrainingRuntimeConfig,
    configure_training_runtime,
    detect_gpu_environment,
    is_amd_gpu,
)
from hsvc.tts import (
    HSTTS,
    HSTTSConfig,
    HSTTSPipeline,
    HSVCTTS,
    HSVCTTSConfig,
    HSVCTTSPipeline,
    MultilingualTextFrontend,
    default_tts_model_path,
    get_tts_options,
    inject_style_lora,
    load_tts_config,
)
from hsvc.vc import (
    EmbeddedFeatureIndex,
    HSVCConfig,
    HSVCGenerator,
    HSVCPipeline,
    HSVCReferenceEncoder,
    HSVCReferenceEncoderConfig,
    HSVCStreamer,
    LinearLoRA,
    StatefulHSVCStreamer,
    adapt_reference_timbre,
    audit_clip_acoustics,
    batch_convert_hsvc_checkpoint,
    build_kmeans_centroids,
    calibrate_audio_active_rms,
    compute_clip_quality_score,
    convert_hsvc_checkpoint,
    embed_index_into_checkpoint,
    extract_embedded_index,
    fuse_hybrid_pitch,
    inspect_checkpoint,
    inspect_embedded_index,
    is_hsvc_checkpoint,
    prepare_dataset_hsvc,
    slice_audio_hsvc,
    summarize_dataset_qa,
)
from hsvc.vocoder import (
    BandlimitedSourceGenerator,
    FreqCoordSpectralBlock,
    HardenedSpectralSpeakerCritic,
    HarmonicPeakValleyLoss,
    HSVCLoss,
    MultiDomainSANDiscriminator,
    NeuralTimbreBank,
    StreamingConvNeXtFiLMBlock,
    SubbandEnvelopeLoss,
    UtteranceSpeakerAdversary,
    bandlimited_pulse,
    bigvsan_discriminator_loss,
    bigvsan_generator_loss,
    build_erb_interpolation_matrix,
    compute_10ms_log_rms,
    compute_band_log_energy,
    compute_f0_fundamental_loss,
    compute_five_band_log_energy,
    discriminator_loss,
    feature_loss,
    generator_loss,
    lecam_discriminator_reg,
    relative_feature_loss,
)

__all__ = [
    "__version__",
    "BandlimitedSourceGenerator",
    "EmbeddedFeatureIndex",
    "FreqCoordSpectralBlock",
    "GPUEnvironment",
    "HardenedSpectralSpeakerCritic",
    "HarmonicPeakValleyLoss",
    "HSVCConfig",
    "HSVCGenerator",
    "HSVCLoss",
    "HSVCPipeline",
    "HSVCReferenceEncoder",
    "HSVCReferenceEncoderConfig",
    "HSVCStreamer",
    "LinearLoRA",
    "StatefulHSVCStreamer",
    "TrainingRuntimeConfig",
    "adapt_reference_timbre",
    "HSTTS",
    "HSTTSConfig",
    "HSTTSPipeline",
    "HSVCTTS",
    "HSVCTTSConfig",
    "HSVCTTSPipeline",
    "MultiDomainSANDiscriminator",
    "MultilingualTextFrontend",
    "NeuralTimbreBank",
    "StreamingConvNeXtFiLMBlock",
    "SubbandEnvelopeLoss",
    "UtteranceSpeakerAdversary",
    "apply_soft_noise_gate",
    "audit_clip_acoustics",
    "bandlimited_pulse",
    "batch_convert_hsvc_checkpoint",
    "bigvsan_discriminator_loss",
    "bigvsan_generator_loss",
    "build_erb_interpolation_matrix",
    "build_kmeans_centroids",
    "calibrate_audio_active_rms",
    "cleanup_audio",
    "compute_10ms_log_rms",
    "compute_band_log_energy",
    "compute_f0_fundamental_loss",
    "compute_five_band_log_energy",
    "compute_clip_quality_score",
    "compute_broadband_noise_prob",
    "compute_energy_100hz_torch",
    "configure_training_runtime",
    "convert_hsvc_checkpoint",
    "detect_gpu_environment",
    "discriminator_loss",
    "download_hspe",
    "download_pretrained",
    "download_rmvpe",
    "download_swiftf0",
    "embed_index_into_checkpoint",
    "estimate_auto_pitch_shift",
    "extract_embedded_index",
    "feature_loss",
    "fuse_hybrid_pitch",
    "generator_loss",
    "get_cache_dir",
    "get_config_path",
    "inject_style_lora",
    "inspect_checkpoint",
    "inspect_embedded_index",
    "is_amd_gpu",
    "is_hsvc_checkpoint",
    "is_pretrained_variant",
    "lecam_discriminator_reg",
    "load_embedder",
    "load_tts_config",
    "match_integrated_loudness",
    "default_tts_model_path",
    "download_tts_base",
    "get_tts_options",
    "mel_filterbank",
    "mel_frequencies",
    "prepare_dataset_hsvc",
    "relative_feature_loss",
    "resolve_model_path",
    "slice_audio_hsvc",
    "summarize_dataset_qa",
]
