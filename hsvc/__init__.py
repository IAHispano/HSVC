"""HSVC — Standalone 48 kHz Harmonic-Spectral Voice Conversion package."""

__version__ = "2.0.0"

from hsvc.audio import (
    apply_soft_noise_gate,
    cleanup_audio,
    compute_energy_100hz_torch,
    mel_filterbank,
    mel_frequencies,
)
from hsvc.convert import (
    batch_convert_hsvc_checkpoint,
    convert_hsvc_checkpoint,
    inspect_checkpoint,
)
from hsvc.discriminators import (
    DualDomainDiscriminator,
    HardenedSpectralSpeakerCritic,
    UtteranceSpeakerAdversary,
)
from hsvc.hub import (
    download_pretrained,
    download_rmvpe,
    download_swiftf0,
    get_cache_dir,
    get_config_path,
    is_pretrained_variant,
    load_embedder,
    resolve_model_path,
)
from hsvc.losses import (
    HSVCLoss,
    compute_10ms_log_rms,
    compute_band_log_energy,
    compute_f0_fundamental_loss,
    compute_five_band_log_energy,
    discriminator_loss,
    feature_loss,
    generator_loss,
)
from hsvc.model import HSVCConfig, HSVCGenerator, is_hsvc_checkpoint
from hsvc.pipeline import HSVCPipeline
from hsvc.prepare import (
    audit_clip_acoustics,
    calibrate_audio_active_rms,
    compute_clip_quality_score,
    fuse_hybrid_pitch,
    prepare_dataset_hsvc,
    slice_audio_hsvc,
    summarize_dataset_qa,
)
from hsvc.source import BandlimitedSourceGenerator, bandlimited_pulse
from hsvc.speaker_encoder import HSVCReferenceEncoder, HSVCReferenceEncoderConfig
from hsvc.spectral import (
    FreqCoordSpectralBlock,
    NeuralTimbreBank,
    StreamingConvNeXtFiLMBlock,
    build_erb_interpolation_matrix,
)
from hsvc.streaming import HSVCStreamer
from hsvc.tts import (
    HSTTS,
    HSTTSConfig,
    HSTTSPipeline,
    HSVCTTS,
    HSVCTTSConfig,
    HSVCTTSPipeline,
    MultilingualTextFrontend,
    inject_style_lora,
    load_tts_config,
)

__all__ = [
    "__version__",
    "BandlimitedSourceGenerator",
    "DualDomainDiscriminator",
    "FreqCoordSpectralBlock",
    "HardenedSpectralSpeakerCritic",
    "HSVCConfig",
    "HSVCGenerator",
    "HSVCLoss",
    "HSVCPipeline",
    "HSVCReferenceEncoder",
    "HSVCReferenceEncoderConfig",
    "HSVCStreamer",
    "HSTTS",
    "HSTTSConfig",
    "HSTTSPipeline",
    "HSVCTTS",
    "HSVCTTSConfig",
    "HSVCTTSPipeline",
    "MultilingualTextFrontend",
    "NeuralTimbreBank",
    "StreamingConvNeXtFiLMBlock",
    "UtteranceSpeakerAdversary",
    "apply_soft_noise_gate",
    "audit_clip_acoustics",
    "bandlimited_pulse",
    "batch_convert_hsvc_checkpoint",
    "build_erb_interpolation_matrix",
    "calibrate_audio_active_rms",
    "cleanup_audio",
    "compute_10ms_log_rms",
    "compute_band_log_energy",
    "compute_f0_fundamental_loss",
    "compute_five_band_log_energy",
    "compute_clip_quality_score",
    "compute_energy_100hz_torch",
    "convert_hsvc_checkpoint",
    "discriminator_loss",
    "download_pretrained",
    "download_rmvpe",
    "download_swiftf0",
    "feature_loss",
    "fuse_hybrid_pitch",
    "generator_loss",
    "get_cache_dir",
    "get_config_path",
    "inject_style_lora",
    "inspect_checkpoint",
    "is_hsvc_checkpoint",
    "is_pretrained_variant",
    "load_embedder",
    "load_tts_config",
    "mel_filterbank",
    "mel_frequencies",
    "prepare_dataset_hsvc",
    "resolve_model_path",
    "slice_audio_hsvc",
    "summarize_dataset_qa",
]
