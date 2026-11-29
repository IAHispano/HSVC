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
    discriminator_loss,
    feature_loss,
    generator_loss,
)
from hsvc.model import HSVCConfig, HSVCGenerator, is_hsvc_checkpoint
from hsvc.pipeline import HSVCPipeline
from hsvc.source import BandlimitedSourceGenerator, bandlimited_pulse
from hsvc.speaker_encoder import HSVCReferenceEncoder, HSVCReferenceEncoderConfig
from hsvc.spectral import (
    FreqCoordSpectralBlock,
    NeuralTimbreBank,
    StreamingConvNeXtFiLMBlock,
    build_erb_interpolation_matrix,
)
from hsvc.streaming import HSVCStreamer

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
    "NeuralTimbreBank",
    "StreamingConvNeXtFiLMBlock",
    "UtteranceSpeakerAdversary",
    "apply_soft_noise_gate",
    "bandlimited_pulse",
    "batch_convert_hsvc_checkpoint",
    "build_erb_interpolation_matrix",
    "cleanup_audio",
    "compute_10ms_log_rms",
    "compute_band_log_energy",
    "compute_energy_100hz_torch",
    "convert_hsvc_checkpoint",
    "discriminator_loss",
    "download_pretrained",
    "download_rmvpe",
    "feature_loss",
    "generator_loss",
    "get_cache_dir",
    "get_config_path",
    "inspect_checkpoint",
    "is_hsvc_checkpoint",
    "is_pretrained_variant",
    "load_embedder",
    "mel_filterbank",
    "mel_frequencies",
    "resolve_model_path",
]
