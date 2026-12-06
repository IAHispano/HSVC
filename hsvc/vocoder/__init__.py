"""Harmonic-Spectral Vocoder DSP core (closed-form excitation, linear FIR & spectral filtering, losses, discriminators).

Note: The standalone mel-to-waveform neural vocoder package lives in its own repository:
https://github.com/IAHispano/HSVocoder
"""

from hsvc.vocoder.aperiodicity import compute_aperiodicity_tension_100hz
from hsvc.vocoder.discriminators import (
    DualDomainDiscriminator,
    HardenedSpectralSpeakerCritic,
    MultiDomainSANDiscriminator,
    UtteranceSpeakerAdversary,
)
from hsvc.vocoder.glottal_losses import (
    GlottalCycleEnvelopeLoss,
    HarmonicPeakValleyLoss,
    PhaseAlignedSpectralLoss,
    align_fundamental_phase,
)
from hsvc.vocoder.linear_fir import LinearFIRVocoder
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
    generator_loss,
    relative_feature_loss,
)
from hsvc.vocoder.source import (
    BandlimitedSourceGenerator,
    bandlimited_pulse,
    clean_source_f0,
    upsample_source_f0,
)
from hsvc.vocoder.spectral import (
    FreqCoordSpectralBlock,
    NeuralTimbreBank,
    StreamingConvNeXtFiLMBlock,
    build_erb_interpolation_matrix,
    soft_headroom_limit,
)

__all__ = [
    "BandlimitedSourceGenerator",
    "DualDomainDiscriminator",
    "FreqCoordSpectralBlock",
    "GlottalCycleEnvelopeLoss",
    "HSVCLoss",
    "HardenedSpectralSpeakerCritic",
    "HarmonicPeakValleyLoss",
    "LinearFIRVocoder",
    "MultiDomainSANDiscriminator",
    "NeuralTimbreBank",
    "PhaseAlignedSpectralLoss",
    "StreamingConvNeXtFiLMBlock",
    "SubbandEnvelopeLoss",
    "UtteranceSpeakerAdversary",
    "align_fundamental_phase",
    "bandlimited_pulse",
    "bigvsan_discriminator_loss",
    "bigvsan_generator_loss",
    "build_erb_interpolation_matrix",
    "clean_source_f0",
    "compute_10ms_log_rms",
    "compute_aperiodicity_tension_100hz",
    "compute_band_log_energy",
    "compute_f0_fundamental_loss",
    "compute_five_band_log_energy",
    "compute_sub_f0_noise_loss",
    "discriminator_loss",
    "feature_loss",
    "generator_loss",
    "relative_feature_loss",
    "soft_headroom_limit",
    "upsample_source_f0",
]
