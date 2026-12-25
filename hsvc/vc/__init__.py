"""HSVC Voice Conversion subpackage (offline + real-time + one-shot)."""

from hsvc.vc.adapt import LinearLoRA, adapt_reference_timbre
from hsvc.vc.convert import (
    batch_convert_hsvc_checkpoint,
    convert_hsvc_checkpoint,
    inspect_checkpoint,
)
from hsvc.vc.model import HSVCConfig, HSVCGenerator, is_hsvc_checkpoint
from hsvc.vc.pipeline import HSVCPipeline
from hsvc.vc.prepare import (
    audit_clip_acoustics,
    calibrate_audio_active_rms,
    compute_clip_quality_score,
    fuse_hybrid_pitch,
    prepare_dataset_hsvc,
    slice_audio_hsvc,
    summarize_dataset_qa,
)
from hsvc.vc.speaker_encoder import HSVCReferenceEncoder, HSVCReferenceEncoderConfig
from hsvc.vc.streaming import HSVCStreamer, StatefulHSVCStreamer

__all__ = [
    "HSVCConfig",
    "HSVCGenerator",
    "HSVCPipeline",
    "HSVCReferenceEncoder",
    "HSVCReferenceEncoderConfig",
    "HSVCStreamer",
    "LinearLoRA",
    "StatefulHSVCStreamer",
    "adapt_reference_timbre",
    "audit_clip_acoustics",
    "batch_convert_hsvc_checkpoint",
    "calibrate_audio_active_rms",
    "compute_clip_quality_score",
    "convert_hsvc_checkpoint",
    "fuse_hybrid_pitch",
    "inspect_checkpoint",
    "is_hsvc_checkpoint",
    "prepare_dataset_hsvc",
    "slice_audio_hsvc",
    "summarize_dataset_qa",
]
