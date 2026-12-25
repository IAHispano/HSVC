//! Standalone Rust engine for **HSVC** (Harmonic-Spectral Voice Conversion).
//!
//! Loads unmodified Python-trained HSVC V5 checkpoints (`.pth` FP32/FP16) and
//! `HSVCReferenceEncoder` sidecars directly via LibTorch (`tch`), with exact O(C)
//! bandlimited excitation, causal 2D spectral iSTFT filtering, continuous 16–48 kHz
//! multi-rate adaptation, and phase-continuous 80 ms causal streaming.

pub mod audio;
pub mod checkpoint;
pub mod config;
pub mod model;
pub mod source;
pub mod spectral;
pub mod streaming;

pub use audio::{clean_hsvc_controls, compute_energy_100hz, mel_filterbank, mel_frequencies};
pub use checkpoint::is_hsvc_checkpoint;
pub use config::{HsvcConfig, HsvcReferenceEncoderConfig, StftParams};
pub use model::{HsvcGenerator, HsvcReferenceEncoder};
pub use streaming::HsvcStreamer;
