//! Configuration schemas for HSVCGenerator and HSVCReferenceEncoder.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HsvcConfig {
    pub sample_rate: i64,
    pub ref_sample_rate: i64,
    pub hop_in: i64,
    pub hop_dec: i64,
    pub win_dec: i64,
    pub n_fft_dec: i64,
    pub n_erb_bands: i64,
    pub erb_2d_bins: i64,
    pub num_speakers: i64,
    pub content_dim: i64,
    pub bottleneck_dim: i64,
    pub hidden_dim: i64,
    pub spk_dim: i64,
    pub num_protos: i64,
    pub n_enc_layers: usize,
    pub n_dec_1d_layers: usize,
    pub n_spec_2d_layers: usize,
    pub spec_2d_channels: i64,
    pub silence_thresh_db: f64,
    pub silence_slope_db: f64,
    pub nyquist_ratio: f64,
    pub use_spec_res: bool,
    pub use_soft_limiter: bool,
    pub spec_2d_causal_norm: bool,
    pub embedder_model: String,
}

impl Default for HsvcConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48000,
            ref_sample_rate: 48000,
            hop_in: 480,
            hop_dec: 240,
            win_dec: 960,
            n_fft_dec: 2048,
            n_erb_bands: 256,
            erb_2d_bins: 128,
            num_speakers: 256,
            content_dim: 768,
            bottleneck_dim: 256,
            hidden_dim: 384,
            spk_dim: 256,
            num_protos: 16,
            n_enc_layers: 8,
            n_dec_1d_layers: 4,
            n_spec_2d_layers: 4,
            spec_2d_channels: 64,
            silence_thresh_db: -64.0,
            silence_slope_db: 3.0,
            nyquist_ratio: 0.99,
            use_spec_res: false,
            use_soft_limiter: true,
            spec_2d_causal_norm: true,
            embedder_model: "spin-v2".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StftParams {
    pub sample_rate: i64,
    pub hop_in: i64,
    pub hop_dec: i64,
    pub win_dec: i64,
    pub n_fft_dec: i64,
}

impl HsvcConfig {
    /// Compute constant-Hz-spacing STFT parameters for any `target_sr` in `[16000, ref_sr]`.
    pub fn stft_params_for_sr(target_sr: i64, ref_sr: i64) -> Result<StftParams> {
        ensure!(
            target_sr >= 16000 && target_sr <= ref_sr,
            "HSVC target_sr must be in [16000, {ref_sr}] Hz (got {target_sr} Hz)"
        );
        let hop_in = (target_sr as f64 / 100.0).round() as i64;
        let hop_dec = (target_sr as f64 / 200.0).round() as i64;
        let win_dec = hop_dec * 4;
        let n_fft_dec = ((2048.0 * target_sr as f64 / ref_sr as f64 / 2.0).round() as i64) * 2;
        Ok(StftParams {
            sample_rate: target_sr,
            hop_in,
            hop_dec,
            win_dec,
            n_fft_dec,
        })
    }

    pub fn n_bins_dec(&self) -> i64 {
        self.n_fft_dec / 2 + 1
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HsvcReferenceEncoderConfig {
    pub sample_rate: i64,
    pub n_fft: i64,
    pub hop_length: i64,
    pub win_length: i64,
    pub n_mels: i64,
    pub fmin: f64,
    pub fmax: f64,
    pub channels: i64,
    pub spk_dim: i64,
    pub num_protos: i64,
    pub n_heads: i64,
}

impl Default for HsvcReferenceEncoderConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48000,
            n_fft: 1024,
            hop_length: 480,
            win_length: 960,
            n_mels: 80,
            fmin: 40.0,
            fmax: 12000.0,
            channels: 256,
            spk_dim: 256,
            num_protos: 16,
            n_heads: 4,
        }
    }
}
