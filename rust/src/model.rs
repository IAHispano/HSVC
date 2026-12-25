//! Core HSVCGenerator and HSVCReferenceEncoder models in native Rust (`tch` LibTorch).

use crate::audio::{mel_filterbank, mel_frequencies};
use crate::checkpoint;
use crate::config::{HsvcConfig, HsvcReferenceEncoderConfig};
use crate::source::BandlimitedSourceGenerator;
use crate::spectral::{
    AffineNorm, Conv1dLayer, Conv2dLayer, FreqCoordSpectralBlock, LinearLayer, NeuralTimbreBank,
    StreamingConvNeXtFiLMBlock, build_erb_interpolation_matrix, soft_headroom_limit,
    stabilize_harmonic_log_envelope, synthesis_artifact_gains, take_f32, taper_excess_upper_noise,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;
use tch::{Device, Kind, Tensor};

pub struct HsvcGenerator {
    pub config: HsvcConfig,
    pub speaker_map: BTreeMap<String, i64>,
    pub device: Device,
    n_bins_dec: i64,
    n_out_ch: i64,

    content_norm: AffineNorm,
    content_down_lin: LinearLayer,
    content_down_norm: AffineNorm,
    content_up: LinearLayer,

    prosody_lin0: LinearLayer,
    prosody_lin2: LinearLayer,
    in_norm: AffineNorm,

    pub timbre_bank: NeuralTimbreBank,
    enc_blocks: Vec<StreamingConvNeXtFiLMBlock>,
    dec_1d_blocks: Vec<StreamingConvNeXtFiLMBlock>,

    source_gen: BandlimitedSourceGenerator,
    stft_window: Tensor,
    w_erb: Tensor,
    w_minphase: Tensor,
    erb_out_hz: Tensor,
    freq_coords: Tensor,

    latent_to_2d: Conv1dLayer,
    src_to_2d: Conv2dLayer,
    spec_2d_blocks: Vec<FreqCoordSpectralBlock>,
    head_1d: Conv1dLayer,
    head_2d: Conv2dLayer,
}

impl HsvcGenerator {
    /// Load an HSVC `.pth` checkpoint package directly from disk (FP32 or FP16).
    pub fn from_package(
        path: impl AsRef<Path>,
        device: Device,
        target_sr: Option<i64>,
    ) -> Result<Self> {
        let mut ckpt = checkpoint::load(path.as_ref(), device)?;
        let arch = ckpt
            .meta
            .get("architecture")
            .and_then(Value::as_str)
            .unwrap_or("");
        ensure!(
            matches!(arch, "hsvc" | "harmonix"),
            "checkpoint '{}' is not an HSVC package (architecture={arch:?})",
            path.as_ref().display()
        );

        let cfg_val = ckpt
            .meta
            .get("config")
            .or_else(|| ckpt.meta.get("hsvc_config"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let mut config: HsvcConfig =
            serde_json::from_value(cfg_val).context("parsing HSVC config")?;
        if let Some(emb) = ckpt.meta.get("embedder_model").and_then(Value::as_str)
            && !emb.is_empty()
        {
            config.embedder_model = emb.to_string();
        }

        let mut speaker_map = BTreeMap::new();
        if let Some(obj) = ckpt.meta.get("speaker_map").and_then(Value::as_object) {
            for (k, v) in obj {
                if let Some(id) = v.as_i64() {
                    speaker_map.insert(k.clone(), id);
                }
            }
        }

        let w = &mut ckpt.weights;
        let c = &config;
        let n_bins_dec = c.n_bins_dec();

        let content_norm = AffineNorm::load(w, "content_norm", 1e-5, device)?;
        let content_down_lin = LinearLayer::load(w, "content_down.0", device)?;
        let content_down_norm = AffineNorm::load(w, "content_down.1", 1e-5, device)?;
        let content_up = LinearLayer::load(w, "content_up", device)?;

        let prosody_lin0 = LinearLayer::load(w, "prosody_proj.0", device)?;
        let prosody_lin2 = LinearLayer::load(w, "prosody_proj.2", device)?;
        let in_norm = AffineNorm::load(w, "in_norm", 1e-5, device)?;

        let timbre_bank =
            NeuralTimbreBank::load(w, "timbre_bank", c.spk_dim, c.num_protos, 4, device)?;

        let enc_cfg: Vec<(i64, i64)> = if c.n_enc_layers <= 6 {
            vec![(1, 1), (2, 1), (4, 0), (1, 0), (2, 0), (4, 0)][..c.n_enc_layers].to_vec()
        } else {
            let base = [
                (1, 1),
                (2, 1),
                (4, 0),
                (8, 0),
                (1, 0),
                (2, 0),
                (4, 0),
                (8, 0),
            ];
            (0..c.n_enc_layers).map(|i| base[i % 8]).collect()
        };
        let mut enc_blocks = Vec::with_capacity(c.n_enc_layers);
        for (i, (d, la)) in enc_cfg.into_iter().enumerate() {
            enc_blocks.push(StreamingConvNeXtFiLMBlock::load(
                w,
                &format!("enc_blocks.{i}"),
                c.hidden_dim,
                7,
                d,
                la,
                device,
            )?);
        }

        let dec_cfg = [(1i64, 1i64), (2, 0), (1, 0), (2, 0)];
        let mut dec_1d_blocks = Vec::with_capacity(c.n_dec_1d_layers);
        for (i, &(d, la)) in dec_cfg.iter().take(c.n_dec_1d_layers).enumerate() {
            dec_1d_blocks.push(StreamingConvNeXtFiLMBlock::load(
                w,
                &format!("dec_1d_blocks.{i}"),
                c.hidden_dim,
                5,
                d,
                la,
                device,
            )?);
        }

        let source_gen = BandlimitedSourceGenerator::new(
            c.sample_rate,
            c.hop_in,
            c.nyquist_ratio,
            c.ref_sample_rate,
            device,
        );
        let stft_window = Tensor::hann_window(c.win_dec, (Kind::Float, device));
        let ref_win = ((c.ref_sample_rate as f64 / 200.0).round() as i64) * 4;
        let (w_erb_ref, w_phase_ref) =
            build_erb_interpolation_matrix(c.n_erb_bands, 2048, ref_win, c.ref_sample_rate, device);
        let w_erb = w_erb_ref.narrow(1, 0, n_bins_dec).contiguous();
        let w_minphase = w_phase_ref.narrow(1, 0, n_bins_dec).contiguous();

        let erb_out_v: Vec<f32> =
            mel_frequencies(c.n_erb_bands as usize, 0.0, c.ref_sample_rate as f64 / 2.0)
                .into_iter()
                .map(|v| v as f32)
                .collect();
        let erb_out_hz = Tensor::from_slice(&erb_out_v).to_device(device);

        let nyq_ref = c.ref_sample_rate as f64 / 2.0;
        let erb_2d = mel_frequencies(c.erb_2d_bins as usize, 0.0, nyq_ref);
        let log_denom = (nyq_ref / 200.0).ln_1p();
        let mut fc_v = Vec::with_capacity((2 * c.erb_2d_bins) as usize);
        for &hz in &erb_2d {
            fc_v.push(((hz / nyq_ref) * 2.0 - 1.0) as f32);
        }
        for &hz in &erb_2d {
            fc_v.push((((hz / 200.0).ln_1p() / log_denom) * 2.0 - 1.0) as f32);
        }
        let freq_coords = Tensor::from_slice(&fc_v)
            .view([1, 2, c.erb_2d_bins, 1])
            .to_device(device);

        let latent_to_2d = Conv1dLayer::load(w, "latent_to_2d", device)?;
        let src_to_2d = Conv2dLayer::load(w, "src_to_2d", device)?;
        let mut spec_2d_blocks = Vec::with_capacity(c.n_spec_2d_layers);
        for i in 0..c.n_spec_2d_layers {
            spec_2d_blocks.push(FreqCoordSpectralBlock::load(
                w,
                &format!("spec_2d_blocks.{i}"),
                c.spec_2d_channels,
                7,
                3,
                if i == 0 { 1 } else { 0 },
                c.spec_2d_causal_norm,
                device,
            )?);
        }

        let head_1d = Conv1dLayer::load(w, "head_1d", device)?;
        let head_2d = Conv2dLayer::load(w, "head_2d", device)?;

        let mut model = Self {
            config,
            speaker_map,
            device,
            n_bins_dec,
            n_out_ch: 15,
            content_norm,
            content_down_lin,
            content_down_norm,
            content_up,
            prosody_lin0,
            prosody_lin2,
            in_norm,
            timbre_bank,
            enc_blocks,
            dec_1d_blocks,
            source_gen,
            stft_window,
            w_erb,
            w_minphase,
            erb_out_hz,
            freq_coords,
            latent_to_2d,
            src_to_2d,
            spec_2d_blocks,
            head_1d,
            head_2d,
        };
        if let Some(sr) = target_sr
            && sr != model.config.sample_rate
        {
            model.adapt_sample_rate(sr)?;
        }
        Ok(model)
    }

    /// Adapt DSP synthesis buffers in-place to any output rate in `[16000, ref_sample_rate]`.
    pub fn adapt_sample_rate(&mut self, target_sr: i64) -> Result<&mut Self> {
        if target_sr == self.config.sample_rate {
            return Ok(self);
        }
        let params = HsvcConfig::stft_params_for_sr(target_sr, self.config.ref_sample_rate)?;
        self.config.sample_rate = params.sample_rate;
        self.config.hop_in = params.hop_in;
        self.config.hop_dec = params.hop_dec;
        self.config.win_dec = params.win_dec;
        self.config.n_fft_dec = params.n_fft_dec;
        self.n_bins_dec = self.config.n_bins_dec();

        self.source_gen = BandlimitedSourceGenerator::new(
            self.config.sample_rate,
            self.config.hop_in,
            self.config.nyquist_ratio,
            self.config.ref_sample_rate,
            self.device,
        );
        self.stft_window = Tensor::hann_window(self.config.win_dec, (Kind::Float, self.device));
        let ref_win = ((self.config.ref_sample_rate as f64 / 200.0).round() as i64) * 4;
        let (w_erb_ref, w_phase_ref) = build_erb_interpolation_matrix(
            self.config.n_erb_bands,
            2048,
            ref_win,
            self.config.ref_sample_rate,
            self.device,
        );
        self.w_erb = w_erb_ref.narrow(1, 0, self.n_bins_dec).contiguous();
        self.w_minphase = w_phase_ref.narrow(1, 0, self.n_bins_dec).contiguous();
        Ok(self)
    }

    /// Write a one-shot `(global_emb, proto_values)` pair into speaker slot `sid` for zero-overhead streaming.
    pub fn inject_reference_timbre(
        &mut self,
        global_emb: &Tensor,
        proto_values: &Tensor,
        sid: i64,
    ) -> Result<()> {
        let _g = tch::no_grad_guard();
        ensure!(
            sid >= 0 && sid < self.config.num_speakers,
            "sid {sid} out of range 0..{}",
            self.config.num_speakers
        );
        let g = global_emb
            .reshape([-1])
            .to_device(self.device)
            .to_kind(Kind::Float);
        let p = proto_values
            .reshape([-1])
            .to_device(self.device)
            .to_kind(Kind::Float);
        self.timbre_bank.global_emb.get(sid).copy_(&g);
        self.timbre_bank.proto_values.get(sid).copy_(&p);
        Ok(())
    }

    pub fn resolve_speaker(&self, speaker: &str) -> Result<i64> {
        if let Some(&sid) = self.speaker_map.get(speaker) {
            return Ok(sid);
        }
        if let Ok(sid) = speaker.parse::<i64>()
            && sid >= 0
            && sid < self.config.num_speakers
        {
            return Ok(sid);
        }
        bail!("unknown HSVC speaker '{speaker}'")
    }

    fn compute_silence_gate(&self, energy_db: &Tensor) -> Tensor {
        ((energy_db - self.config.silence_thresh_db) / self.config.silence_slope_db).sigmoid()
    }

    fn build_prosody_features(
        &self,
        f0_100hz: &Tensor,
        vuv_conf: &Tensor,
        energy_db: &Tensor,
        hf_energy_db: &Tensor,
    ) -> (Tensor, Tensor) {
        let voiced = f0_100hz.gt(1.0).to_kind(Kind::Float);
        let log_f0 = ((f0_100hz.clamp_min(30.0).log2() - 200.0_f64.log2()) / 2.0) * &voiced;
        let t = log_f0.size()[1];
        let d_log_f0 = if t > 1 {
            (log_f0.narrow(1, 1, t - 1) - log_f0.narrow(1, 0, t - 1)).constant_pad_nd([1, 0])
                * &voiced
        } else {
            Tensor::zeros_like(&log_f0)
        };

        let mut cols: Vec<Tensor> = Vec::with_capacity(19);
        cols.push(log_f0.shallow_clone());
        cols.push(d_log_f0);
        cols.push(voiced.shallow_clone());
        cols.push(vuv_conf.clamp(0.0, 1.0));
        for k in 0..6 {
            let ang = &log_f0 * (2.0_f64.powi(k) * PI);
            cols.push(ang.sin() * &voiced);
            cols.push(ang.cos() * &voiced);
        }
        let energy_norm = ((energy_db + 80.0) / 80.0).clamp(0.0, 1.0);
        let d_energy = if t > 1 {
            (energy_norm.narrow(1, 1, t - 1) - energy_norm.narrow(1, 0, t - 1))
                .constant_pad_nd([1, 0])
        } else {
            Tensor::zeros_like(&energy_norm)
        };
        let g_sil = self.compute_silence_gate(energy_db);
        let unv_hf_cue =
            (1.0 - &voiced) * ((hf_energy_db - energy_db + 30.0) / 30.0).clamp(0.0, 1.0) * &g_sil;
        cols.push(energy_norm);
        cols.push(d_energy);
        cols.push(unv_hf_cue);
        let feats = Tensor::stack(&cols, -1);
        (feats, g_sil)
    }

    fn stft(&self, wav_flat: &Tensor) -> Tensor {
        let c = &self.config;
        crate::audio::stft_reflect_center(
            wav_flat,
            c.n_fft_dec,
            c.hop_dec,
            c.win_dec,
            &self.stft_window,
        )
    }

    fn istft(&self, spec: &Tensor, length: i64) -> Tensor {
        let c = &self.config;
        spec.istft(
            c.n_fft_dec,
            c.hop_dec,
            c.win_dec,
            Some(&self.stft_window),
            true,
            false,
            true,
            Some(length),
            false,
        )
    }

    fn shifted_harmonic_synthesis(&self, excitation: &Tensor, response: &Tensor) -> Tensor {
        let (batch, channels, samples) = excitation.size3().expect("expected [B, C, S]");
        let hop = self.config.hop_dec;
        let offset = hop / 2;
        let fraction = offset as f64 / hop as f64;
        let padded = excitation.reflection_pad1d([offset, 0]);
        let shifted = self.stft(&padded.reshape([batch * channels, -1])).reshape([
            batch,
            channels,
            self.n_bins_dec,
            -1,
        ]);

        let t_r = response.size()[3];
        let mag = response.abs();
        let ph = response.angle();
        let mag_r = mag.narrow(3, 1, t_r - 1);
        let mag_l = mag.narrow(3, 0, t_r - 1);
        let mag_between = &mag_r + (&mag_l - &mag_r) * fraction;
        let ph_r = ph.narrow(3, 1, t_r - 1);
        let ph_l = ph.narrow(3, 0, t_r - 1);
        let dph = ((&ph_l - &ph_r) + PI).remainder(2.0 * PI) - PI;
        let ph_between = &ph_r + dph * fraction;
        let between = Tensor::polar(&mag_between, &ph_between);

        let mut shifted_response = Tensor::cat(&[&response.narrow(3, 0, 1), &between], -1);
        if shifted.size()[3] > t_r {
            shifted_response =
                Tensor::cat(&[&shifted_response, &response.narrow(3, t_r - 1, 1)], -1);
        }
        let mixed = (shifted * shifted_response).sum_dim_intlist(1, false, None);
        let shifted_wave = self.istft(&mixed, samples + offset);
        shifted_wave.narrow(-1, offset, samples)
    }

    /// Encode 100 Hz SSL content features `[B, T, 768]` into the 256-d bottleneck.
    pub fn encode_content(&self, content_100hz: &Tensor) -> Tensor {
        let c_in = self.content_norm.layer_norm(content_100hz);
        let c_down = self.content_down_lin.forward(&c_in);
        self.content_down_norm.layer_norm(&c_down)
    }

    /// Decode bottleneck content + 100 Hz controls into `(audio [B, 1, S], end_turns [B, 1])`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_from_content(
        &self,
        z_content: &Tensor,
        f0_100hz: &Tensor,
        vuv_conf: &Tensor,
        energy_db: &Tensor,
        hf_energy_db: &Tensor,
        sid: &Tensor,
        init_turns: Option<&Tensor>,
        noise_scale: f64,
        ref_timbre: Option<(&Tensor, &Tensor)>,
        source_f0_sr: Option<&Tensor>,
        source_noise: Option<&Tensor>,
        reduce_artifacts: bool,
    ) -> (Tensor, Tensor) {
        let _g = tch::no_grad_guard();
        let c = &self.config;
        let (b, t, _) = z_content.size3().expect("expected [B, T, bottleneck]");
        let samples = t * c.hop_in;

        let (prosody, g_sil) =
            self.build_prosody_features(f0_100hz, vuv_conf, energy_db, hf_energy_db);
        let p_hid = self
            .prosody_lin2
            .forward(&self.prosody_lin0.forward(&prosody).silu());
        let base_feat = self
            .in_norm
            .layer_norm(&(self.content_up.forward(z_content) + p_hid));
        let (spk, local_timbre) = self.timbre_bank.forward(&base_feat, sid, ref_timbre);
        let mut h = (base_feat + local_timbre).transpose(1, 2);

        for blk in &self.enc_blocks {
            h = blk.forward(&h, &spk);
        }

        let t_stft = samples / c.hop_dec + 1;
        let mut h2 = h.upsample_linear1d([t_stft], false, None);
        for blk in &self.dec_1d_blocks {
            h2 = blk.forward(&h2, &spk);
        }

        let (harm_wav, noise_wav, end_turns) = self.source_gen.forward(
            f0_100hz,
            vuv_conf,
            &g_sil,
            init_turns,
            source_f0_sr,
            source_noise,
        );

        let harm_stft =
            self.stft(&harm_wav.reshape([b * 2, samples]))
                .view([b, 2, self.n_bins_dec, t_stft]);
        let noise_stft =
            self.stft(&noise_wav.reshape([b * 3, samples]))
                .view([b, 3, self.n_bins_dec, t_stft]);
        let src_mag = Tensor::cat(
            &[
                harm_stft.abs().clamp_min(1e-5).log(),
                noise_stft.narrow(1, 0, 1).abs().clamp_min(1e-5).log(),
            ],
            1,
        );
        let src_mag_ds = src_mag.upsample_bilinear2d([c.erb_2d_bins, t_stft], false, None, None);

        let coords = self.freq_coords.expand([b, -1, -1, t_stft], false);
        let mut f2d =
            self.latent_to_2d
                .forward(&h2, 1, 0, 1, 1)
                .view([b, -1, c.erb_2d_bins, t_stft]);
        f2d += self
            .src_to_2d
            .forward(&Tensor::cat(&[src_mag_ds, coords], 1), [1, 1], 1);
        for blk2d in &self.spec_2d_blocks {
            f2d = blk2d.forward(&f2d, &spk);
        }

        let out_1d =
            self.head_1d
                .forward(&h2, 1, 0, 1, 1)
                .view([b, self.n_out_ch, c.n_erb_bands, t_stft]);
        let out_2d = self.head_2d.forward(&f2d, [0, 0], 1).upsample_bilinear2d(
            [c.n_erb_bands, t_stft],
            false,
            None,
            None,
        );
        let params_erb = (out_1d + out_2d).to_kind(Kind::Float);

        let g_sil_stft =
            g_sil
                .unsqueeze(1)
                .to_kind(Kind::Float)
                .upsample_linear1d([t_stft], false, None);

        let mut h_log_erb = params_erb.narrow(1, 0, 2).clamp(-12.0, 4.5);
        if reduce_artifacts {
            h_log_erb =
                stabilize_harmonic_log_envelope(&h_log_erb, f0_100hz, &self.erb_out_hz, 7, 0.85);
        }
        let h_dph_erb = params_erb.narrow(1, 2, 2).tanh() * PI;
        let h_log_lin = Tensor::einsum("bcet,ef->bcft", &[&h_log_erb, &self.w_erb], None::<&[i64]>);
        let h_ph_lin =
            Tensor::einsum(
                "bcet,ef->bcft",
                &[&h_log_erb, &self.w_minphase],
                None::<&[i64]>,
            ) + Tensor::einsum("bcet,ef->bcft", &[&h_dph_erb, &self.w_erb], None::<&[i64]>);
        let h_filt = Tensor::polar(&h_log_lin.exp(), &h_ph_lin);
        let mut spec_harm = (&harm_stft * &h_filt).sum_dim_intlist(1, false, None);

        let n_params = params_erb
            .narrow(1, 4, 9)
            .view([b, 3, 3, c.n_erb_bands, t_stft]);
        let n_log_lin = Tensor::einsum(
            "bcet,ef->bcft",
            &[&n_params.select(2, 0).clamp(-12.0, 4.5), &self.w_erb],
            None::<&[i64]>,
        );
        let n_re = Tensor::einsum(
            "bcet,ef->bcft",
            &[&n_params.select(2, 1), &self.w_erb],
            None::<&[i64]>,
        );
        let n_im = Tensor::einsum(
            "bcet,ef->bcft",
            &[&n_params.select(2, 2), &self.w_erb],
            None::<&[i64]>,
        );
        let n_norm = (&n_re * &n_re + &n_im * &n_im + 1e-6).sqrt();
        let n_mag = n_log_lin.exp();
        let n_filt = Tensor::complex(&(&n_mag * (&n_re / &n_norm)), &(&n_mag * (&n_im / &n_norm)));
        let mut spec_noise = (&noise_stft * &n_filt).sum_dim_intlist(1, false, None) * noise_scale;

        let mut shifted_harmonic: Option<Tensor> = None;
        if reduce_artifacts {
            let frequency = Tensor::arange(self.n_bins_dec, (Kind::Float, self.device))
                .view([1, -1, 1])
                * (c.sample_rate as f64 / c.n_fft_dec as f64);
            let (harmonic_gain, noise_gain) = synthesis_artifact_gains(
                f0_100hz,
                vuv_conf,
                &frequency,
                t_stft,
                c.sample_rate as f64 / 2.0,
            );
            spec_harm = &spec_harm * &harmonic_gain;
            spec_noise =
                taper_excess_upper_noise(&(&spec_noise * &noise_gain), vuv_conf, &frequency);
            let shifted_resp = &h_filt * (&harmonic_gain * &g_sil_stft).unsqueeze(1);
            shifted_harmonic = Some(self.shifted_harmonic_synthesis(&harm_wav, &shifted_resp));
            spec_harm *= 0.5;
        }

        let spec_total = if c.use_spec_res {
            let res_re = Tensor::einsum(
                "bet,ef->bft",
                &[&(params_erb.select(1, 13).tanh() * 0.4), &self.w_erb],
                None::<&[i64]>,
            );
            let res_im = Tensor::einsum(
                "bet,ef->bft",
                &[&(params_erb.select(1, 14).tanh() * 0.4), &self.w_erb],
                None::<&[i64]>,
            );
            (spec_harm + spec_noise + Tensor::complex(&res_re, &res_im)) * &g_sil_stft
        } else {
            (spec_harm + spec_noise) * &g_sil_stft
        };

        let mut audio = self.istft(&spec_total, samples);
        if let Some(sh) = shifted_harmonic {
            audio += sh * 0.5;
        }
        let sil_sr = g_sil
            .unsqueeze(1)
            .to_kind(Kind::Float)
            .upsample_linear1d([samples], false, None)
            .squeeze_dim(1);
        let limited = if c.use_soft_limiter {
            soft_headroom_limit(&audio, 0.85, 0.995)
        } else {
            audio.tanh()
        };
        ((limited * sil_sr).unsqueeze(1), end_turns)
    }

    /// Full forward pass from 100 Hz SSL content + prosody controls to `(audio [B, 1, S], end_turns [B, 1])`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        content_100hz: &Tensor,
        f0_100hz: &Tensor,
        vuv_conf: &Tensor,
        energy_db: &Tensor,
        hf_energy_db: &Tensor,
        sid: &Tensor,
        init_turns: Option<&Tensor>,
        noise_scale: f64,
        ref_timbre: Option<(&Tensor, &Tensor)>,
        source_f0_sr: Option<&Tensor>,
        source_noise: Option<&Tensor>,
        reduce_artifacts: bool,
    ) -> (Tensor, Tensor) {
        let _g = tch::no_grad_guard();
        let z_content = self.encode_content(content_100hz);
        self.decode_from_content(
            &z_content,
            f0_100hz,
            vuv_conf,
            energy_db,
            hf_energy_db,
            sid,
            init_turns,
            noise_scale,
            ref_timbre,
            source_f0_sr,
            source_noise,
            reduce_artifacts,
        )
    }
}

struct SeResBlock1D {
    dilation: i64,
    pad: i64,
    conv1: Conv1dLayer,
    norm1: AffineNorm,
    conv2: Conv1dLayer,
    norm2: AffineNorm,
    se0: LinearLayer,
    se2: LinearLayer,
}

impl SeResBlock1D {
    fn load(
        w: &mut checkpoint::Weights,
        prefix: &str,
        dilation: i64,
        device: Device,
    ) -> Result<Self> {
        let pad = dilation; // (kernel_size=3 - 1) * dilation / 2
        Ok(Self {
            dilation,
            pad,
            conv1: Conv1dLayer::load(w, &format!("{prefix}.conv1"), device)?,
            norm1: AffineNorm::load(w, &format!("{prefix}.norm1"), 1e-5, device)?,
            conv2: Conv1dLayer::load(w, &format!("{prefix}.conv2"), device)?,
            norm2: AffineNorm::load(w, &format!("{prefix}.norm2"), 1e-5, device)?,
            se0: LinearLayer::load(w, &format!("{prefix}.se.0"), device)?,
            se2: LinearLayer::load(w, &format!("{prefix}.se.2"), device)?,
        })
    }

    fn forward(&self, x: &Tensor, mask: &Tensor) -> Tensor {
        let mut h = self
            .norm1
            .group_norm(&self.conv1.forward(x, 1, self.pad, self.dilation, 1), 8)
            .silu();
        h = self
            .norm2
            .group_norm(&self.conv2.forward(&h, 1, self.pad, self.dilation, 1), 8);
        let m = mask.unsqueeze(1);
        let denom = m.sum_dim_intlist(-1, false, Kind::Float).clamp_min(1.0);
        let pooled = (&h * &m).sum_dim_intlist(-1, false, Kind::Float) / denom;
        let scale = self
            .se2
            .forward(&self.se0.forward(&pooled).silu())
            .sigmoid()
            .unsqueeze(-1);
        (x + h * scale).silu()
    }
}

/// Zero-Shot / One-Shot Reference Speaker & Timbre Prototype Encoder (2.64M params).
pub struct HsvcReferenceEncoder {
    pub config: HsvcReferenceEncoderConfig,
    pub device: Device,
    mel_fb: Tensor,
    stft_window: Tensor,
    in_conv: Conv1dLayer,
    in_norm: AffineNorm,
    blocks: Vec<SeResBlock1D>,
    mfa_conv: Conv1dLayer,
    mfa_norm: AffineNorm,
    attn_pool0: Conv1dLayer,
    attn_pool2: Conv1dLayer,
    global_norm: AffineNorm,
    global_lin1: LinearLayer,
    global_lin3: LinearLayer,
    proto_queries: Tensor,
    proto_in_proj_w: Tensor,
    proto_in_proj_b: Tensor,
    proto_out_proj: LinearLayer,
    proto_norm: AffineNorm,
    proto_head0: LinearLayer,
    proto_head2: LinearLayer,
}

impl HsvcReferenceEncoder {
    pub fn from_package(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        let mut ckpt = checkpoint::load(path.as_ref(), device)?;
        let cfg_val = ckpt
            .meta
            .get("config")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let config: HsvcReferenceEncoderConfig =
            serde_json::from_value(cfg_val).context("parsing HSVCReferenceEncoder config")?;
        let w = &mut ckpt.weights;

        let mel_fb = mel_filterbank(
            config.sample_rate,
            config.n_fft,
            config.n_mels,
            config.fmin,
            config.fmax,
            device,
        );
        let stft_window = Tensor::hann_window(config.win_length, (Kind::Float, device));
        let in_conv = Conv1dLayer::load(w, "in_proj.0", device)?;
        let in_norm = AffineNorm::load(w, "in_proj.1", 1e-5, device)?;
        let mut blocks = Vec::with_capacity(4);
        for (i, d) in [1, 2, 3, 4].into_iter().enumerate() {
            blocks.push(SeResBlock1D::load(w, &format!("blocks.{i}"), d, device)?);
        }
        let mfa_conv = Conv1dLayer::load(w, "mfa.0", device)?;
        let mfa_norm = AffineNorm::load(w, "mfa.1", 1e-5, device)?;
        let attn_pool0 = Conv1dLayer::load(w, "attn_pool.0", device)?;
        let attn_pool2 = Conv1dLayer::load(w, "attn_pool.2", device)?;
        let global_norm = AffineNorm::load(w, "global_head.0", 1e-5, device)?;
        let global_lin1 = LinearLayer::load(w, "global_head.1", device)?;
        let global_lin3 = LinearLayer::load(w, "global_head.3", device)?;
        let proto_queries = take_f32(w, "proto_queries", device)?;
        let proto_in_proj_w = take_f32(w, "proto_attn.in_proj_weight", device)?;
        let proto_in_proj_b = take_f32(w, "proto_attn.in_proj_bias", device)?;
        let proto_out_proj = LinearLayer::load(w, "proto_attn.out_proj", device)?;
        let proto_norm = AffineNorm::load(w, "proto_norm", 1e-5, device)?;
        let proto_head0 = LinearLayer::load(w, "proto_head.0", device)?;
        let proto_head2 = LinearLayer::load(w, "proto_head.2", device)?;

        Ok(Self {
            config,
            device,
            mel_fb,
            stft_window,
            in_conv,
            in_norm,
            blocks,
            mfa_conv,
            mfa_norm,
            attn_pool0,
            attn_pool2,
            global_norm,
            global_lin1,
            global_lin3,
            proto_queries,
            proto_in_proj_w,
            proto_in_proj_b,
            proto_out_proj,
            proto_norm,
            proto_head0,
            proto_head2,
        })
    }

    /// Encode a mono waveform tensor `[B, Samples]` (at `config.sample_rate`) into
    /// `(global_emb [B, spk_dim], proto_values [B, num_protos, spk_dim])`.
    pub fn forward(&self, wav: &Tensor) -> (Tensor, Tensor) {
        let _g = tch::no_grad_guard();
        let c = &self.config;
        let wav_f = match wav.dim() {
            1 => wav.unsqueeze(0),
            3 => wav.squeeze_dim(1),
            _ => wav.shallow_clone(),
        }
        .to_device(self.device)
        .to_kind(Kind::Float);
        let peak = wav_f.abs().amax([-1], true).clamp_min(1e-4);
        let wav_n = wav_f / peak * 0.9;

        let spec = crate::audio::stft_reflect_center(
            &wav_n,
            c.n_fft,
            c.hop_length,
            c.win_length,
            &self.stft_window,
        )
        .abs();
        let log_mel = self.mel_fb.matmul(&spec).clamp_min(1e-5).log();
        let frame_energy = spec
            .pow_tensor_scalar(2.0)
            .mean_dim(1, false, Kind::Float)
            .clamp_min(1e-10)
            .log10()
            * 10.0;
        let peak_db = frame_energy.amax([-1], true);
        let mut active = frame_energy
            .gt_tensor(&(peak_db - 45.0))
            .to_kind(Kind::Float);
        let empty = active.sum_dim_intlist(-1, true, Kind::Float).lt(1.0);
        active = Tensor::ones_like(&active).where_self(&empty, &active);

        let m = active.unsqueeze(1);
        let mean_val = (&log_mel * &m).sum_dim_intlist([1i64, 2].as_slice(), true, Kind::Float)
            / (m.sum_dim_intlist([1i64, 2].as_slice(), true, Kind::Float) * c.n_mels as f64)
                .clamp_min(1.0);
        let log_mel = (log_mel - mean_val) * 0.25;

        let mut h = self
            .in_norm
            .group_norm(&self.in_conv.forward(&log_mel, 1, 2, 1, 1), 8)
            .silu();
        let mut feats = Vec::with_capacity(4);
        for blk in &self.blocks {
            h = blk.forward(&h, &active);
            feats.push(h.shallow_clone());
        }
        let h = self
            .mfa_norm
            .group_norm(
                &self.mfa_conv.forward(&Tensor::cat(&feats, 1), 1, 0, 1, 1),
                8,
            )
            .silu();

        let neg1e4 = Tensor::full_like(&active, -1e4);
        let attn_logits = self
            .attn_pool2
            .forward(&self.attn_pool0.forward(&h, 1, 0, 1, 1).tanh(), 1, 0, 1, 1)
            .squeeze_dim(1);
        let attn_logits = neg1e4.where_self(&active.lt(0.5), &attn_logits);
        let w_attn = attn_logits.softmax(-1, Kind::Float).unsqueeze(1);
        let mean = (&h * &w_attn).sum_dim_intlist(-1, false, Kind::Float);
        let var = ((&h - mean.unsqueeze(-1)).pow_tensor_scalar(2.0) * &w_attn)
            .sum_dim_intlist(-1, false, Kind::Float)
            .clamp_min(1e-6);
        let global_in = self
            .global_norm
            .layer_norm(&Tensor::cat(&[mean, var.sqrt()], -1));
        let global_emb = self
            .global_lin3
            .forward(&self.global_lin1.forward(&global_in).silu());

        // Cross-attention prototype extraction (exact nn.MultiheadAttention decomposition)
        let kv = h.transpose(1, 2); // [B, T, C]
        let (b, t, ch) = kv.size3().unwrap();
        let n_heads = c.n_heads;
        let head_dim = ch / n_heads;
        let q_in = self.proto_queries.expand([b, -1, -1], false);
        let qkv_w = self.proto_in_proj_w.chunk(3, 0);
        let qkv_b = self.proto_in_proj_b.chunk(3, 0);
        let q = q_in
            .linear(&qkv_w[0], Some(&qkv_b[0]))
            .view([b, c.num_protos, n_heads, head_dim])
            .transpose(1, 2);
        let k = kv
            .linear(&qkv_w[1], Some(&qkv_b[1]))
            .view([b, t, n_heads, head_dim])
            .transpose(1, 2);
        let v = kv
            .linear(&qkv_w[2], Some(&qkv_b[2]))
            .view([b, t, n_heads, head_dim])
            .transpose(1, 2);

        let mut scores = q.matmul(&k.transpose(-2, -1)) * (head_dim as f64).powf(-0.5);
        let mut pad_mask = active.lt(0.5); // [B, T]
        let all_masked = pad_mask.all_dim(-1, false);
        if bool::try_from(all_masked.any()).unwrap_or(false) {
            pad_mask = pad_mask.copy();
            for bi in 0..b {
                if bool::try_from(all_masked.get(bi)).unwrap_or(false) {
                    let _ = pad_mask.get(bi).get(0).fill_(0);
                }
            }
        }
        let neg_inf = Tensor::full_like(&scores, f64::NEG_INFINITY);
        scores = neg_inf.where_self(&pad_mask.view([b, 1, 1, t]), &scores);
        let p_attn = scores
            .softmax(-1, Kind::Float)
            .matmul(&v)
            .transpose(1, 2)
            .contiguous()
            .view([b, c.num_protos, ch]);
        let p_out = self.proto_out_proj.forward(&p_attn);
        let p_normed = self.proto_norm.layer_norm(&(p_out + q_in));
        let proto_values = self
            .proto_head2
            .forward(&self.proto_head0.forward(&p_normed).silu());

        (global_emb, proto_values)
    }
}
