//! Spectral basis, bounded-lookahead ConvNeXt-FiLM, CausalFreqGroupNorm, FreqCoord 2D blocks,
//! NeuralTimbreBank, and inference artifact controls for HSVC V5.

use crate::audio::mel_frequencies;
use crate::checkpoint::Weights;
use anyhow::{Context, Result};
use std::f64::consts::PI;
use tch::{Device, Kind, Tensor};

pub struct LinearLayer {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl LinearLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn load(w: &mut Weights, prefix: &str, device: Device) -> Result<Self> {
        let weight = take_f32(w, &format!("{prefix}.weight"), device)?;
        let bias_k = format!("{prefix}.bias");
        let bias = if w.contains_key(&bias_k) {
            Some(take_f32(w, &bias_k, device)?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.linear(&self.weight, self.bias.as_ref())
    }
}

pub struct Conv1dLayer {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Conv1dLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn load(w: &mut Weights, prefix: &str, device: Device) -> Result<Self> {
        let weight = take_f32(w, &format!("{prefix}.weight"), device)?;
        let bias_k = format!("{prefix}.bias");
        let bias = if w.contains_key(&bias_k) {
            Some(take_f32(w, &bias_k, device)?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        stride: i64,
        padding: i64,
        dilation: i64,
        groups: i64,
    ) -> Tensor {
        x.conv1d(
            &self.weight,
            self.bias.as_ref(),
            [stride],
            [padding],
            [dilation],
            groups,
        )
    }
}

pub struct Conv2dLayer {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Conv2dLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn load(w: &mut Weights, prefix: &str, device: Device) -> Result<Self> {
        let weight = take_f32(w, &format!("{prefix}.weight"), device)?;
        let bias_k = format!("{prefix}.bias");
        let bias = if w.contains_key(&bias_k) {
            Some(take_f32(w, &bias_k, device)?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub fn forward(&self, x: &Tensor, padding: [i64; 2], groups: i64) -> Tensor {
        x.conv2d(
            &self.weight,
            self.bias.as_ref(),
            [1, 1],
            padding,
            [1, 1],
            groups,
        )
    }
}

pub struct AffineNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl AffineNorm {
    #[allow(clippy::too_many_arguments)]
    pub fn load(w: &mut Weights, prefix: &str, eps: f64, device: Device) -> Result<Self> {
        Ok(Self {
            weight: take_f32(w, &format!("{prefix}.weight"), device)?,
            bias: take_f32(w, &format!("{prefix}.bias"), device)?,
            eps,
        })
    }

    pub fn layer_norm(&self, x: &Tensor) -> Tensor {
        x.layer_norm(
            self.weight.size(),
            Some(&self.weight),
            Some(&self.bias),
            self.eps,
            true,
        )
    }

    pub fn group_norm(&self, x: &Tensor, groups: i64) -> Tensor {
        x.group_norm(groups, Some(&self.weight), Some(&self.bias), self.eps, true)
    }

    /// Per-frame CausalFreqGroupNorm over `(C // groups, F)` with zero cross-time leakage.
    pub fn causal_freq_group_norm(&self, x: &Tensor, groups: i64) -> Tensor {
        let (b, c, f_bins, t) = x.size4().expect("expected [B, C, F, T]");
        let y = x
            .permute([0, 3, 1, 2])
            .reshape([b * t, c, f_bins])
            .group_norm(groups, Some(&self.weight), Some(&self.bias), self.eps, true);
        y.view([b, t, c, f_bins]).permute([0, 2, 3, 1])
    }
}

pub fn take_f32(w: &mut Weights, key: &str, device: Device) -> Result<Tensor> {
    Ok(w.remove(key)
        .with_context(|| format!("missing HSVC parameter '{key}'"))?
        .to_kind(Kind::Float)
        .to_device(device))
}

/// Exact identity inside `[-knee, knee]` with C1-smooth tanh soft-clipping up to `ceiling`.
pub fn soft_headroom_limit(x: &Tensor, knee: f64, ceiling: f64) -> Tensor {
    let headroom = (ceiling - knee).max(1e-4);
    let ax = x.abs();
    let excess = (&ax - knee).clamp_min(0.0);
    let limited = knee + headroom * (excess / headroom).tanh();
    x.where_self(&ax.le(knee), &(x.sign() * limited))
}

/// Build Mel/ERB partition-of-unity interpolation basis `W_erb` and liftered minimum-phase
/// cepstral basis `W_minphase` of shape `[n_bands, n_fft / 2 + 1]`.
pub fn build_erb_interpolation_matrix(
    n_bands: i64,
    n_fft: i64,
    win_length: i64,
    sr: i64,
    device: Device,
) -> (Tensor, Tensor) {
    let n_bins = (n_fft / 2 + 1) as usize;
    let e = n_bands as usize;
    let nyq = sr as f64 / 2.0;
    let mut centers = mel_frequencies(e, 0.0, nyq);
    centers[0] = 0.0;
    centers[e - 1] = nyq;

    let mut w = vec![0.0f64; e * n_bins];
    for b in 0..e {
        let c = centers[b];
        let left = if b > 0 { centers[b - 1] } else { -1.0 };
        let right = if b + 1 < e { centers[b + 1] } else { nyq + 1.0 };
        for k in 0..n_bins {
            let hz = k as f64 * nyq / (n_bins - 1) as f64;
            if b > 0 && hz >= left && hz <= c {
                w[b * n_bins + k] = (hz - left) / (c - left).max(1e-8);
            }
            if b + 1 < e && hz >= c && hz <= right {
                w[b * n_bins + k] = (right - hz) / (right - c).max(1e-8);
            }
        }
    }
    for k in 0..n_bins {
        let mut s = 0.0;
        for b in 0..e {
            s += w[b * n_bins + k];
        }
        let denom = s.max(1e-8);
        for b in 0..e {
            w[b * n_bins + k] /= denom;
        }
    }
    let w_f32: Vec<f32> = w.iter().map(|&v| v as f32).collect();
    let w_t = Tensor::from_slice(&w_f32).view([n_bands, n_bins as i64]);

    let cep = w_t.fft_irfft(Some(n_fft), -1, "backward");
    let mut fold_v = vec![0.0f32; n_fft as usize];
    fold_v[0] = 1.0;
    for slot in fold_v.iter_mut().take((n_fft / 2) as usize).skip(1) {
        *slot = 2.0;
    }
    fold_v[(n_fft / 2) as usize] = 1.0;
    let fold = Tensor::from_slice(&fold_v);

    let half_win = (win_length / 2) as f64;
    let lifter_v: Vec<f32> = (0..n_fft)
        .map(|q| {
            if q == 0 {
                1.0f32
            } else if (q as f64) < half_win {
                (0.5 * (1.0 + (PI * q as f64 / half_win).cos())) as f32
            } else {
                0.0f32
            }
        })
        .collect();
    let lifter = Tensor::from_slice(&lifter_v);

    let min_spec = (cep * fold * lifter).fft_rfft(Some(n_fft), -1, "backward");
    let w_minphase = min_spec.imag().contiguous();
    (w_t.to_device(device), w_minphase.to_device(device))
}

/// Suppress isolated high-frequency harmonic filter spikes at voicing boundaries and mid-vowel.
pub fn stabilize_harmonic_log_envelope(
    h_log_erb: &Tensor,
    f0_100hz: &Tensor,
    erb_hz: &Tensor,
    med_k: i64,
    margin: f64,
) -> Tensor {
    let (b, c, e, t_stft) = h_log_erb.size4().expect("expected [B, C, E, T_stft]");
    if t_stft < med_k {
        return h_log_erb.shallow_clone();
    }
    let voiced_100 = f0_100hz.gt(1.0).to_kind(Kind::Float);
    let v_pad = voiced_100.unsqueeze(1).replication_pad1d([2, 2]);
    let interior_100 = v_pad
        .avg_pool1d([5], [1], [0], false, true)
        .gt(1.0 - 1e-4)
        .squeeze_dim(1);
    let interior_stft = interior_100
        .to_kind(Kind::Float)
        .unsqueeze(1)
        .upsample_nearest1d([t_stft], None)
        .gt(0.5);

    let r = 6;
    let neg12 = Tensor::full_like(h_log_erb, -12.0);
    let masked = h_log_erb.where_self(&interior_stft.unsqueeze(1), &neg12);
    let flat = masked.reshape([b * c * e, 1, t_stft]);
    let local_ceil = flat
        .replication_pad1d([r, r])
        .max_pool1d([2 * r + 1], [1], [0], [1], false)
        .view([b, c, e, t_stft]);
    let has_int = interior_stft
        .to_kind(Kind::Float)
        .replication_pad1d([r, r])
        .max_pool1d([2 * r + 1], [1], [0], [1], false)
        .gt(0.5);

    let hf_w = ((erb_hz.to_device(h_log_erb.device()) - 1600.0) / 1400.0)
        .clamp(0.0, 1.0)
        .view([1, 1, e, 1]);
    let neg25 = Tensor::full_like(h_log_erb, -2.5);
    let fallback_cap = neg25.where_self(&hf_w.gt(0.5), h_log_erb);
    let boundary_cap = (&local_ceil + 0.25 + (-&hf_w + 1.0) * 1.5)
        .where_self(&has_int.unsqueeze(1), &fallback_cap);
    let mut h_stab = h_log_erb.where_self(
        &interior_stft.unsqueeze(1),
        &h_log_erb.minimum(&boundary_cap),
    );

    let half = med_k / 2;
    let pad_t = h_stab.replication_pad2d([half, half, 0, 0]);
    let (med, _) = pad_t.unfold(-1, med_k, 1).median_dim(-1, false);
    let excess = (&h_stab - (med + margin)).clamp_min(0.0);
    let capped_excess = (&excess / 0.3).tanh() * 0.3;
    h_stab = &h_stab - &hf_w * (&excess - capped_excess);

    let v_stft = voiced_100
        .unsqueeze(1)
        .upsample_linear1d([t_stft], false, None);
    let unv_damp = (v_stft / 0.25).clamp(0.15, 1.0).log().unsqueeze(1);
    h_stab + hf_w * unv_damp
}

/// Separate harmonic-transition and aperiodic noise gains on the synthesis STFT grid.
pub fn synthesis_artifact_gains(
    f0: &Tensor,
    confidence: &Tensor,
    frequency: &Tensor,
    frames: i64,
    nyquist: f64,
) -> (Tensor, Tensor) {
    let on_grid = |curve: &Tensor| {
        curve
            .unsqueeze(1)
            .to_kind(Kind::Float)
            .upsample_linear1d([frames], false, None)
    };
    let (b, t) = f0.size2().expect("expected [B, T]");
    let dev = f0.device();
    let true_col = Tensor::ones([b, 1], (Kind::Bool, dev));
    let voiced = f0.gt(1.0);
    let previous = if t > 1 {
        Tensor::cat(&[&true_col, &voiced.narrow(1, 0, t - 1)], 1)
    } else {
        true_col.shallow_clone()
    };
    let following = if t > 1 {
        Tensor::cat(&[&voiced.narrow(1, 1, t - 1), &true_col], 1)
    } else {
        true_col
    };
    let weak_boundary = voiced
        .logical_and(&previous.logical_and(&following).logical_not())
        .logical_and(&confidence.lt(0.2));
    let boundary = weak_boundary
        .unsqueeze(1)
        .to_kind(Kind::Float)
        .max_pool1d([5], [1], [2], [1], false)
        .upsample_linear1d([frames], false, None);
    let harmonic_gain = -(boundary * 0.95 * ((frequency - 5000.0) / 4000.0).clamp(0.0, 1.0)) + 1.0;

    let pitch = on_grid(f0);
    let vuv = on_grid(confidence).clamp(0.0, 1.0);
    let pitch_safe = pitch.clamp_min(1.0);
    let below_pitch = ((-(frequency / &pitch_safe) + 0.95) / 0.23).clamp(0.0, 1.0);
    let high_pitch = ((&pitch - 250.0) / 80.0).clamp(0.0, 1.0);
    let below_pitch_low = ((-(frequency / &pitch_safe) + 0.80) / 0.18).clamp(0.0, 1.0);
    let mid_pitch = ((&pitch - 90.0) / 50.0).clamp(0.0, 1.0);
    let sub_f0_att =
        (&below_pitch * &high_pitch * &vuv).maximum(&(&below_pitch_low * 0.85 * &mid_pitch * &vuv));
    let voiced_mix = ((&pitch - 200.0) / 140.0).clamp(0.0, 1.0) * (&vuv / 0.65).clamp(0.0, 1.0);
    let voiced_band = ((-frequency + 4400.0) / 2600.0).clamp(0.0, 1.0);
    let rumble_taper = ((frequency - 55.0) / 45.0).clamp(0.0, 1.0);
    let unvoiced = (-(&vuv / 0.45) + 1.0).clamp(0.0, 1.0);
    let unvoiced_low_band = ((-frequency + 340.0) / 180.0).clamp(0.0, 1.0);
    let nyquist_taper = ((-(frequency / nyquist) + 0.99) / 0.065).clamp(0.0, 1.0);

    let noise_gain = rumble_taper
        * nyquist_taper
        * (-(voiced_mix * 0.9 * voiced_band) + 1.0)
        * (-sub_f0_att + 1.0)
        * (-(unvoiced * 0.8 * unvoiced_low_band) + 1.0);
    (harmonic_gain, noise_gain)
}

/// Limit extreme upper-band (>12 kHz) aperiodic overshoot while preserving natural 6-12 kHz sibilance.
pub fn taper_excess_upper_noise(noise: &Tensor, confidence: &Tensor, frequency: &Tensor) -> Tensor {
    let upper = ((frequency - 12000.0) / 1800.0).clamp(0.0, 1.0);
    let mid = ((frequency - 4500.0) / 1000.0).clamp(0.0, 1.0) * (-&upper + 1.0);
    let power = noise.abs().square();

    let band_power = |weight: &Tensor| {
        let fp = (&power * weight).sum_dim_intlist(1, true, Kind::Float);
        fp.replication_pad1d([1, 1])
            .avg_pool1d([3], [1], [0], false, true)
    };
    let budget = band_power(&mid) * 0.90;
    let excess_db = ((band_power(&upper) + 1e-8) / (budget + 1e-8)).log10() * 10.0;
    let excess = (excess_db - 0.75).clamp_min(0.0);
    let knee = excess.clamp_max(2.0);
    let reduction_db = knee.square() / 4.0 + (&excess - &knee);
    let amplitude = (reduction_db * (-10.0_f64.ln() / 20.0))
        .exp()
        .clamp_min(0.10_f64.sqrt());
    let t_stft = noise.size()[2];
    let vuv = confidence
        .unsqueeze(1)
        .to_kind(Kind::Float)
        .upsample_linear1d([t_stft], false, None);
    let unvoiced = (-(vuv / 0.65) + 1.0).clamp(0.0, 1.0);
    noise * (-((-amplitude + 1.0) * upper * unvoiced) + 1.0)
}

pub struct StreamingConvNeXtFiLMBlock {
    pad_left: i64,
    pad_right: i64,
    dilation: i64,
    dim: i64,
    dwconv: Conv1dLayer,
    norm: AffineNorm,
    film: LinearLayer,
    pw1: LinearLayer,
    pw2: LinearLayer,
    gamma: Tensor,
}

impl StreamingConvNeXtFiLMBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        w: &mut Weights,
        prefix: &str,
        dim: i64,
        kernel_size: i64,
        dilation: i64,
        lookahead: i64,
        device: Device,
    ) -> Result<Self> {
        let total_pad = (kernel_size - 1) * dilation;
        let pad_right = lookahead.min(total_pad);
        let pad_left = total_pad - pad_right;
        Ok(Self {
            pad_left,
            pad_right,
            dilation,
            dim,
            dwconv: Conv1dLayer::load(w, &format!("{prefix}.dwconv"), device)?,
            norm: AffineNorm::load(w, &format!("{prefix}.norm"), 1e-6, device)?,
            film: LinearLayer::load(w, &format!("{prefix}.film"), device)?,
            pw1: LinearLayer::load(w, &format!("{prefix}.pw1"), device)?,
            pw2: LinearLayer::load(w, &format!("{prefix}.pw2"), device)?,
            gamma: take_f32(w, &format!("{prefix}.gamma"), device)?,
        })
    }

    pub fn forward(&self, x: &Tensor, spk: &Tensor) -> Tensor {
        let x_pad = x.constant_pad_nd([self.pad_left, self.pad_right]);
        let mut h = self
            .dwconv
            .forward(&x_pad, 1, 0, self.dilation, self.dim)
            .transpose(1, 2);
        h = self.norm.layer_norm(&h);
        let fs = self.film.forward(spk).unsqueeze(1).chunk(2, -1);
        h = h * (1.0 + &fs[0]) + &fs[1];
        let ab = self.pw1.forward(&h).chunk(2, -1);
        let gated = ab[0].silu() * &ab[1];
        let out = self.pw2.forward(&gated).transpose(1, 2);
        x + &self.gamma * out
    }
}

pub struct FreqCoordSpectralBlock {
    pad_f: i64,
    pad_t_left: i64,
    pad_t_right: i64,
    channels: i64,
    causal_norm: bool,
    dw: Conv2dLayer,
    norm: AffineNorm,
    film: LinearLayer,
    pw1: Conv2dLayer,
    pw2: Conv2dLayer,
    gamma: Tensor,
}

impl FreqCoordSpectralBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        w: &mut Weights,
        prefix: &str,
        channels: i64,
        k_freq: i64,
        k_time: i64,
        lookahead: i64,
        causal_norm: bool,
        device: Device,
    ) -> Result<Self> {
        let pad_f = k_freq / 2;
        let pad_t_right = lookahead.min(k_time - 1);
        let pad_t_left = (k_time - 1) - pad_t_right;
        Ok(Self {
            pad_f,
            pad_t_left,
            pad_t_right,
            channels,
            causal_norm,
            dw: Conv2dLayer::load(w, &format!("{prefix}.dw"), device)?,
            norm: AffineNorm::load(w, &format!("{prefix}.norm"), 1e-5, device)?,
            film: LinearLayer::load(w, &format!("{prefix}.film"), device)?,
            pw1: Conv2dLayer::load(w, &format!("{prefix}.pw1"), device)?,
            pw2: Conv2dLayer::load(w, &format!("{prefix}.pw2"), device)?,
            gamma: take_f32(w, &format!("{prefix}.gamma"), device)?,
        })
    }

    pub fn forward(&self, x: &Tensor, spk: &Tensor) -> Tensor {
        let x_pad = x.constant_pad_nd([self.pad_t_left, self.pad_t_right, self.pad_f, self.pad_f]);
        let dw_out = self.dw.forward(&x_pad, [0, 0], self.channels);
        let mut h = if self.causal_norm {
            self.norm.causal_freq_group_norm(&dw_out, 8)
        } else {
            self.norm.group_norm(&dw_out, 8)
        };
        let fs = self
            .film
            .forward(spk)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .chunk(2, 1);
        h = h * (1.0 + &fs[0]) + &fs[1];
        let ab = self.pw1.forward(&h, [0, 0], 1).chunk(2, 1);
        let gated = ab[0].silu() * &ab[1];
        let out = self.pw2.forward(&gated, [0, 0], 1);
        x + &self.gamma * out
    }
}

pub struct NeuralTimbreBank {
    pub num_protos: i64,
    pub spk_dim: i64,
    pub n_heads: i64,
    pub head_dim: i64,
    pub global_emb: Tensor,   // [num_speakers, spk_dim]
    pub proto_keys: Tensor,   // [num_protos, spk_dim]
    pub proto_values: Tensor, // [num_speakers, num_protos * spk_dim]
    q_proj: LinearLayer,
    out_proj: LinearLayer,
}

impl NeuralTimbreBank {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        w: &mut Weights,
        prefix: &str,
        spk_dim: i64,
        num_protos: i64,
        n_heads: i64,
        device: Device,
    ) -> Result<Self> {
        Ok(Self {
            num_protos,
            spk_dim,
            n_heads,
            head_dim: spk_dim / n_heads,
            global_emb: take_f32(w, &format!("{prefix}.global_emb.weight"), device)?,
            proto_keys: take_f32(w, &format!("{prefix}.proto_keys"), device)?,
            proto_values: take_f32(w, &format!("{prefix}.proto_values.weight"), device)?,
            q_proj: LinearLayer::load(w, &format!("{prefix}.q_proj"), device)?,
            out_proj: LinearLayer::load(w, &format!("{prefix}.out_proj"), device)?,
        })
    }

    pub fn forward(
        &self,
        query_feat: &Tensor,
        sid: &Tensor,
        ref_timbre: Option<(&Tensor, &Tensor)>,
    ) -> (Tensor, Tensor) {
        let (b, t, _) = query_feat.size3().expect("expected [B, T, D]");
        let (g_spk, v) = if let Some((g_ref, p_ref)) = ref_timbre {
            let mut g = g_ref
                .to_device(query_feat.device())
                .to_kind(query_feat.kind());
            let mut p = p_ref
                .to_device(query_feat.device())
                .to_kind(query_feat.kind());
            if g.size()[0] == 1 && b > 1 {
                g = g.expand([b, -1], false);
            }
            if p.size()[0] == 1 && b > 1 {
                p = p.expand([b, -1, -1], false);
            }
            let v = p
                .reshape([b, self.num_protos, self.n_heads, self.head_dim])
                .transpose(1, 2);
            (g, v)
        } else {
            let g = self.global_emb.index_select(0, sid);
            let v = self
                .proto_values
                .index_select(0, sid)
                .view([b, self.num_protos, self.n_heads, self.head_dim])
                .transpose(1, 2);
            (g, v)
        };
        let q = self
            .q_proj
            .forward(query_feat)
            .view([b, t, self.n_heads, self.head_dim])
            .transpose(1, 2);
        let k = self
            .proto_keys
            .view([1, self.num_protos, self.n_heads, self.head_dim])
            .transpose(1, 2);
        let scale = (self.head_dim as f64).powf(-0.5);
        let attn = (q.matmul(&k.transpose(-2, -1)) * scale).softmax(-1, Kind::Float);
        let out = attn
            .matmul(&v)
            .transpose(1, 2)
            .contiguous()
            .view([b, t, self.spk_dim]);
        (g_spk, self.out_proj.forward(&out))
    }
}
