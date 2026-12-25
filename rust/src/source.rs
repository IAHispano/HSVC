//! Closed-form O(C) raised-cosine-tapered harmonic and energy-gated noise excitation.

use std::f64::consts::PI;
use tch::{Device, Kind, Tensor};

/// Fill unvoiced frames with adjacent voiced F0 values so linear upsampling never sweeps
/// through an artificial 150 Hz jump at voicing boundaries.
pub fn clean_source_f0(f0_100hz: &Tensor) -> Tensor {
    let voiced_bool = f0_100hz.gt(1.0);
    let f0_val = f0_100hz.clamp(35.0, 2400.0);
    let fill150 = Tensor::full_like(&f0_val, 150.0);
    let mut f0_clean = f0_val.where_self(&voiced_bool, &fill150);
    let (b, t) = f0_100hz.size2().expect("expected [B, T] f0");
    if t > 1 {
        let dev = f0_100hz.device();
        let false_col = Tensor::zeros([b, 1], (Kind::Bool, dev));
        let col150 = Tensor::full([b, 1], 150.0, (Kind::Float, dev));
        let next_v = Tensor::cat(&[&voiced_bool.narrow(1, 1, t - 1), &false_col], 1);
        let next_f0 = Tensor::cat(&[&f0_val.narrow(1, 1, t - 1), &col150], 1);
        let prev_v = Tensor::cat(&[&false_col, &voiced_bool.narrow(1, 0, t - 1)], 1);
        let prev_f0 = Tensor::cat(&[&col150, &f0_val.narrow(1, 0, t - 1)], 1);

        let unv = voiced_bool.logical_not();
        let both_adj = unv.logical_and(&prev_v).logical_and(&next_v);
        let only_next = unv.logical_and(&prev_v.logical_not()).logical_and(&next_v);
        let only_prev = unv.logical_and(&prev_v).logical_and(&next_v.logical_not());
        f0_clean = ((&prev_f0 + &next_f0) * 0.5).where_self(&both_adj, &f0_clean);
        f0_clean = next_f0.where_self(&only_next, &f0_clean);
        f0_clean = prev_f0.where_self(&only_prev, &f0_clean);
    }
    f0_clean
}

/// Linearly upsample 100 Hz F0 contour `[B, T]` to `[B, T * hop]`.
pub fn upsample_source_f0(clean_f0: &Tensor, hop: i64) -> Tensor {
    let t = clean_f0.size()[1];
    clean_f0
        .unsqueeze(1)
        .upsample_linear1d([t * hop], false, None)
        .squeeze_dim(1)
}

/// Exact Dirichlet cosine sum `sum_{k=first}^{last} cos(k * x + phase)`.
fn cosine_sum(x: &Tensor, phase: &Tensor, first: &Tensor, last: &Tensor) -> Tensor {
    let count = (last - first + 1.0).clamp_min(0.0);
    let x_wrap = (x + PI).remainder(2.0 * PI) - PI;
    let half = (&x_wrap * 0.5).sin();
    let small = half.abs().lt(1e-6);
    let safe_half = Tensor::ones_like(&half).where_self(&small, &half);
    let kernel = count.where_self(&small, &((&count * &x_wrap * 0.5).sin() / safe_half));
    kernel * ((first + last) * 0.5 * &x_wrap + phase).cos()
}

/// Exact O(C) raised-cosine-tapered bandlimited harmonic pulse train.
pub fn bandlimited_pulse(
    turns: &Tensor,
    f0: &Tensor,
    phases: &Tensor,
    top_hz: f64,
    taper_hz: f64,
) -> Tensor {
    let classes = phases.size()[0];
    let classes_f = classes as f64;
    let start_hz = top_hz - taper_hz;
    let dev = f0.device();
    let idx = Tensor::arange(classes, (Kind::Float, dev)).view([1, classes, 1]);
    let ph = phases.view([1, classes, 1]);
    let turns_c = turns.unsqueeze(1); // [B, 1, S] float64

    let x = ((&turns_c * classes_f).remainder(1.0) * (2.0 * PI)).to_kind(Kind::Float);
    let base_ph = ((idx.to_kind(Kind::Double) * &turns_c).remainder(1.0) * (2.0 * PI))
        .to_kind(Kind::Float)
        + ph;

    let f0_u = f0.unsqueeze(1).clamp_min(35.0);
    let first = idx.eq(0.0).to_kind(Kind::Float);
    let flat = ((start_hz / &f0_u - &idx) / classes_f).floor();
    let top = ((top_hz / &f0_u - &idx) / classes_f).ceil() - 1.0;
    let slope = &f0_u * (PI * classes_f / taper_hz);
    let offset = (&idx * &f0_u - start_hz) * (PI / taper_hz);
    let fade_first = (&flat + 1.0).maximum(&first);

    let faded = cosine_sum(&x, &base_ph, &fade_first, &top) * 0.5
        + cosine_sum(&(&x + &slope), &(&base_ph + &offset), &fade_first, &top) * 0.25
        + cosine_sum(&(&x - &slope), &(&base_ph - &offset), &fade_first, &top) * 0.25;
    let first_exp = first.expand_as(&flat);
    let raw = (cosine_sum(&x, &base_ph, &first_exp, &flat) + faded).sum_dim_intlist(
        1,
        false,
        Kind::Float,
    );
    let n_harm = (top_hz / f0_u.squeeze_dim(1) - 0.5).clamp_min(1.0);
    raw * (n_harm * 0.5).rsqrt() * 0.25
}

pub struct BandlimitedSourceGenerator {
    pub sample_rate: i64,
    pub ref_sample_rate: i64,
    pub hop_in: i64,
    pub top_hz: f64,
    pub sr_gain: f64,
    aligned_phases: Tensor,
    scatter_phases: Tensor,
}

impl BandlimitedSourceGenerator {
    pub fn new(
        sample_rate: i64,
        hop_in: i64,
        nyquist_ratio: f64,
        ref_sample_rate: i64,
        device: Device,
    ) -> Self {
        let top_hz = nyquist_ratio * (sample_rate as f64 / 2.0);
        let sr_gain = (sample_rate as f64 / ref_sample_rate as f64).sqrt();
        let aligned_phases = Tensor::zeros([1], (Kind::Float, device));
        let scatter_phases =
            Tensor::from_slice(&[0.0f32, 2.39996, 4.79993, 0.91671, 3.31667, 5.71664, 1.83342])
                .to_device(device);
        Self {
            sample_rate,
            ref_sample_rate,
            hop_in,
            top_hz,
            sr_gain,
            aligned_phases,
            scatter_phases,
        }
    }

    /// Returns `(harm_wav [B, 2, S], noise_wav [B, 3, S], end_turns [B, 1] f64)`.
    pub fn forward(
        &self,
        f0_100hz: &Tensor,
        vuv_conf: &Tensor,
        g_sil: &Tensor,
        init_turns: Option<&Tensor>,
        source_f0_sr: Option<&Tensor>,
        source_noise: Option<&Tensor>,
    ) -> (Tensor, Tensor, Tensor) {
        let _g = tch::no_grad_guard();
        let (b, t) = f0_100hz.size2().expect("expected [B, T] f0");
        let samples = t * self.hop_in;
        let dev = f0_100hz.device();

        let voiced = f0_100hz.gt(1.0).to_kind(Kind::Float);
        let owned_f0;
        let f0_sr = match source_f0_sr {
            Some(x) => x,
            None => {
                owned_f0 = upsample_source_f0(&clean_source_f0(f0_100hz), self.hop_in);
                &owned_f0
            }
        };
        let v_gate_100 = voiced * (vuv_conf.clamp(0.0, 1.0) * 0.65 + 0.35) * g_sil;
        let v_gate_sr = v_gate_100
            .unsqueeze(1)
            .upsample_linear1d([samples], false, None)
            .squeeze_dim(1);
        let sil_sr = g_sil
            .unsqueeze(1)
            .upsample_linear1d([samples], false, None)
            .squeeze_dim(1);

        let inc = f0_sr.to_kind(Kind::Double) / self.sample_rate as f64;
        let mut turns = inc.cumsum(-1, Kind::Double);
        if let Some(init) = init_turns {
            turns += init.to_kind(Kind::Double);
        }
        let end_turns = turns.narrow(1, samples - 1, 1).remainder(1.0);
        let turns = turns.remainder(1.0);

        let p_aligned =
            bandlimited_pulse(&turns, f0_sr, &self.aligned_phases, self.top_hz, 800.0) * &v_gate_sr;
        let p_scatter =
            bandlimited_pulse(&turns, f0_sr, &self.scatter_phases, self.top_hz, 800.0) * &v_gate_sr;
        let harm_wav = Tensor::stack(&[p_aligned, p_scatter], 1) * self.sr_gain;

        let owned_noise;
        let noise_raw = match source_noise {
            Some(n) => n,
            None => {
                owned_noise = Tensor::randn([b, samples], (Kind::Float, dev));
                &owned_noise
            }
        };
        let white = noise_raw * (0.25 * self.sr_gain) * &sil_sr;
        let theta = (turns * (2.0 * PI)).to_kind(Kind::Float);
        let n_cos = &white * theta.cos() * &v_gate_sr;
        let n_sin = &white * theta.sin() * &v_gate_sr;
        let noise_wav = Tensor::stack(&[white, n_cos, n_sin], 1);
        (harm_wav, noise_wav, end_turns)
    }
}
