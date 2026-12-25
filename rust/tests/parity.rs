//! Unit tests for the standalone Rust HSVC crate (DSP math, causality, soft limiter, controls).

use hsvc::{
    HsvcConfig, clean_hsvc_controls, compute_energy_100hz, mel_filterbank, mel_frequencies,
    source::{bandlimited_pulse, clean_source_f0},
    spectral::{build_erb_interpolation_matrix, soft_headroom_limit},
};
use std::f64::consts::PI;
use tch::{Device, Kind, Tensor};

#[test]
fn soft_limiter_identity_and_ceiling() {
    let x = Tensor::linspace(-2.0, 2.0, 401, (Kind::Float, Device::Cpu));
    let y = soft_headroom_limit(&x, 0.85, 0.995);
    let inner = x.abs().le(0.85);
    let inner_diff = f64::try_from((&y - &x).abs().masked_select(&inner).max()).unwrap();
    assert!(inner_diff < 1e-6, "inner_diff={inner_diff}");
    let max_out = f64::try_from(y.abs().max()).unwrap();
    assert!(max_out <= 0.995 + 1e-6, "max_out={max_out}");
}

#[test]
fn closed_form_bandlimited_pulse_matches_direct_sum() {
    let top_hz = 0.99 * 24000.0;
    let taper_hz = 800.0;
    let f0_hz = 220.0;
    let n = 512i64;
    let f0 = Tensor::full([1, n], f0_hz, (Kind::Float, Device::Cpu));
    let turns = (f0.to_kind(Kind::Double) / 48000.0)
        .cumsum(-1, Kind::Double)
        .remainder(1.0);
    let phases =
        Tensor::from_slice(&[0.0f32, 2.39996, 4.79993, 0.91671, 3.31667, 5.71664, 1.83342]);
    let fast = bandlimited_pulse(&turns, &f0, &phases, top_hz, taper_hz);

    // Reference direct O(N_harm) float64 sum
    let turns_v: Vec<f64> = Vec::try_from(turns.view([-1])).unwrap();
    let ph_v = [0.0f64, 2.39996, 4.79993, 0.91671, 3.31667, 5.71664, 1.83342];
    let start_hz = top_hz - taper_hz;
    let max_k = (top_hz / f0_hz).ceil() as usize;
    let scale = 0.25 / (0.5 * (top_hz / f0_hz - 0.5).max(1.0)).sqrt();
    let mut ref_v = vec![0.0f32; n as usize];
    for (idx, &tr) in turns_v.iter().enumerate() {
        let mut s = 0.0f64;
        for k in 1..=max_k {
            let freq = k as f64 * f0_hz;
            if freq >= top_hz {
                break;
            }
            let w = if freq <= start_hz {
                1.0
            } else {
                0.5 * (1.0 + (PI * (freq - start_hz) / taper_hz).cos())
            };
            s += w * (2.0 * PI * k as f64 * tr + ph_v[k % ph_v.len()]).cos();
        }
        ref_v[idx] = (s * scale) as f32;
    }
    let fast_v: Vec<f32> = Vec::try_from(fast.view([-1])).unwrap();
    let rms: f64 = (fast_v
        .iter()
        .zip(&ref_v)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    assert!(rms < 2e-5, "bandlimited_pulse RMS err too high: {rms}");
}

#[test]
fn erb_basis_partition_of_unity_and_multirate_params() {
    let (w_erb, w_min) = build_erb_interpolation_matrix(256, 2048, 960, 48000, Device::Cpu);
    assert_eq!(w_erb.size(), vec![256, 1025]);
    assert_eq!(w_min.size(), vec![256, 1025]);
    let col_sum = w_erb.sum_dim_intlist(0, false, Kind::Float);
    let max_dev = f64::try_from((col_sum - 1.0).abs().max()).unwrap();
    assert!(
        max_dev < 1e-5,
        "W_erb partition-of-unity deviation: {max_dev}"
    );

    let p34 = HsvcConfig::stft_params_for_sr(34000, 48000).unwrap();
    assert_eq!(p34.hop_in, 340);
    assert_eq!(p34.hop_dec, 170);
    assert_eq!(p34.win_dec, 680);

    let fb = mel_filterbank(48000, 1024, 80, 40.0, 12000.0, Device::Cpu);
    assert_eq!(fb.size(), vec![80, 513]);
    assert_eq!(mel_frequencies(128, 0.0, 24000.0).len(), 128);
}

#[test]
fn energy_and_control_cleaning_smoke() {
    let sr = 48000i64;
    let t = 50i64;
    let wav = Tensor::randn([1, t * 480], (Kind::Float, Device::Cpu)) * 0.1;
    let (e_db, hf_db) = compute_energy_100hz(&wav, sr, t);
    assert_eq!(e_db.size(), vec![1, t]);
    assert_eq!(hf_db.size(), vec![1, t]);

    let f0 = Tensor::full([1, t], 220.0, (Kind::Float, Device::Cpu));
    let vuv = Tensor::full([1, t], 0.9, (Kind::Float, Device::Cpu));
    let cf0 = clean_source_f0(&f0);
    assert_eq!(cf0.size(), vec![1, t]);
    let (f0_c, vuv_c, e_c, hf_c) = clean_hsvc_controls(&f0, &vuv, &e_db, &hf_db, 3, true, 2);
    assert_eq!(f0_c.size(), vec![1, t]);
    assert_eq!(vuv_c.size(), vec![1, t]);
    assert_eq!(e_c.size(), vec![1, t]);
    assert_eq!(hf_c.size(), vec![1, t]);
}
