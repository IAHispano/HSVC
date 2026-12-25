//! Audio DSP helpers for HSVC: Slaney Mel scale/filterbank, 100 Hz energy extraction,
//! and noise-floor-aware control curve cleaning.

use tch::{Device, Kind, Tensor};

const F_SP: f64 = 200.0 / 3.0;
const MIN_LOG_HZ: f64 = 1000.0;
const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0

fn hz_to_mel_slaney(hz: f64) -> f64 {
    let logstep = 6.4_f64.ln() / 27.0;
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep
    } else {
        hz / F_SP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

/// Slaney-scale Mel center frequencies in Hz (`n_mels` points from `fmin` to `fmax`).
pub fn mel_frequencies(n_mels: usize, fmin: f64, fmax: f64) -> Vec<f64> {
    if n_mels == 0 {
        return Vec::new();
    }
    if n_mels == 1 {
        return vec![fmin];
    }
    let min_mel = hz_to_mel_slaney(fmin);
    let max_mel = hz_to_mel_slaney(fmax);
    let step = (max_mel - min_mel) / (n_mels - 1) as f64;
    (0..n_mels)
        .map(|i| mel_to_hz_slaney(min_mel + i as f64 * step))
        .collect()
}

/// Slaney-normalized triangular Mel filterbank `[n_mels, n_fft / 2 + 1]` matching `hsvc.audio.mel_filterbank`.
pub fn mel_filterbank(
    sr: i64,
    n_fft: i64,
    n_mels: i64,
    fmin: f64,
    fmax: f64,
    device: Device,
) -> Tensor {
    let n_bins = (n_fft / 2 + 1) as usize;
    let m = n_mels as usize;
    let mel_f = mel_frequencies(m + 2, fmin, fmax);
    let mut weights = vec![0.0f32; m * n_bins];
    for i in 0..m {
        let lo = mel_f[i];
        let mid = mel_f[i + 1];
        let hi = mel_f[i + 2];
        let enorm = 2.0 / (hi - lo);
        for b in 0..n_bins {
            let hz = b as f64 * sr as f64 / n_fft as f64;
            let lower = (hz - lo) / (mid - lo);
            let upper = (hi - hz) / (hi - mid);
            let w = lower.min(upper).max(0.0) as f32;
            weights[i * n_bins + b] = (f64::from(w) * enorm) as f32;
        }
    }
    Tensor::from_slice(&weights)
        .view([n_mels, n_bins as i64])
        .to_device(device)
}

/// Center-padded (`pad = n_fft / 2`, reflect mode) complex STFT matching PyTorch
/// `torch.stft(..., center=True, pad_mode="reflect", return_complex=True)` while remaining
/// compatible with LibTorch 2.11+ (`align_to_window` disallowed when `center=true`).
pub fn stft_reflect_center(
    wav: &Tensor,
    n_fft: i64,
    hop: i64,
    win_length: i64,
    window: &Tensor,
) -> Tensor {
    let pad = n_fft / 2;
    let padded = wav
        .to_kind(Kind::Float)
        .unsqueeze(1)
        .reflection_pad1d([pad, pad])
        .squeeze_dim(1);
    padded.stft(
        n_fft,
        hop,
        win_length,
        Some(window),
        false,
        true,
        true,
        false,
    )
}

/// Compute 100 Hz fullband `energy_db` and `>3 kHz` `hf_energy_db` `[B, n_frames]` on `wav`'s device.
pub fn compute_energy_100hz(wav: &Tensor, sr: i64, n_frames: i64) -> (Tensor, Tensor) {
    let _g = tch::no_grad_guard();
    let wav_f = if wav.dim() == 1 {
        wav.unsqueeze(0).to_kind(Kind::Float)
    } else {
        wav.to_kind(Kind::Float)
    };
    let dev = wav_f.device();
    let hop = (sr / 100).max(1);
    let win = hop * 2;
    let pad = hop / 2;
    let needed = (n_frames - 1) * hop + win;
    let right_pad = (needed - wav_f.size()[1] - pad + hop).max(0);
    let w_pad = wav_f.constant_pad_nd([pad, right_pad]);
    let frames = w_pad.unfold(-1, win, hop).narrow(1, 0, n_frames);
    let rms = (frames
        .pow_tensor_scalar(2.0)
        .mean_dim(-1, false, Kind::Float)
        + 1e-12)
        .sqrt();
    let energy_db = rms.clamp_min(1e-6).log10() * 20.0;

    let n_fft = if sr >= 32000 { 1024 } else { 512 };
    let win_stft = n_fft.min(win);
    let window = Tensor::hann_window(win_stft, (Kind::Float, dev));
    let spec_c = stft_reflect_center(&wav_f, n_fft, hop, win_stft, &window);
    let spec = spec_c.abs();
    let hf_bin = ((3000.0 * n_fft as f64) / sr as f64).round() as i64;
    let t_avail = spec.size()[2].min(n_frames);
    let mut hf_spec = spec
        .narrow(1, hf_bin, spec.size()[1] - hf_bin)
        .narrow(2, 0, t_avail);
    if t_avail < n_frames {
        hf_spec = hf_spec.replication_pad1d([0, n_frames - t_avail]);
    }
    let scale = n_fft as f64 / 2.0;
    let win_norm = (win_stft as f64 / n_fft as f64) / (960.0 / 1024.0);
    let bw_ratio = (sr as f64 / n_fft as f64) / (48000.0 / 1024.0);
    let hf_power = (hf_spec / scale)
        .pow_tensor_scalar(2.0)
        .sum_dim_intlist(1, false, Kind::Float)
        * (bw_ratio / (449.0 * win_norm * win_norm));
    let hf_rms = (hf_power + 1e-12).sqrt();
    let hf_energy_db = hf_rms.clamp_min(1e-6).log10() * 20.0;
    (energy_db, hf_energy_db)
}

/// Clean 100 Hz HSVC control curves (active-RMS calibration, hysteresis voicing floor,
/// morphological blip removal, and 1..2 frame unvoiced dropout bridging).
pub fn clean_hsvc_controls(
    f0_100hz: &Tensor,
    vuv_conf: &Tensor,
    energy_db: &Tensor,
    hf_energy_db: &Tensor,
    min_voiced_frames: i64,
    calibrate_quiet: bool,
    max_gap_frames: usize,
) -> (Tensor, Tensor, Tensor, Tensor) {
    let _g = tch::no_grad_guard();
    let mut f0 = f0_100hz.to_kind(Kind::Float).copy();
    let mut vuv = vuv_conf.to_kind(Kind::Float).clamp(0.0, 1.0);
    let mut e_db = energy_db.to_kind(Kind::Float).copy();
    let mut hf_db = hf_energy_db.to_kind(Kind::Float).copy();
    let dev = f0.device();
    let (b_sz, t_len) = f0.size2().expect("expected [B, T] controls");

    if calibrate_quiet && t_len >= 16 {
        let q98 = Tensor::from(0.98_f32).to_device(dev);
        let q10 = Tensor::from(0.10_f32).to_device(dev);
        let p98 = e_db.quantile(&q98, -1, true, "linear");
        let p10 = e_db.quantile(&q10, -1, true, "linear");
        let voiced_frac = f0
            .gt(1.0)
            .logical_and(&vuv.ge(0.30))
            .to_kind(Kind::Float)
            .mean_dim(-1, true, Kind::Float);
        let dynamic_voice = p98.gt(-68.0).logical_and(&(&p98 - &p10).gt(12.0));
        let sustained_voice = p98.gt(-58.0).logical_and(&voiced_frac.gt(0.20));
        let active_voice = dynamic_voice.logical_or(&sustained_voice);

        let act_mask = e_db.ge_tensor(&(&p98 - 22.0)).logical_and(&e_db.gt(-68.0));
        let lin_p = (&e_db * (10.0_f64.ln() / 10.0))
            .exp()
            .where_self(&act_mask, &Tensor::zeros_like(&e_db));
        let act_count = act_mask
            .to_kind(Kind::Float)
            .sum_dim_intlist(-1, true, Kind::Float)
            .clamp_min(1.0);
        let act_rms_db = (lin_p.sum_dim_intlist(-1, true, Kind::Float) / act_count)
            .clamp_min(1e-12)
            .log10()
            * 10.0;
        let raw_gain = (-&act_rms_db - 17.5).clamp(-10.0, 42.0);
        let headroom_cap = (-&p98 - 10.5).clamp(-10.0, 42.0);
        let raw_gain = raw_gain.minimum(&headroom_cap);
        let gain_db = raw_gain.where_self(&active_voice, &Tensor::zeros_like(&p98));
        let has_room_noise = dynamic_voice
            .logical_and(&p10.gt(-70.0))
            .logical_and(&gain_db.gt(0.0));
        let above_floor = ((&e_db - (&p10 + 6.0)) / 3.5).sigmoid();
        let frame_gain = (&gain_db * above_floor).where_self(&has_room_noise, &gain_db);
        e_db = (&e_db + &frame_gain).clamp(-100.0, 0.0);
        hf_db = (&hf_db + &frame_gain).clamp(-100.0, 0.0);
    }

    let active_peak = if t_len >= 8 {
        let q98 = Tensor::from(0.98_f32).to_device(dev);
        e_db.quantile(&q98, -1, true, "linear")
    } else {
        e_db.amax([-1], true)
    };
    let voice_floor_db = (active_peak - 34.0).clamp(-58.0, -42.0);
    let voiced_raw = f0.gt(1.0);
    let low_e = e_db.lt_tensor(&voice_floor_db);
    let weak_near_floor = e_db
        .lt_tensor(&(&voice_floor_db + 8.0))
        .logical_and(&vuv.lt(0.20));
    let strong_voiced = voiced_raw.logical_and(&low_e.logical_or(&weak_near_floor).logical_not());

    let tail_floor_db = (&voice_floor_db - 8.0).clamp_min(-58.0);
    let cand_tail = voiced_raw
        .logical_and(&e_db.ge_tensor(&tail_floor_db))
        .logical_and(&vuv.ge(0.08));
    let mut keep_voiced = strong_voiced;

    if t_len > 1 {
        let log_f0 = f0.clamp_min(1.0).log2();
        let step_ok = (log_f0.narrow(1, 1, t_len - 1) - log_f0.narrow(1, 0, t_len - 1))
            .abs()
            .le(2.5 / 12.0);
        let false_col = Tensor::zeros([b_sz, 1], (Kind::Bool, dev));
        for _ in 0..4 {
            let fwd = Tensor::cat(
                &[
                    &false_col,
                    &keep_voiced.narrow(1, 0, t_len - 1).logical_and(&step_ok),
                ],
                1,
            );
            let bwd = Tensor::cat(
                &[
                    &keep_voiced.narrow(1, 1, t_len - 1).logical_and(&step_ok),
                    &false_col,
                ],
                1,
            );
            keep_voiced = keep_voiced.logical_or(&cand_tail.logical_and(&fwd.logical_or(&bwd)));
        }
    }

    let zeros = Tensor::zeros_like(&f0);
    f0 = f0.where_self(&keep_voiced, &zeros);
    vuv = vuv.where_self(&keep_voiced, &zeros);

    if min_voiced_frames >= 2 && t_len >= min_voiced_frames {
        let k = min_voiced_frames;
        let voiced = f0.gt(1.0).to_kind(Kind::Float).unsqueeze(1);
        let runs = voiced
            .avg_pool1d([k], [1], [0], false, true)
            .gt(1.0 - 1e-4)
            .to_kind(Kind::Float);
        let keep = runs
            .constant_pad_nd([k - 1, k - 1])
            .max_pool1d([k], [1], [0], [1], false)
            .squeeze_dim(1)
            .gt(0.5);
        f0 = f0.where_self(&keep, &zeros);
        vuv = vuv.where_self(&keep, &zeros);
    }

    if max_gap_frames >= 1 && (t_len as usize) >= max_gap_frames + 2 {
        let t_u = t_len as usize;
        for b in 0..b_sz {
            let mut f0_v: Vec<f32> = Vec::try_from(f0.get(b).to_device(Device::Cpu)).unwrap();
            let mut vuv_v: Vec<f32> = Vec::try_from(vuv.get(b).to_device(Device::Cpu)).unwrap();
            let e_v: Vec<f32> = Vec::try_from(e_db.get(b).to_device(Device::Cpu)).unwrap();
            let tf_b = f64::try_from(tail_floor_db.get(b).get(0)).unwrap() as f32;
            let mut changed = false;
            let mut i = 0;
            while i < t_u {
                if f0_v[i] <= 1.0 {
                    let mut j = i;
                    while j < t_u && f0_v[j] <= 1.0 {
                        j += 1;
                    }
                    let gap = j - i;
                    if gap >= 1 && gap <= max_gap_frames && i > 0 && j < t_u {
                        let (f_l, f_r) = (f0_v[i - 1], f0_v[j]);
                        let (vl, vr) = (vuv_v[i - 1], vuv_v[j]);
                        let semitones = (12.0 * (f_r.max(1.0) / f_l.max(1.0)).log2()).abs();
                        let edge_e = e_v[i - 1].min(e_v[j]);
                        let min_gap_e = e_v[i..j].iter().copied().fold(f32::INFINITY, f32::min);
                        if vl.min(vr) >= 0.20
                            && semitones <= 3.0
                            && (edge_e - min_gap_e) <= 8.0
                            && min_gap_e >= tf_b
                        {
                            let (lf_l, lf_r) = (f_l.log2(), f_r.log2());
                            for g in 0..gap {
                                let alpha = (g + 1) as f32 / (gap + 1) as f32;
                                f0_v[i + g] = 2.0_f32.powf(lf_l * (1.0 - alpha) + lf_r * alpha);
                                vuv_v[i + g] =
                                    vuv_v[i + g].max(0.65 * (vl * (1.0 - alpha) + vr * alpha));
                            }
                            changed = true;
                        }
                    }
                    i = j;
                } else {
                    i += 1;
                }
            }
            if changed {
                let f_t = Tensor::from_slice(&f0_v).to_device(dev);
                let v_t = Tensor::from_slice(&vuv_v).to_device(dev);
                f0.get(b).copy_(&f_t);
                vuv.get(b).copy_(&v_t);
            }
        }
    }

    (f0, vuv, e_db, hf_db)
}
