//! Phase-continuous 80 ms causal streaming engine for HSVC in Rust.

use crate::model::HsvcGenerator;
use crate::source::{clean_source_f0, upsample_source_f0};
use std::f32::consts::PI;
use tch::{Device, Kind, Tensor};

pub struct HsvcStreamer<'a> {
    pub model: &'a HsvcGenerator,
    pub context_frames: i64,
    pub lookahead_frames: i64,
    pub crossfade_samples: usize,
    fade_in: Vec<f32>,
    fade_out: Vec<f32>,
}

impl<'a> HsvcStreamer<'a> {
    pub fn new(
        model: &'a HsvcGenerator,
        context_frames: i64,
        lookahead_frames: i64,
        crossfade_samples: usize,
    ) -> Self {
        let mut fade_in = Vec::with_capacity(crossfade_samples);
        let mut fade_out = Vec::with_capacity(crossfade_samples);
        let denom = (crossfade_samples.saturating_sub(1)).max(1) as f32;
        for i in 0..crossfade_samples {
            let x = i as f32 / denom;
            let fi = 0.5 * (1.0 - (PI * x).cos());
            fade_in.push(fi);
            fade_out.push(1.0 - fi);
        }
        Self {
            model,
            context_frames,
            lookahead_frames,
            crossfade_samples,
            fade_in,
            fade_out,
        }
    }

    /// Stream pre-extracted 100 Hz features chunk-by-chunk with float64 harmonic phase continuity,
    /// shared overlap-window white noise, and raised-cosine crossfading.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_features(
        &self,
        content_100hz: &Tensor,
        f0_100hz: &Tensor,
        vuv_conf: &Tensor,
        energy_db: &Tensor,
        hf_energy_db: &Tensor,
        sid: i64,
        chunk_frames: i64,
        noise_scale: f64,
        ref_timbre: Option<(&Tensor, &Tensor)>,
        reduce_artifacts: bool,
    ) -> Vec<f32> {
        let _g = tch::no_grad_guard();
        let dev = self.model.device;
        let hop_in = self.model.config.hop_in;
        let sr = self.model.config.sample_rate as f64;
        let t_total = content_100hz.size()[1];

        let c_all = content_100hz.to_device(dev).to_kind(Kind::Float);
        let f0_all = f0_100hz.to_device(dev).to_kind(Kind::Float);
        let vuv_all = vuv_conf.to_device(dev).to_kind(Kind::Float);
        let e_all = energy_db.to_device(dev).to_kind(Kind::Float);
        let hf_all = hf_energy_db.to_device(dev).to_kind(Kind::Float);
        let sid_t = Tensor::from_slice(&[sid]).to_device(dev);

        let clean_f0 = clean_source_f0(&f0_all);
        let mut init_turns = Tensor::zeros([1, 1], (Kind::Double, dev));
        let mut source_noise = Tensor::empty([1, 0], (Kind::Float, dev));
        let mut noise_start: i64 = 0;

        let mut output = Vec::with_capacity((t_total * hop_in) as usize);
        let mut prev_tail: Option<Vec<f32>> = None;
        let extra_tail_frames: i64 = 1;

        let mut pos: i64 = 0;
        while pos < t_total {
            let chunk_end = (pos + chunk_frames).min(t_total);
            let win_start = (pos - self.context_frames).max(0);
            let win_end = (chunk_end + self.lookahead_frames + extra_tail_frames).min(t_total);
            let win_len = win_end - win_start;

            let halo_start = (win_start - 1).max(0);
            let halo_end = (win_end + 1).min(t_total);
            let pitch = upsample_source_f0(
                &clean_f0.narrow(1, halo_start, halo_end - halo_start),
                hop_in,
            );
            let offset = (win_start - halo_start) * hop_in;
            let window_samples = win_len * hop_in;
            let source_f0_sr = pitch.narrow(1, offset, window_samples);

            let drop_n = (win_start - noise_start) * hop_in;
            let keep_n = (source_noise.size()[1] - drop_n).max(0);
            source_noise = if keep_n > 0 {
                source_noise.narrow(1, drop_n, keep_n)
            } else {
                Tensor::empty([1, 0], (Kind::Float, dev))
            };
            let new_samples = window_samples - source_noise.size()[1];
            if new_samples > 0 {
                let new_noise = Tensor::randn([1, new_samples], (Kind::Float, dev));
                source_noise = Tensor::cat(&[&source_noise, &new_noise], -1);
            }
            noise_start = win_start;

            let (wav_win_t, _) = self.model.forward(
                &c_all.narrow(1, win_start, win_len),
                &f0_all.narrow(1, win_start, win_len),
                &vuv_all.narrow(1, win_start, win_len),
                &e_all.narrow(1, win_start, win_len),
                &hf_all.narrow(1, win_start, win_len),
                &sid_t,
                Some(&init_turns),
                noise_scale,
                ref_timbre,
                Some(&source_f0_sr),
                Some(&source_noise),
                reduce_artifacts,
            );
            let wav_win: Vec<f32> =
                Vec::try_from(wav_win_t.view([-1]).to_device(Device::Cpu)).unwrap();

            let next_start = (chunk_end - self.context_frames).max(0);
            let advance = (next_start - win_start) * hop_in;
            if advance > 0 {
                let cycles = source_f0_sr
                    .narrow(1, 0, advance)
                    .to_kind(Kind::Double)
                    .sum_dim_intlist(1, true, Kind::Double);
                init_turns = (&init_turns + cycles / sr).remainder(1.0);
            }

            let local_start = ((pos - win_start) * hop_in) as usize;
            let local_end = ((chunk_end - win_start) * hop_in) as usize;
            let mut seg = wav_win[local_start..local_end].to_vec();
            let cf = self.crossfade_samples;
            let next_tail = if local_end + cf <= wav_win.len() {
                Some(wav_win[local_end..local_end + cf].to_vec())
            } else {
                None
            };

            if let Some(ref pt) = prev_tail
                && pt.len() == cf
                && seg.len() >= cf
            {
                for i in 0..cf {
                    seg[i] = pt[i] * self.fade_out[i] + seg[i] * self.fade_in[i];
                }
            }
            output.extend_from_slice(&seg);
            prev_tail = next_tail;
            pos = chunk_end;
        }
        for s in &mut output {
            *s = s.clamp(-1.0, 1.0);
        }
        output
    }
}
