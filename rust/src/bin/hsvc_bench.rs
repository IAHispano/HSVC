//! Benchmark & parity verification binary for the standalone Rust HSVC engine.
//!
//! Usage:
//!   hsvc_bench <hsvc_v5.pth> [ref_encoder.pth] [--device cuda|cpu] [--parity-dir <dir>]

use anyhow::{Context, Result};
use hsvc::{HsvcGenerator, HsvcReferenceEncoder, HsvcStreamer};
use std::path::PathBuf;
use std::time::Instant;
use tch::{Device, Kind, Tensor};

fn read_f32_bin(path: &std::path::Path, shape: &[i64], dev: Device) -> Result<Tensor> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let vals: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok(Tensor::from_slice(&vals).view(shape).to_device(dev))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: {} <hsvc.pth> [--ref-encoder <ref.pth>] [--device cuda|cpu] [--parity-dir <dir>]",
            args[0]
        );
        std::process::exit(1);
    }
    let model_path = PathBuf::from(&args[1]);
    let mut ref_path: Option<PathBuf> = None;
    let mut dev_arg = "auto".to_string();
    let mut parity_dir: Option<PathBuf> = None;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--ref-encoder" => {
                ref_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--device" => {
                dev_arg = args[i + 1].clone();
                i += 2;
            }
            "--parity-dir" => {
                parity_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let device = match dev_arg.as_str() {
        "cpu" => Device::Cpu,
        "cuda" => Device::Cuda(0),
        _ => {
            if tch::Cuda::is_available() {
                Device::Cuda(0)
            } else {
                Device::Cpu
            }
        }
    };

    let t0 = Instant::now();
    let mut model = HsvcGenerator::from_package(&model_path, device, None)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[hsvc-rs] Loaded {} on {:?} in {:.1} ms | sr={} Hz | speakers={} | embedder={} | causal_norm={} | soft_limiter={}",
        model_path.display(),
        device,
        load_ms,
        model.config.sample_rate,
        model.config.num_speakers,
        model.config.embedder_model,
        model.config.spec_2d_causal_norm,
        model.config.use_soft_limiter
    );

    if let Some(pdir) = &parity_dir {
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(pdir.join("meta.json"))?)?;
        let t_frames = meta["t_frames"].as_i64().unwrap();
        let samples = meta["samples"].as_i64().unwrap();
        let sid_val = meta["sid"].as_i64().unwrap();
        let content = read_f32_bin(&pdir.join("content.bin"), &[1, t_frames, 768], device)?;
        let f0 = read_f32_bin(&pdir.join("f0.bin"), &[1, t_frames], device)?;
        let vuv = read_f32_bin(&pdir.join("vuv.bin"), &[1, t_frames], device)?;
        let e_db = read_f32_bin(&pdir.join("e_db.bin"), &[1, t_frames], device)?;
        let hf_db = read_f32_bin(&pdir.join("hf_db.bin"), &[1, t_frames], device)?;
        let noise = read_f32_bin(&pdir.join("noise.bin"), &[1, samples], device)?;
        let py_out = read_f32_bin(&pdir.join("py_out.bin"), &[1, 1, samples], device)?;
        let sid = Tensor::from_slice(&[sid_val]).to_device(device);

        let (rs_out, _) = model.forward(
            &content,
            &f0,
            &vuv,
            &e_db,
            &hf_db,
            &sid,
            None,
            1.0,
            None,
            None,
            Some(&noise),
            true,
        );
        let diff = (&rs_out - &py_out).abs();
        let max_err = f64::try_from(diff.max())?;
        let mean_err = f64::try_from(diff.mean(Kind::Float))?;
        let rms_err = f64::try_from(diff.square().mean(Kind::Float).sqrt())?;
        let py_flat = py_out.view([-1]);
        let rs_flat = rs_out.view([-1]);
        let cos = f64::try_from(
            (&py_flat * &rs_flat).sum(Kind::Float)
                / (py_flat.norm() * rs_flat.norm()).clamp_min(1e-12),
        )?;
        println!(
            "[PARITY Generator] max_abs={:.2e} | mean_abs={:.2e} | rms={:.2e} | cos={:.8}",
            max_err, mean_err, rms_err, cos
        );

        if let Some(rp) = &ref_path {
            let ref_enc = HsvcReferenceEncoder::from_package(rp, device)?;
            let ref_n = meta["ref_samples"].as_i64().unwrap();
            let ref_wav = read_f32_bin(&pdir.join("ref_wav.bin"), &[1, ref_n], device)?;
            let py_g = read_f32_bin(&pdir.join("py_ref_g.bin"), &[1, 256], device)?;
            let py_p = read_f32_bin(&pdir.join("py_ref_p.bin"), &[1, 16, 256], device)?;
            let (rs_g, rs_p) = ref_enc.forward(&ref_wav);
            let g_err = f64::try_from((&rs_g - &py_g).abs().max())?;
            let p_err = f64::try_from((&rs_p - &py_p).abs().max())?;
            println!(
                "[PARITY RefEncoder] global_max_abs={:.2e} | protos_max_abs={:.2e}",
                g_err, p_err
            );
        }
    }

    // Speed benchmark: 10.0 s (1000 frames @ 48 kHz) offline + 80 ms causal streaming
    let t_frames = 1000i64;
    let c = Tensor::randn([1, t_frames, 768], (Kind::Float, device));
    let f0 = Tensor::full([1, t_frames], 220.0, (Kind::Float, device));
    let vuv = Tensor::ones([1, t_frames], (Kind::Float, device));
    let e_db = Tensor::full([1, t_frames], -18.0, (Kind::Float, device));
    let hf_db = Tensor::full([1, t_frames], -28.0, (Kind::Float, device));
    let sid = Tensor::from_slice(&[0i64]).to_device(device);

    // Warmup
    for _ in 0..3 {
        let _ = model.forward(
            &c, &f0, &vuv, &e_db, &hf_db, &sid, None, 1.0, None, None, None, true,
        );
    }
    if device.is_cuda() {
        tch::Cuda::synchronize(0);
    }

    let rounds = 10;
    let mut times_ms = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let ts = Instant::now();
        let _ = model.forward(
            &c, &f0, &vuv, &e_db, &hf_db, &sid, None, 1.0, None, None, None, true,
        );
        if device.is_cuda() {
            tch::Cuda::synchronize(0);
        }
        times_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_ms = times_ms[rounds / 2];
    println!(
        "[BENCH Offline 10s Generator] median={:.2} ms ({:.1}x RT)",
        med_ms,
        10000.0 / med_ms
    );

    // Streaming benchmark: 2.0 s audio in 80 ms chunks (context=60, lookahead=2)
    let streamer = HsvcStreamer::new(&model, 60, 2, model.config.hop_dec as usize);
    let c2 = c.narrow(1, 0, 200);
    let f02 = f0.narrow(1, 0, 200);
    let vuv2 = vuv.narrow(1, 0, 200);
    let e2 = e_db.narrow(1, 0, 200);
    let hf2 = hf_db.narrow(1, 0, 200);
    let _ = streamer.stream_features(&c2, &f02, &vuv2, &e2, &hf2, 0, 8, 1.0, None, true);
    if device.is_cuda() {
        tch::Cuda::synchronize(0);
    }
    let ts = Instant::now();
    let out_s = streamer.stream_features(&c2, &f02, &vuv2, &e2, &hf2, 0, 8, 1.0, None, true);
    if device.is_cuda() {
        tch::Cuda::synchronize(0);
    }
    let stream_ms = ts.elapsed().as_secs_f64() * 1000.0;
    let n_chunks = 25.0; // 200 / 8
    println!(
        "[BENCH Stream 80ms] 2.0s ({} samples) in {:.1} ms -> {:.2} ms/chunk ({:.1}x RT)",
        out_s.len(),
        stream_ms,
        stream_ms / n_chunks,
        2000.0 / stream_ms
    );

    // Multi-rate adaptation smoke check (48k -> 24k -> 44.1k -> 48k)
    for sr in [24000i64, 44100, 48000] {
        model.adapt_sample_rate(sr)?;
        let (y, _) = model.forward(
            &c.narrow(1, 0, 20),
            &f0.narrow(1, 0, 20),
            &vuv.narrow(1, 0, 20),
            &e_db.narrow(1, 0, 20),
            &hf_db.narrow(1, 0, 20),
            &sid,
            None,
            1.0,
            None,
            None,
            None,
            true,
        );
        let expected = 20 * (sr as f64 / 100.0).round() as i64;
        assert_eq!(y.size(), vec![1, 1, expected]);
    }
    println!("[CHECK Multi-SR 24k/44.1k/48k] OK");
    Ok(())
}
