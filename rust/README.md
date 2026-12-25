# `hsvc` — Native Rust Engine for HSVC V5

Standalone Rust implementation of the **HSVC V5** 48 kHz causal harmonic-spectral voice conversion generator, one-shot `HSVCReferenceEncoder`, multi-rate bandwidth adapter (`16–48 kHz`), control-signal cleaner, and stateful 80 ms causal streaming engine (`HsvcStreamer`).

Directly loads standard HSVC `.pth` checkpoints (PyTorch ZIP + pickle reader in pure Rust) with zero Python runtime required at inference time.

## Verified Numerical Parity & Benchmarks

Measured against the official Python PyTorch implementation on `HSVC-Base-48k_v5_21M.pth` (`21.8M` params, `spin-v2`, `CausalFreqGroupNorm`, exact-linear soft limiter) and `HSVC-Base-48k_v5_21M_ref_encoder.pth` (`2.62M` params) on an RTX 3060 Ti (8 GB) + LibTorch 2.11:

| Target | Generator `max_abs` / `cos` vs Python | RefEncoder `max_abs` | 10 s Offline (48 kHz) | 80 ms Causal Stream (48 kHz) | Checkpoint Load |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CUDA (RTX 3060 Ti)** | `4.87e-5` / `0.99999994` | `4.59e-6` | **`75.8 ms` (`131.9× RT`)** | **`8.56 ms/chunk` (`9.3× RT`)** | `180 ms` |
| **CPU (x86_64)** | `1.04e-4` / `1.000000` | `4.97e-5` | **`1,711 ms` (`5.8× RT`)** | **`58.9 ms/chunk` (`1.4× RT`)** | `44 ms` |

Multi-rate adaptation (`48 kHz → 24 kHz → 44.1 kHz → 48 kHz`) is verified out of the box from a single 48 kHz checkpoint.

## Building & Testing

`hsvc` links against LibTorch via [`tch` 0.24](https://crates.io/crates/tch). Point `LIBTORCH` to a LibTorch installation or activate a Python environment with PyTorch (`LIBTORCH_USE_PYTORCH=1`, set by default in `.cargo/config.toml`):

```bash
cd rust
cargo test --release
cargo run --release --bin hsvc_bench -- /path/to/HSVC-Base-48k_v5_21M.pth \
  --ref-encoder /path/to/HSVC-Base-48k_v5_21M_ref_encoder.pth \
  --device cuda
```

## Library Usage

```rust
use hsvc::{HsvcGenerator, HsvcReferenceEncoder, HsvcStreamer, is_hsvc_checkpoint};
use tch::Device;

let device = Device::cuda_if_available();
assert!(is_hsvc_checkpoint("HSVC-Base-48k_v5_21M.pth")?);

let mut generator = HsvcGenerator::from_package("HSVC-Base-48k_v5_21M.pth", device, None)?;
let ref_encoder = HsvcReferenceEncoder::from_package("HSVC-Base-48k_v5_21M_ref_encoder.pth", device)?;
let ref_timbre = ref_encoder.forward(&ref_wav_48k);

// Offline synthesis or 80 ms causal streaming:
let streamer = HsvcStreamer::new(&generator, 60, 2, generator.config.hop_dec as usize);
let wav = streamer.stream_features(
    &content_100hz, &f0_100hz, &vuv_conf, &energy_db, &hf_energy_db,
    0, 8, 1.0, Some(&ref_timbre), true,
);
```

## Modules

- `config` — `HsvcConfig`, `RefEncoderConfig`, continuous `16–48 kHz` multi-rate STFT/hop/ERB parameter scaling
- `checkpoint` — pure-Rust PyTorch ZIP/pickle `.pth` inspector (`is_hsvc_checkpoint`) and tensor loader (`load_pth_package`) supporting FP32/FP16/BF16 checkpoints
- `audio` — reflect-centered STFT, 100 Hz broadband + >3 kHz HF energy extractor, Slaney mel filterbank, `clean_hsvc_controls`, exact-linear `soft_headroom_limit`
- `source` — closed-form raised-cosine `BandlimitedSourceGenerator` (arbitrary partial count in O(1) trigonometric ops)
- `spectral` — ERB log-frequency filterbank, cepstral minimum-phase prior, `CausalFreqGroupNorm`, `Spec2D` residual blocks, `StreamingConvNeXtFiLMBlock`, `stabilize_harmonic_log_envelope`, `synthesis_artifact_gains`, `taper_excess_upper_noise`
- `model` — `HsvcGenerator` (full V5 + legacy v4.1 compatibility) and `HsvcReferenceEncoder` (One-Shot / vocal-color timbre extraction)
- `streaming` — stateful `HsvcStreamer` with phase continuity, shared noise continuity, and Hann crossfading
