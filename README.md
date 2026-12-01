# HSVC — Harmonic-Spectral Voice Conversion

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Pretrained Weights](https://img.shields.io/badge/HuggingFace-HSVC--Base--48k__v2__21M-FFD21E.svg)](https://huggingface.co/IAHispano/HSVC-Base-48k_v2_21M)

**HSVC** (*Harmonic-Spectral Voice Conversion*) is a standalone, real-time-capable **48 kHz** voice conversion architecture and Python package developed by [IA Hispano](https://github.com/IAHispano) for [Applio](https://github.com/IAHispano/Applio) and third-party audio pipelines.

Instead of upsampling raw waveforms with transposed convolutions (`ConvTranspose1d`), HSVC synthesizes speech and singing directly in the **harmonic-spectral STFT domain** using tapered harmonic excitation, energy-gated glottal-synchronized noise, and 256-band spectral filtering with a cepstral phase prior.

---

## Highlights

- **Standalone Pip-Installable Package**: Zero Applio runtime dependency and zero `librosa` dependency — drop `hsvc` directly into any Python service, plugin, or training pipeline.
- **Multi-Rate Checkpoint Adaptation (`24k / 32k / 40k / 44.1k / 48k`)**: Near-constant frame durations and FFT bin spacing let one 48 kHz checkpoint synthesize at the listed rates without additional training.
- **Quiet Pauses**: The source and output use energy gating, and the released checkpoint disables additive STFT residuals. Measurements for digital silence, quiet speech, and live callbacks use separate protocols.
- **Real-Time Streaming Ready**: Bounded-lookahead ConvNeXt-FiLM backbone + phase-continuous overlap-add `HSVCStreamer`.
- **End-to-End CLI & Python API**: Voice conversion, batch conversion, streaming, FAISS `.index` retrieval, optional FFmpeg/DeepFilterNet3 cleanup + soft noise gate, single-speaker fine-tuning, multi-speaker pretraining, and checkpoint sample-rate conversion.
- **100% Applio Checkpoint Compatible**: `.pth` packages exported by `hsvc` load seamlessly in Applio (and vice versa).

---

## Installation

```bash
# Install directly from GitHub
pip install git+https://github.com/IAHispano/HSVC.git

# Or editable local install
git clone https://github.com/IAHispano/HSVC.git
cd HSVC
pip install -e .
```

Optional extras:

```bash
pip install -e ".[train]"   # TensorBoard & spectrogram/audio diagnostics
pip install -e ".[faiss]"   # FAISS feature retrieval (.index support)
pip install -e ".[all]"     # Training telemetry + FAISS
pip install -e ".[dev]"     # pytest
```

> **Note:** Install PyTorch (`torch` / `torchaudio`) with the CUDA / ROCm / CPU build appropriate for your hardware if you want GPU acceleration.

---

## Quickstart

### Python API (Zero-Shot / Multi-Speaker Inference)

Pretrained weights (`HSVC-Base-48k_v2_21M`), RMVPE, and ContentVec are downloaded and SHA-256 verified automatically into `~/.cache/hsvc` (override with `HSVC_CACHE_DIR`):

```python
from hsvc import HSVCPipeline

# Load official 48 kHz pretrained base model (or pass any local .pth checkpoint)
pipe = HSVCPipeline.from_pretrained("v2")  # or "v2-fp16" (41 MB)

# Inspect built-in pretrained speakers
print(pipe.list_speakers()[:10])

# Convert an audio file
pipe.convert_file(
    "input.wav",
    "output.wav",
    speaker_id="exp_ex01",   # speaker name or integer ID
    pitch_shift=0.0,         # semitones
    streaming=False,         # set True for bounded-context streaming
)
```

Zero-shot conversion at another sample rate (e.g. `32 kHz` or `40 kHz`) from the same 48 kHz checkpoint:

```python
pipe_32k = HSVCPipeline.from_pretrained("v2-fp16", target_sr=32000)
pipe_32k.convert_file("input.wav", "output_32k.wav", speaker_id="exp_ex01")
```

### Low-Level Generator & Streaming API

For custom engines (e.g., Applio Realtime, VST/AU hosts, or custom feature pipelines):

```python
from hsvc import HSVCGenerator, HSVCStreamer

model, speaker_map = HSVCGenerator.from_package("my_voice.pth", device="cuda", target_sr=48000)
streamer = HSVCStreamer(model, context_frames=60, lookahead_frames=2, device="cuda")

# Synthesize overlapping windows from features in 80 ms chunks (8 frames at 100 Hz)
wav = streamer.stream_full_features(
    content_100hz,   # [T, 768]
    f0_100hz,        # [T]
    vuv_conf,        # [T]
    energy_db,       # [T]
    hf_energy_db,    # [T]
    sid=0,
    chunk_frames=8,
)
```

---

## Command-Line Interface (`hsvc`)

### 1. Convert Audio (`hsvc infer`)

```bash
# Single file using official v2 pretrained base
hsvc infer --model v2 -i input.wav -o output.wav --speaker exp_ex01 --pitch 0

# Custom fine-tuned voice with soft noise gate and streaming
hsvc infer --model logs/my_voice/my_voice.pth -i input.wav -o out.wav \
  --noise-gate-db -50 --streaming

# Batch-convert an entire folder at 40 kHz
hsvc infer --model my_voice.pth -i ./inputs/ -o ./outputs/ --target-sr 40000

# List speakers in a checkpoint
hsvc infer --model v2 --list-speakers
```

HSVC controls high-note buzz, low-frequency rumble, and high-frequency transients
in the decoder during training and conversion. This works with `--streaming` and
existing checkpoints. Use `--no-reduce-artifacts` to compare with legacy synthesis.

### 2. Fine-Tune on Your Own Voice (`hsvc train`)

Put clean WAV/FLAC/OGG clips of your target voice in a folder and run:

```bash
hsvc train \
  --data-dir ./my_voice_clips \
  --model-name my_voice \
  --output-dir logs/my_voice \
  --steps 800 \
  --batch-size 6
```

`hsvc train` automatically:
1. Builds a manifest and extracts sharded compact int8+scale ContentVec + RMVPE features into `logs/my_voice/prepared/`.
2. Downloads and verifies `HSVC-Base-48k_v2_21M` (`v2`) and its `DualDomainDiscriminator` (`v2-disc`).
3. Freezes the GRL-purified content bottleneck to preserve speaker disentanglement while fine-tuning timbre and backbone.
4. Exports `logs/my_voice/my_voice.pth` (add `--fp16-export` for a ~41 MB FP16 checkpoint, or `--sample-rate 40000` to fine-tune natively at 40 kHz).

It also supports pre-extracted manifests (`--manifest` + `--feat-dir`), scratch training (`--from-scratch`), and Applio experiment directories (`--exp-dir logs/my_voice`).

### 3. Multi-Speaker / Multilingual Base Pretraining (`hsvc prepare` & `hsvc pretrain`)

Arrange audio as `<corpus>/<speaker>/*.flac` or `<corpus>/<domain>/<speaker>/*.flac` (domains starting with `singing` are balanced in the singing pool):

```bash
# Step 1: Build manifest and extract 256-bucket sharded int8+scale features
hsvc prepare \
  --dataset-dir /path/to/corpus \
  --manifest logs/pretrain/manifest.json \
  --feat-dir logs/pretrain/features \
  --holdout-speakers spk_eval_1,spk_eval_2

# Step 2: Run multi-speaker base pretraining (XLS-R sampling + GRL + hinged ContentVec anchor)
hsvc pretrain \
  --manifest logs/pretrain/manifest.json \
  --feat-dir logs/pretrain/features \
  --out-dir logs/pretrain/checkpoints \
  --export-prefix hsvc_base_48k_custom \
  --steps 150000 \
  --sampling-alpha 0.5 \
  --singing-ratio 0.25
```

### 4. Convert Sample Rate / Quantize to FP16 (`hsvc convert-sr`) & Inspect (`hsvc info`)

```bash
# Convert a 48 kHz checkpoint to 32 kHz FP16 without retraining
hsvc convert-sr --input my_voice.pth --output my_voice_32k_fp16.pth --target-sr 32000 --fp16

# Batch-export 32k, 40k, 44.1k, and 48k FP16 packages
hsvc convert-sr --input v2 --out-dir ./converted --rates 32000 40000 44100 48000 --fp16

# Inspect any HSVC checkpoint
hsvc info my_voice.pth
```

### 5. Pre-Download Weights (`hsvc download`)

```bash
hsvc download --all               # v2 generator + RMVPE + ContentVec
hsvc download --model v2 v2-fp16 v2-disc
```

---

## Architecture Overview

```text
ContentVec (50 Hz -> 100 Hz linear) ──► Speaker-Invariant Bottleneck (768 -> 256 -> 384)
                                                    │
F0 + VUV Conf + 10 ms Energy + HF Energy ──► Prosody Frontend (19-d Fourier/Dynamics)
                                                    │
                                     ┌──────────────▼──────────────┐
                                     │   Neural Timbre Memory Bank │  (16 prototypes/spk)
                                     └──────────────┬──────────────┘
                                                    │
                     100 Hz Bounded-Lookahead ConvNeXt-FiLM Backbone (8 blocks, 20 ms lookahead)
                                                    │
                     200 Hz Sub-Frame ConvNeXt-FiLM Refiner (4 blocks, 5 ms lookahead)
                                                    │
             ┌──────────────────────────────────────┴──────────────────────────────────────┐
             ▼                                                                             ▼
   Bandlimited Alias-Free Source                                             FreqCoord 2D Spectral Refiner
  • Aligned + golden-ratio phase-scattered pulses                           • 128-bin ERB + log/lin freq coords
  • Strictly energy-gated glottal-sync noise                                • 4 × 2D ConvNeXt-GLU FiLM blocks
             │                                                                             │
             └─────────────────────────► 256-Band Cepstral Prior ◄──────────────────────┘
                                          Complex Harmonic & Noise Filtering
                                                    │
                                   Silence-Gated 2048-pt iSTFT (48 kHz)
```

---

## Official Pretrained Checkpoints (`HSVC-Base-48k_v2_21M`)

Hosted at [IAHispano/HSVC-Base-48k_v2_21M](https://huggingface.co/IAHispano/HSVC-Base-48k_v2_21M) (trained on `729.80 h` across `597` speakers and singers in `15` languages):

| Variant | File | Size | SHA-256 |
|---|---|---|---|
| `v2` | `HSVC-Base-48k_v2_21M.pth` (FP32 Generator) | 82 MB | `8d3cbf8ea14377e404ccd84c0c7a470686371d5e223f86a1aed52dd77e3d467c` |
| `v2-fp16` | `HSVC-Base-48k_v2_21M_fp16.pth` (FP16 Generator) | 41 MB | `48943469f97206ea8cf72cba1ed48f228cd58f3a4aa3cb6459e31f5589bd20a1` |
| `v2-disc` | `HSVC-Base-48k_v2_21M_d.pth` (Discriminator) | 42 MB | `834deec81f2d7d28e5e800c43ce8f5602bd6291774d607c7b83c80758c2f132d` |

---

## Technical Report & Citation

A LaTeX technical report with signal-processing derivations, benchmark protocols, and evaluation limitations is included in [`paper/`](paper/) ([`HSVC_Technical_Report.pdf`](paper/HSVC_Technical_Report.pdf) and [`arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz)):

```bibtex
@misc{aznar2026hsvc,
  title={{HSVC}: Harmonic--Spectral Voice Conversion.
         Closed-Form Harmonic Excitation and Multi-Rate Synthesis from a Single {48 kHz} Checkpoint},
  author={Aznar, Pascal},
  year={2026},
  howpublished={AI Hispano Technical Report, \url{https://github.com/IAHispano/HSVC}}
}
```

---

## Related Projects

- **Applio**: [IAHispano/Applio](https://github.com/IAHispano/Applio) — WebUI & Realtime voice conversion studio integrating HSVC alongside RVC v2.
- **VC Benchmark**: [Applio benchmark harness](https://github.com/IAHispano/Applio/tree/ce22254e766227973e0012551dcac4d69663905a/tests/benchmark) — Objective voice conversion evaluation and reporting.

---

## License

MIT License — see [LICENSE](LICENSE).
