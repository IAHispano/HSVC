# HSVC — Harmonic-Spectral Voice Conversion

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E.svg)](https://huggingface.co/IAHispano/HSVC-Base-48k_v4.1_21M)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-PDF-B31B1B.svg)](paper/HSVC_Technical_Report.pdf)

**A harmonic-spectral architecture for speech and singing voice conversion, with native 48 kHz synthesis, multi-rate checkpoint adaptation, and windowed feature streaming.**

> **Current release: HSVC v4.1.1** (`48000_v4_spec`): `Spec2D` harmonic-spectral vocoder with an exact-linear soft limiter, a 12-head SAN discriminator, harmonic contrast losses, domain-invariant single-speaker fine-tuning, and active-RMS loudness calibration. The base checkpoint scores **69.9 ± 1.0 VC** on `vc-benchmark` (**+5.1 dB brighter** 8–20 kHz than v3), and 100-epoch `p225` fine-tuning (13 min on RTX 3060 Ti) outperforms 200-epoch RVC v2 (44 min) in English/Spanish WER, pitch tracking across all cohorts, singing loudness stability, silence floor (−240 vs. −52.8 dBFS), and 8× faster offline / 10.1 ms real-time streaming synthesis.

Developed by [AI Hispano](https://github.com/IAHispano) for [Applio](https://github.com/IAHispano/Applio), HSVC is also available as a standalone Python package for research, training, and integration into custom audio pipelines.

HSVC replaces transposed-convolution waveform upsampling with a harmonic-plus-noise source and learned complex spectral filters. Its closed-form raised-cosine harmonic excitation has computational cost independent of the number of partials for a fixed number of phase classes. A precomputed cepstral phase prior and inverse STFT complete the synthesis pipeline.

[Technical report](paper/HSVC_Technical_Report.pdf) · [Pretrained models](https://huggingface.co/IAHispano/HSVC-Base-48k_v4.1_21M) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Citation](#citation)

## At a glance

| | HSVC Base v4.1 (default) |
| :--- | :--- |
| Config | `48000_v4_spec` (`Spec2D` + soft limiter + 12-head SAN) |
| Native sample rate | 48 kHz |
| Evaluated output rates | 32, 40, 44.1, and 48 kHz |
| Generator parameters | 21.80M |
| Discriminator parameters | 5.06M (12-head `MultiDomainSANDiscriminator`) |
| Released training checkpoint | 15k steps, warm-started from v3 (350k) |
| Generator checkpoint size | 83.2 MiB (FP32) / 41.7 MiB (FP16) |
| VC Score (`vc-benchmark`) | 69.9 ± 1.0 (15–1 Holm–Bonferroni wins–losses) |
| Speed / VRAM (RTX 3060 Ti) | 81.7× RT offline (1,631 MB) · 10.2 ms per 80 ms chunk (979 MB) |
| Training audio | 729.80 hours |
| Training speaker IDs | 597 |
| Languages | 15 |
| Interfaces | Python API and CLI |
| Source code license | MIT |

## Features

- **Closed-form harmonic excitation** — exact raised-cosine-tapered harmonic sum in real arithmetic, with cost independent of partial count for a fixed number of phase classes; learned complex harmonic and noise filtering.
- **Multi-rate inference from a single checkpoint** — adapt the 48 kHz model to supported sample rates without additional training, while maintaining near-constant frame durations and FFT-bin spacing.
- **Streaming support** — overlapping feature windows, shared oscillator phase and noise, and crossfaded synthesis through `HSVCStreamer`.
- **Silence-aware decoding** — energy gating at the excitation, filtered spectrum, and output; additive STFT residuals are disabled in the released checkpoint.
- **Standalone integration** — no Applio runtime or `librosa` dependency. Supports HSVC `.pth` checkpoints shared with Applio.
- **End-to-end workflows** — file and batch conversion, optional FAISS retrieval, FFmpeg/DeepFilterNet3 cleanup, soft noise gating, single-speaker fine-tuning, multilingual pretraining, and checkpoint conversion.
- **Exact-linear soft limiter** — `soft_headroom_limit` passes audio unchanged below ±0.85 and soft-clips smoothly up to ±0.995, which replaces the old global `tanh`.
- **12-head SAN discriminator** — 5.06M parameters across waveform, compressed-STFT, HF-phase, and Hilbert-envelope branches, 54% smaller than the v3 discriminator.
- **Unified Voice-to-Voice, One-Shot (Offline & Real-Time), and Multilingual TTS (`hsvc.tts`)** — includes stateful incremental streaming (`HSVCStreamer.stream_chunk`), cached zero-overhead one-shot timbre conversion (`hsvc oneshot`), and `HSTTS` (`hsvc.tts`, an OT-CFM multilingual TTS front-end that drives any frozen HSVC voice checkpoint at 48 kHz).

## Unified Harmonic-Spectral Ecosystem

`HSVC` is a unified foundation with three modes sharing one 48 kHz Harmonic-Spectral decoder (while keeping the standalone neural vocoder in its own repo):

| Component | Package / Repo | Modes | Notes |
| :--- | :--- | :--- | :--- |
| **HSVC Voice-to-Voice** | `hsvc.vc` (`hsvc infer`) | Offline + real-time streaming | Fixed/fine-tuned speakers, `HSVCStreamer.stream_chunk` |
| **HSVC One-Shot** | `hsvc.vc` (`hsvc oneshot`) | Offline + real-time streaming | 3–30 s reference via `HSVCReferenceEncoder`; zero per-frame latency once cached or injected |
| **HSTTS** | `hsvc.tts` (`hsvc tts`, `hsvc train-tts`) | Trained voices, one-shot, & Style LoRA | 15-language Matcha-style OT-CFM predicting HSVC's `256-d` `z_content` + 4 prosody channels at 50 Hz (`small 6.00M` / `base 16.26M`, `0.45 MB` Style LoRA) |
| **Vocoder DSP Core** | `hsvc.vocoder` | Shared harmonic-spectral core | Closed-form $O(C)$ excitation, learned complex filters, discriminators & losses |
| **HSVocoder (Standalone)** | [IAHispano/HSVocoder](https://github.com/IAHispano/HSVocoder) | Dual-mode mel / mel+F0 neural vocoder | Separate standalone repository for mel-to-waveform neural vocoding |

Package layout inside `hsvc/`:

```text
hsvc/
├── vc/         # Voice conversion (model, pipeline, real-time streaming, one-shot encoder, training)
├── tts/        # Multilingual flow-matching TTS (HSTTS, MAS, 15-language tokenizer, Style LoRA)
├── vocoder/    # Shared harmonic-spectral DSP core (source, spectral filters, losses, discriminators)
└── configs/    # Shared model and TTS preset JSONs
```

### One-Shot Voice Conversion (Offline & Real-Time)

```bash
# Offline one-shot conversion
hsvc oneshot --model v4.1 --ref-encoder ref_enc.pth -r target_ref.wav -i input.wav -o out.wav

# Real-time chunked streaming one-shot conversion
hsvc oneshot --model v4.1 --ref-encoder ref_enc.pth -r target_ref.wav -i input.wav -o out_rt.wav --streaming
```

```python
from hsvc import HSVCPipeline, HSVCStreamer

pipe = HSVCPipeline.from_pretrained("v4.1", ref_encoder_path="ref_enc.pth")
pipe.set_oneshot_reference("target_ref.wav", inject_sid=0)  # zero-overhead once injected

# Offline or streaming file conversion using the cached one-shot voice
pipe.convert_oneshot_file("input.wav", "out.wav", ref_audio="target_ref.wav", streaming=True)

# Stateful incremental real-time chunks (100 Hz feature chunks -> exact-length 48 kHz audio)
streamer = HSVCStreamer(pipe.model, context_frames=40, crossfade_samples=240)
# wav_chunk = streamer.stream_chunk(c_chunk, f0_chunk, vuv_chunk, e_chunk, hf_chunk, sid=0)
```

### Multilingual Text-to-Speech (`HSTTS` / `hsvc.tts`)

`HSTTS` learns to predict the frozen HSVC encoder's 256-dimensional content latent and four prosody controls at 50 Hz. The paired HSVC decoder renders them at 48 kHz. Fresh TTS training uses the official `v3` checkpoint by default.

Install the IPA frontend with `pip install -e ".[tts]"`. On first generation,
HSVC downloads and verifies [HSTTS V3 Base](https://huggingface.co/IAHispano/HSTTS-Base-48k_v3_31M)
and the paired HSVC V3 decoder for built-in voices. The checkpoints are cached
under `~/.cache/hsvc/` (or `$HSVC_CACHE_DIR/`) for offline use.

```bash
hsvc tts --list-speakers
hsvc tts --lang es --steps 6 \
  --text "Hola. ¿Escuchaste ese ruido?" --output saludo.wav
```

`--list-speakers` lists languages, default speakers, and built-in V3 voices
without downloading weights. Use `--speaker` to select a voice by name or ID,
`--device cpu` to run on CPU, and `--target-f0` to set the base pitch.
`--length-scale` adjusts speed relative to the checkpoint's default timing for
the selected language. Use `--tts-model path/to/hstts.pth` for another TTS
checkpoint, or `--hsvc-model path/to/finetune.pth` for a compatible V3 voice
fine-tune. A single-speaker fine-tune selects its trained voice automatically.

```python
from hsvc import HSTTSPipeline, get_tts_options

options = get_tts_options()
pipe = HSTTSPipeline()
audio, sr, meta = pipe.synthesize("Hello from HSTTS.", lang="en", n_steps=6)
```

To train a new TTS checkpoint with the same HSVC base:

```bash
hsvc train-tts --config tts_medium --hsvc-ckpt v3 --manifest manifest.json \
  --feat-dir features --transcripts transcripts.jsonl --output-dir runs/hstts
```

The manifest uses the HSVC pretraining `train` split. The transcript file has one JSON object per line with `id`, `text`, and `lang`. Each ID joins a manifest entry and its cached feature file. Add `--resume` to continue full training from the latest checkpoint in the same output directory with the original `--steps`.

New TTS packages record the official HSVC variant and text frontend used during training. Older packages default to `v2`. For packages trained on a local HSVC checkpoint, pass the paired checkpoint through `--hsvc-model` for synthesis.

## Installation

Requires Python 3.10 or later.

```bash
pip install git+https://github.com/IAHispano/HSVC.git
```

For local development or training:

```bash
git clone https://github.com/IAHispano/HSVC.git
cd HSVC
pip install -e .
```

<details>
<summary>Optional dependencies</summary>

```bash
pip install -e ".[train]"   # TensorBoard and spectrogram/audio diagnostics
pip install -e ".[faiss]"   # FAISS feature retrieval (.index support)
pip install -e ".[tts]"     # eSpeak IPA frontend for the released TTS preview
pip install -e ".[all]"     # Training telemetry and FAISS
pip install -e ".[dev]"     # pytest
```

</details>

> Install the PyTorch and torchaudio builds appropriate for your hardware (CUDA, ROCm, or CPU).

## Quickstart

### Command line

Convert an audio file using the official pretrained model:

```bash
hsvc infer --model v4.1 -i input.wav -o output.wav --speaker exp_ex01 --pitch 0
```

To discover the available pretrained speakers:

```bash
hsvc infer --model v4.1 --list-speakers
```

### Python

```python
from hsvc import HSVCPipeline

pipe = HSVCPipeline.from_pretrained("v4.1")  # or "v4.1-fp16" (legacy "v3" / "v2" also available)

print(pipe.list_speakers()[:10])

pipe.convert_file(
    "input.wav",
    "output.wav",
    speaker_id="exp_ex01",  # Speaker name or integer ID
    pitch_shift=0.0,        # Semitones
    streaming=False,
)
```

The pretrained generator, RMVPE, and ContentVec weights are downloaded and SHA-256 verified automatically. Files are stored in `~/.cache/hsvc` by default; set `HSVC_CACHE_DIR` to use another directory.

The examples above convert to an existing pretrained speaker. For a custom target voice, see [fine-tuning](#fine-tuning).

### Multi-rate inference

The same 48 kHz checkpoint can be adapted to a different supported sample rate without retraining:

```python
pipe_32k = HSVCPipeline.from_pretrained("v4.1-fp16", target_sr=32000)
pipe_32k.convert_file("input.wav", "output_32k.wav", speaker_id="exp_ex01")
```

You can also batch-convert a directory at 40 kHz using a local HSVC checkpoint:

```bash
hsvc infer --model my_voice.pth -i ./inputs/ -o ./outputs/ --target-sr 40000
```

## Pretrained models

The default [HSVC-Base-48k_v4.1_21M](https://huggingface.co/IAHispano/HSVC-Base-48k_v4.1_21M) release (alongside legacy [HSVC-Base-48k_v3_21M](https://huggingface.co/IAHispano/HSVC-Base-48k_v3_21M) and [HSVC-Base-48k_v2_21M](https://huggingface.co/IAHispano/HSVC-Base-48k_v2_21M) archives) is hosted on Hugging Face.

| Model alias | Component | File | Size |
| :--- | :--- | :--- | ---: |
| `v4.1` *(default)* | FP32 generator (`48000_v4_spec`, 15k peak) | `HSVC-Base-48k_v4.1_21M.pth` | 83.2 MiB |
| `v4.1-fp16` | FP16 generator (`48000_v4_spec`, 15k peak) | `HSVC-Base-48k_v4.1_21M_fp16.pth` | 41.7 MiB |
| `v4.1-disc` | 12-head `MultiDomainSANDiscriminator` | `HSVC-Base-48k_v4.1_21M_d.pth` | 19.4 MiB |
| `v3` *(legacy)* | FP32 generator (`v3.1-5k`) | `HSVC-Base-48k_v3_21M.pth` | 81.5 MiB |
| `v3-fp16` | FP16 generator (`v3.1-5k`) | `HSVC-Base-48k_v3_21M_fp16.pth` | 40.8 MiB |
| `v3-disc` | Swap-hardened `DualDomainDiscriminator` | `HSVC-Base-48k_v3_21M_d.pth` | 42.0 MiB |
| `v2` *(legacy)* | FP32 generator (`156k`) | `HSVC-Base-48k_v2_21M.pth` | 81.5 MiB |
| `v2-fp16` | FP16 generator (`156k`) | `HSVC-Base-48k_v2_21M_fp16.pth` | 40.8 MiB |
| `v2-disc` | Discriminator (`156k`) | `HSVC-Base-48k_v2_21M_d.pth` | 42.0 MiB |

Use `v4.1` or `v4.1-fp16` for inference and fine-tuning (`69.9 ± 1.0` VC Score, `+5.1 dB` richer 8–20 kHz harmonic extension over `v3`, exact linear soft limiter below `±0.85`, `54%` smaller 12-head SAN discriminator, and faster 30-epoch single-speaker convergence). Legacy `v3` and `v2` remain available via explicit aliases.

```bash
hsvc download --all  # v4.1 generator, RMVPE, and ContentVec
hsvc download --model v4.1 v4.1-fp16 v4.1-disc
```

<details>
<summary>SHA-256 checksums</summary>

| Model alias | SHA-256 |
| :--- | :--- |
| `v4.1` | `55c4b44d165310a2530fea68bc18a07c6c7cb82db2f709afb9a12405b0c3cc94` |
| `v4.1-fp16` | `acc437c8e4cb065f546d1428e0174ab270f2122f28c4239ce188ce503b81c9ce` |
| `v4.1-disc` | `ce702d965d3885d99aa2acfe27c0d5ae7261af18ee792b69f7367d360fe559d1` |
| `v3` | `e1830f95e40791cf08e41da503dbdd99c6b5a232024f6c473f0cfa370c857327` |
| `v3-fp16` | `a913e645fa1ce7f146cdbca5eca4dc35464bdc2e6de1cb8368de53e40dc0e0c7` |
| `v3-disc` | `85ab8d911fe2068c89b344242fc970687dd6b77dd562ffb87a0afdd2780067e6` |
| `v2` | `8d3cbf8ea14377e404ccd84c0c7a470686371d5e223f86a1aed52dd77e3d467c` |
| `v2-fp16` | `48943469f97206ea8cf72cba1ed48f228cd58f3a4aa3cb6459e31f5589bd20a1` |
| `v2-disc` | `834deec81f2d7d28e5e800c43ce8f5602bd6291774d607c7b83c80758c2f132d` |

</details>

## Streaming and integration

The high-level pipeline supports windowed streaming through `streaming=True` in Python or `--streaming` in the CLI:

```bash
hsvc infer --model logs/my_voice/my_voice.pth -i input.wav -o out.wav \
  --noise-gate-db -50 --streaming
```

### Low-level API

For custom inference engines, such as Applio Realtime or audio plugin hosts, HSVC exposes its generator and streaming synthesizer directly:

```python
from hsvc import HSVCGenerator, HSVCStreamer

model, speaker_map = HSVCGenerator.from_package(
    "my_voice.pth", device="cuda", target_sr=48000
)
streamer = HSVCStreamer(
    model, context_frames=60, lookahead_frames=2, device="cuda"
)

# Synthesize from pre-extracted, aligned features in 80 ms chunks.
# T is the number of frames at 100 Hz.
wav = streamer.stream_full_features(
    content_100hz,  # [T, 768]
    f0_100hz,       # [T]
    vuv_conf,       # [T]
    energy_db,      # [T]
    hf_energy_db,   # [T]
    sid=0,
    chunk_frames=8,
)
```

Decoder-level artifact reduction targets high-note buzz, low-frequency rumble, and high-frequency transients during training and conversion. It also works in streaming mode and with existing HSVC checkpoints. Use `--no-reduce-artifacts` to compare with legacy synthesis.

## Training

### Fine-tuning

Place clean WAV, FLAC, or OGG recordings of the target voice in a directory:

```bash
hsvc train \
  --data-dir ./my_voice_clips \
  --model-name my_voice \
  --output-dir logs/my_voice \
  --steps 800 \
  --batch-size 6
```

The training command automatically:

1. Builds a manifest and extracts sharded int8+scale ContentVec and RMVPE features into `logs/my_voice/prepared/`.
2. Downloads and verifies the pretrained generator (`v4.1`) and 12-head `MultiDomainSANDiscriminator` (`v4.1-disc`).
3. Freezes the content bottleneck trained with gradient reversal (GRL) while fine-tuning timbre and backbone.
4. Exports the resulting checkpoint to `logs/my_voice/my_voice.pth`.

Additional options include `--fp16-export`, `--sample-rate 40000` for native 40 kHz fine-tuning, `--manifest` with `--feat-dir` for pre-extracted features, `--from-scratch` for scratch training, and `--exp-dir logs/my_voice` for Applio experiment directories.

### One-click from-scratch pretraining (v4.2)

To train `48000_v4_spec` from scratch with no pretrained weights on a single consumer GPU, run the launcher from inside the repo. It installs the environment, downloads the 756 h corpus and precomputed features, picks the batch size for your VRAM, and resumes automatically if interrupted. On a 12 GB card (RTX 4070) the default is 200k steps at batch size 12.

```bash
bash scripts/train_v4_2_from_scratch.sh          # Linux
scripts\train_v4_2_from_scratch.bat              # Windows (double-click works)
```

The disk requirement is about 210 GiB; pass `--work-dir` to place the data on another drive. The private features dataset needs a Hugging Face read token, set through `HF_TOKEN` or entered at the prompt.

### Multi-speaker pretraining

Organize the corpus as `<corpus>/<speaker>/*.flac` or `<corpus>/<domain>/<speaker>/*.flac`. Domains whose names start with `singing` are balanced in the singing pool.

First, build the manifest and extract features into 256 sharded int8+scale buckets:

```bash
hsvc prepare \
  --dataset-dir /path/to/corpus \
  --manifest logs/pretrain/manifest.json \
  --feat-dir logs/pretrain/features \
  --holdout-speakers spk_eval_1,spk_eval_2
```

Then train the base model using XLS-R-style sampling, gradient reversal, and a hinged ContentVec anchor:

```bash
hsvc pretrain \
  --manifest logs/pretrain/manifest.json \
  --feat-dir logs/pretrain/features \
  --out-dir logs/pretrain/checkpoints \
  --export-prefix hsvc_base_48k_custom \
  --steps 150000 \
  --sampling-alpha 0.5 \
  --singing-ratio 0.25
```

## Checkpoint utilities

Convert a 48 kHz checkpoint to 32 kHz and export it in FP16 without additional training:

```bash
hsvc convert-sr --input my_voice.pth --output my_voice_32k_fp16.pth --target-sr 32000 --fp16
```

Batch-export multiple sample rates:

```bash
hsvc convert-sr --input v4.1 --out-dir ./converted --rates 32000 40000 44100 48000 --fp16
```

Inspect a checkpoint:

```bash
hsvc info my_voice.pth
```

## CLI reference

| Command | Purpose |
| :--- | :--- |
| `hsvc infer` | Single-file, batch, and streaming inference |
| `hsvc train` | Single-speaker fine-tuning or scratch training |
| `hsvc prepare` | Dataset manifests and feature extraction |
| `hsvc pretrain` | Multi-speaker base-model training |
| `hsvc convert-sr` | Sample-rate adaptation and FP16 export |
| `hsvc info` | Checkpoint inspection |
| `hsvc download` | Download and verify model weights |

## Architecture

```mermaid
flowchart TD
    C[ContentVec · 768-d] --> B[Speaker-regularized content bottleneck]
    P[F0 · voicing · energy] --> F[19-d prosody frontend]
    T[Learned target speaker] --> M[Timbre memory bank · 16 prototypes]
    B --> N[100 Hz ConvNeXt-FiLM backbone]
    F --> N
    M --> N
    N --> R[200 Hz sub-frame refiner]
    R --> H[1D spectral head]
    R --> D[2D frequency-coordinate refiner]
    P --> S[Closed-form harmonic and glottal noise excitation]
    S --> A[STFT analysis]
    A --> D
    D --> K[256-band complex spectral filters]
    H --> K
    A --> K
    K --> I[iSTFT]
    I --> L[Exact-linear soft limiter ±0.85 + silence gate]
    L --> O[Converted audio]
```

The v4.1 generator (`48000_v4_spec`, 21.80M) uses two harmonic excitation channels (aligned and seven-class phase-scattered), three noise channels, and learned complex filters on a **256-band Slaney Mel grid**. At 48 kHz, synthesis uses a 2048-point FFT, 20 ms Hann window and 5 ms hop. The output passes through `soft_headroom_limit`, which is the exact identity below ±0.85 and soft-clips up to ±0.995, instead of the v1–v3 global `tanh`.

Training uses a 5.06M 12-head `MultiDomainSANDiscriminator` with five period branches, three compressed-STFT branches, three HF-phase branches, and one 3–24 kHz Hilbert-envelope branch. On top of the multi-scale Mel/STFT losses, it adds `HarmonicPeakValleyLoss`, a cross-speaker `swap_contrast_loss`, `SubbandEnvelopeLoss`, 45 Hz high-pass target alignment, and a hinged ContentVec anchor.

The experimental `48000_v4` config (`LinearFIRVocoder`, 19.51M) replaces STFT filtering with time-varying FIR synthesis and a fused Triton kernel. It has a bounded 53.5 ms generator lookahead but lower noise and reverb robustness; see Section 4 of the report.

The raised-cosine cutoff bounds the partial frequencies at stationary pitch. It does not guarantee globally alias-free synthesis under modulation or the final waveform nonlinearity. The convolutional right context is finite, but `Spec2D`'s window-level GroupNorm and frontend processing prevent interpreting that context as a fixed end-to-end algorithmic delay.

See Figure 1 and Sections 3–4 of the [technical report](paper/HSVC_Technical_Report.pdf) for the full architecture and derivations.

### Training corpus

The training split contains **729.80 hours** across 566,485 clips and 597 dataset-scoped speaker IDs, with 15 language labels. The manifest includes speech, singing, and a synthetic speech subset. The pretraining recipe uses modality-aware temperature sampling (75% speech / 25% singing, language exponent 0.5), a gradient-reversal content regularizer, cross-speaker swap objectives, and multi-resolution spectral and adversarial losses.

See Sections 5 and C of the report for the split construction, source inventory, and provenance limitations.

## Evaluation

The following results are reported in the [technical report](paper/HSVC_Technical_Report.pdf). The protocols measure different aspects of the system and should not be interpreted as a single quality or latency benchmark.

### Model size

| Component | HSVC v4.1 | HSVC v4 (`LinearFIR`) | HSVC v2/v3 | RVC v2 (48 kHz) |
| :--- | ---: | ---: | ---: | ---: |
| Generator | 21.80M | 19.51M | 21.33M | 37.64M |
| Discriminator | **5.06M** | **5.06M** | 10.99M | 71.41M |

Parameter count alone does not establish a quality or speed advantage.

### `vc-benchmark` leaderboard (selected rows)

| Configuration | VC Score ↑ | W–L | Pitch F1 ↑ | RMS r ↑ | SV Target / Shift ↑ | HF 8–20 kHz (dB) | 80 ms compute / VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` (100k, 145 spk) | **70.8** ± 1.0 | 21–0 | **0.806** | 0.906 | **0.835 / +0.107** | −22.6 | 9.8 ms / 1670 MB |
| `v2` (156k) | 70.2 ± 1.0 | 16–0 | 0.780 | **0.908** | 0.811 / +0.066 | −25.2 | 9.9 ms / 1639 MB |
| `v3` (350k) | 69.5 ± 1.0 | 12–3 | 0.786 | **0.908** | 0.818 / +0.083 | −25.0 | 9.8 ms / 1693 MB |
| **`v4.1` (15k, default)** | **69.9** ± 1.0 | 15–1 | 0.790 | 0.907 | 0.815 / +0.072 | **−19.9** | 10.2 ms / **1631 MB** |
| `v4.1` (15k) stream 80 ms | 69.2 ± 1.1 | 9–7 | 0.796 | 0.906 | 0.811 / +0.064 | **−18.3** | 10.2 ms / 979 MB |
| `v4` (30k, `LinearFIR`) | 67.3 ± 1.1 | 3–16 | 0.757 | 0.848 | 0.807 / +0.041 | −20.7 | 13.4 ms / 3331 MB |

The benchmark covers 23 configurations and 18,630 matched rows: 54 clips from 22 held-out source speakers, three learned targets, and five acoustic conditions (clean, quiet, mic bandlimit, 15 dB noise, and room reverb). The v4.1 configuration beats v4 by 4.5–5.6 points under noise and by 3.1–3.6 points under reverb.

### Single-speaker fine-tuning (VCTK `p225`)

`v4.1` fine-tuned for **30 epochs** (6 min 10 s on an RTX 3060 Ti) outperforms `v3` fine-tuned for 100 epochs on all three high-pitch singing probes:

| Clip | VC Score (v3 → v4.1) | SV Target (v3 → v4.1) |
| :--- | ---: | ---: |
| `High_Pitch.wav` | 73.2 → **73.6** | 0.713 → **0.741** |
| `m4_soprano` | 65.8 → **68.4** | 0.649 → **0.721** |
| `ko_falsetto` | 76.4 → **78.5** | 0.753 → **0.814** |

#### Matched `p225` comparison: HSVC v4.1.1 vs. RVC v2 (HiFi-GAN)

Trained on identical 213 VCTK `p225` PCM-24 clips (`723.87 s`), identical `PairedBatches` (`seed=42`), shared ContentVec/RMVPE features, and shared FAISS IVF index (`nprobe=8`, `index_rate=0.75`, `pitch=0`), evaluated across **804 unseen utterances** (384 EN VCTK, 348 ES 16 kHz FLEURS, 72 multilingual singing clips) on an RTX 3060 Ti:

| Cohort / Metric | RVC v2 (200e, 44 min) | HSVC v4.1 Old FT (200e) | **HSVC v4.1.1 (100e, 13 min)** |
| :--- | ---: | ---: | ---: |
| **EN (384)** WER ↓ / Pitch F1 ↑ / LUFS sd ↓ | 9.70% / 0.779 / **1.0 dB** | **8.77%** / 0.818 / 2.6 dB | **9.16%** / **0.838** / 1.4 dB |
| **EN (384)** WavLM ↑ / WeSpk ↑ (Female WeSpk) | **0.920** / **0.731** (**0.787**) | 0.888 / 0.579 (0.707) | 0.901 / 0.669 (0.753) |
| **ES (348, 16k)** WER ↓ / Pitch F1 ↑ / RMS r ↑ | 21.22% / 0.817 / 0.868 | 18.41% / 0.769 / **0.971** | **17.85%** / **0.835** / **0.967** |
| **ES (348, 16k)** WavLM ↑ / WeSpk ↑ | **0.853** / **0.715** | 0.777 / 0.468 | 0.805 / 0.632 |
| **Singing (72)** Pitch F1 ↑ / RMS r ↑ / LUFS sd ↓ | 0.908 / 0.933 / 1.3 dB | 0.931 / **0.975** / 3.7 dB | **0.943** / **0.965** / **1.0 dB** |
| **Singing (72)** WavLM ↑ / WeSpk ↑ | **0.834** / **0.633** | 0.806 / 0.318 | 0.813 / 0.540 |
| **Runtime** Offline ×RT ↑ / 80 ms Stream ↓ / VRAM ↓ | 10.3× / N/A / 1,838 MB | 82.3× / 10.1 ms / 1,679 MB | **81.8×** / **10.1 ms** / **1,642 MB** (1,020 stream) |
| **Artifacts** Silence floor ↓ / 200 Hz comb ↓ | −52.8 dBFS / 5.34 dB | **−240.0 dBFS** / **1.25 dB** | **−240.0 dBFS** / **2.88 dB** |

### Multi-rate synthesis

One 48 kHz checkpoint can be adapted to 32, 40, and 44.1 kHz without retraining. Across six held-out clips, output level drift stays within ±0.033 dB and sub-Nyquist log-PSD correlation is 0.979–0.998 against resampled 48 kHz output. This is a spectral agreement diagnostic, not a listening test.

### Reproducibility

The report directory contains anonymized benchmark rows, provenance records, figure scripts and DSP validation tools. From the repository root:

```bash
python paper/benchmark_analysis.py --test
python paper/benchmark_analysis.py
python paper/dsp_validation.py
python paper/engineering_checks.py
```

The 23-configuration leaderboard reproduces with `vc-bench-eval` from [IAHispano/vc-benchmark](https://github.com/IAHispano/vc-benchmark). See Appendix C of the report for commands, JSON logs, and SHA-256 digests. Historical waveform reruns require original data and software revisions that are not fully recorded.

## Limitations and responsible use

- The released v4.1 checkpoint converts to learned target speaker slots. Unseen-target enrollment remains experimental; it is not an established zero-shot capability.
- External baselines under matched conditions, single-component ablations, and blinded listening tests are still open (see [`paper/RESEARCH_ROADMAP.md`](paper/RESEARCH_ROADMAP.md)). Reverberation remains the hardest condition.
- `Spec2D` uses window-level 2D GroupNorm, so v4.1 is chunk-streamable but not strictly causal.
- Multi-rate fixed-control tests and feature-streaming timing do not establish perceptual equivalence or device-to-device latency.
- Obtain explicit consent from target speakers for training, conversion, and distribution. Do not use the project for impersonation or fraud.
- The MIT source license does not establish clearance of all training-audio rights or checkpoint redistribution terms. The report documents an open provenance and rights audit.

Report suspected misuse to [blaise@applio.org](mailto:blaise@applio.org).

## Citation

If you use HSVC in your research, please cite the technical report:

```bibtex
@misc{aznar2026hsvc,
  title={{HSVC}: Harmonic--Spectral Voice Conversion},
  author={Aznar, Pascal},
  year={2026},
  howpublished={AI Hispano Technical Report, \url{https://github.com/IAHispano/HSVC}}
}
```

- [Technical report (PDF)](paper/HSVC_Technical_Report.pdf)
- [LaTeX source and report materials](paper/)
- [arXiv submission archive](paper/arxiv_submission.tar.gz)

## Related projects

- [**Applio**](https://github.com/IAHispano/Applio) — web-based and real-time voice conversion studio integrating HSVC alongside RVC v2.
- [**vc-benchmark**](https://github.com/IAHispano/vc-benchmark) — reproducible voice conversion evaluation suite.
- [**HSVocoder**](https://github.com/IAHispano/HSVocoder) — standalone mel / mel+F0 neural vocoder.

## License

The HSVC package source is released under the [MIT License](LICENSE). The checkpoint repository displays MIT metadata; underlying corpus terms, speaker permissions, and checkpoint redistribution rights require separate review. See Section 7 of the technical report.
