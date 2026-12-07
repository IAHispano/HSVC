# HSVC — Harmonic-Spectral Voice Conversion

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E.svg)](https://huggingface.co/IAHispano/HSVC-Base-48k_v4.1_21M)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-PDF-B31B1B.svg)](paper/HSVC_Technical_Report.pdf)

**A harmonic-spectral architecture for speech and singing voice conversion, with native 48 kHz synthesis, multi-rate checkpoint adaptation, and windowed feature streaming.**

Developed by [IA Hispano](https://github.com/IAHispano) for [Applio](https://github.com/IAHispano/Applio), HSVC is also available as a standalone Python package for research, training, and integration into custom audio pipelines.

HSVC replaces transposed-convolution waveform upsampling with a harmonic-plus-noise source and learned complex spectral filters. Its closed-form raised-cosine harmonic excitation has computational cost independent of the number of partials for a fixed number of phase classes. A precomputed cepstral phase prior and inverse STFT complete the synthesis pipeline.

[Technical report](paper/HSVC_Technical_Report.pdf) · [Pretrained models](https://huggingface.co/IAHispano/HSVC-Base-48k_v4.1_21M) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Citation](#citation)

## At a glance

| | HSVC Base v3 (default) |
| :--- | :--- |
| Native sample rate | 48 kHz |
| Evaluated output rates | 16, 24, 32, 40, 44.1, and 48 kHz (fixed controls) |
| Generator parameters | 21.33M |
| Discriminator parameters | 10.99M |
| Released training checkpoint | 355,000 steps (350k Stage-2 + 5k v3.1 polish) |
| Generator checkpoint size | 85.4 MB (FP32) / 42.8 MB (FP16) |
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
- **Unified Voice-to-Voice, One-Shot (Offline & Real-Time), and Multilingual TTS (`hsvc.tts`)** — this branch adds stateful incremental streaming (`HSVCStreamer.stream_chunk`), cached zero-overhead one-shot timbre conversion (`hsvc oneshot`), and `HSTTS` (`hsvc.tts`, an OT-CFM multilingual TTS front-end that drives any frozen HSVC voice checkpoint at 48 kHz).

## Unified Harmonic-Spectral Ecosystem

This branch extends `HSVC` into a unified foundation with three modes sharing one 48 kHz Harmonic-Spectral decoder (while keeping the standalone neural vocoder in its own repo):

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
hsvc oneshot --model v2 --ref-encoder ref_enc.pth -r target_ref.wav -i input.wav -o out.wav

# Real-time chunked streaming one-shot conversion
hsvc oneshot --model v2 --ref-encoder ref_enc.pth -r target_ref.wav -i input.wav -o out_rt.wav --streaming
```

```python
from hsvc import HSVCPipeline, HSVCStreamer

pipe = HSVCPipeline.from_pretrained("v2", ref_encoder_path="ref_enc.pth")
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
hsvc infer --model v3 -i input.wav -o output.wav --speaker exp_ex01 --pitch 0
```

To discover the available pretrained speakers:

```bash
hsvc infer --model v3 --list-speakers
```

### Python

```python
from hsvc import HSVCPipeline

pipe = HSVCPipeline.from_pretrained("v3")  # or "v3-fp16" for a smaller checkpoint ("v2" also available)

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
hsvc convert-sr --input v3 --out-dir ./converted --rates 32000 40000 44100 48000 --fp16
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
    K --> I[Energy-gated iSTFT]
    I --> O[Converted audio]
```

The generator uses two harmonic excitation channels (aligned and seven-class phase-scattered), three noise channels, and learned complex filters on a **256-band Slaney Mel grid**. At 48 kHz, synthesis uses a 2048-point FFT, 20 ms Hann window and 5 ms hop. The cepstral phase calculation is expressed as a precomputed matrix projection; learned phase residuals mean the final filter is not constrained to minimum phase.

The raised-cosine cutoff bounds the partial frequencies at stationary pitch. It does not guarantee globally alias-free synthesis under modulation or the final waveform nonlinearity. The convolutional right context is finite, but window-level GroupNorm and frontend processing prevent interpreting that context as a fixed end-to-end algorithmic delay.

See Figure 1 and Sections 3–4 of the [technical report](paper/HSVC_Technical_Report.pdf) for the full architecture and derivations.

### Training corpus

The v2 training split contains **729.80 hours** across 566,485 clips and 597 dataset-scoped speaker IDs, with 15 language labels. The manifest includes speech, singing, and a synthetic speech subset. The pretraining recipe uses modality-aware temperature sampling (75% speech / 25% singing, language exponent 0.5), a gradient-reversal content regularizer, cross-speaker swap objectives, and multi-resolution spectral and adversarial losses.

See Sections 5 and C of the report for the split construction, source inventory, and provenance limitations.

## Evaluation

The following results are reported in the [technical report](paper/HSVC_Technical_Report.pdf). The protocols measure different aspects of the system and should not be interpreted as a single quality or latency benchmark.

### Model size

| Component | HSVC v2 | RVC v2 (48 kHz) |
| :--- | ---: | ---: |
| Generator | 21.33M | 37.64M |
| Discriminator | 10.99M | 71.41M |

HSVC has approximately 43% fewer generator parameters in this architectural comparison. Parameter count alone does not establish a quality or speed advantage.

### Known-target conversion

| Metric | HSVC v1 / 100k | HSVC v2 / 156k | HSVC v3 (`v3.1-5k`, default) | HSVC v3 Stream (80 ms) |
| :--- | ---: | ---: | ---: | ---: |
| ContentVec cosine ↑ | 0.847 | **0.865** | 0.854 | 0.850 |
| Pitch F1 (50 cents) ↑ | **0.806** | 0.780 | 0.797 | 0.803 |
| Pitch error (cents) ↓ | **12.3** | 15.5 | 13.8 | 13.7 |
| RMS correlation ↑ | 0.906 | **0.908** | **0.908** | 0.907 |
| WavLM target cosine ↑ | **0.835** | 0.811 | 0.817 | 0.814 |
| WavLM identity margin ↑ | **+0.107** | +0.066 | +0.076 | +0.071 |
| 200 Hz sweep comb (dB) ↓ | 0.88 | 1.41 | **0.41** | 1.08 |
| Composite VC score ↑ | **70.8** | 70.2 | 70.0 | 69.6 |

The source-held-out development matrix uses 54 speech and singing clips from 22 source speakers, three learned targets, and five acoustic conditions (810 matched rows per system). Why headline composite scores step slightly down across releases (`70.8 → 70.2 → 70.0`) is analyzed in Section 6.3 of the [technical report](paper/HSVC_Technical_Report.pdf):
- **`v1 → v2/v3`:** `v1` splits capacity across only 145 speakers (104.5 h), memorizing the 3 fixed benchmark targets (`SV +0.107`) while recording the lowest phonetic cosine (`0.847`); expanding `4.1×` to 597 speakers across 15 languages (729.8 h) trades seen-slot memorization for broad multilingual adaptation.
- **`v2 → v3`:** `v3` (`v3.1-5k`) is statistically tied with `v2` on Wilcoxon Holm-Bonferroni (`p > 0.05`) and beats `v2` on Pitch F1 (`+0.017`, `-1.7c`), Speaker Shift (`+15%`), 200 Hz sweep comb (`0.41 vs 1.41 dB`, `3.4×` cleaner), `unseen_uk` (`+2.4`), `unseen_spanish` (`+1.8`), `mic_bandlimit` (`+1.2`), and clean 30-epoch unseen-speaker fine-tuning (`VCTK p225`: **`74.84 vs 74.07`**, `CV 0.9323 vs 0.9258`, **`1 vs 5` HF clicks**). Its slight headline gap reflects `35%`-weighted ContentVec (`0.854 vs 0.865`) and sensitivity to raw un-denoised `15 dB` pink noise and whispers from studio-cleaned (`45 Hz` HPF + active-RMS) pretraining.

### Throughput and streaming

Measured on an NVIDIA GeForce RTX 3060 Ti (8 GB):

| Protocol | Result |
| :--- | ---: |
| v2 full conversion, synthetic 10-second input | 74.95× real time |
| v2 historical feature-streaming conversion, same throughput probe | 7.04× real time |
| v2 48 kHz FP32 generator only, pre-extracted speech controls | 169.0× real time |
| Current 48 kHz feature streamer, 80 ms blocks | 14.61 ms median window-start interval |
| Current 48 kHz feature streamer, 48-second replay | 0 / 600 intervals over 80 ms |

The current streamer test includes synthesis, transfers, and overlap assembly but excludes feature extraction and audio-device I/O. At 44.1 kHz, two of 600 intervals exceeded the block period. None of these measurements represents physical microphone-to-speaker latency.

### Multi-rate synthesis

One 48 kHz checkpoint was evaluated at six output rates with fixed controls from three speech and three singing clips. At 44.1 kHz, native synthesis achieved **0.9919–0.9981 log-spectral correlation** with the corresponding resampled 48 kHz outputs. Results depend on the clip and rate; this is a spectral agreement diagnostic, not a listening test.

### Reproducibility

The report directory contains anonymized benchmark rows, provenance records, figure scripts and DSP validation tools. From the repository root:

```bash
python paper/benchmark_analysis.py --test
python paper/benchmark_analysis.py
python paper/dsp_validation.py
python paper/engineering_checks.py
```

See Appendix J for GPU replay options, software revisions, and the inputs needed to reproduce specific experiments. Historical waveform reruns require original data and software revisions that are not fully recorded.

## Limitations and responsible use

- The released v2 checkpoint converts to learned target speaker slots. Unseen-target enrollment remains experimental; it is not an established zero-shot capability.
- The current report does not establish listener preference or matched external conversion superiority for the 156k checkpoint. Reverberation remains a significant challenge.
- Multi-rate fixed-control tests and feature-streaming timing do not establish perceptual equivalence or device-to-device latency.
- Obtain explicit consent from target speakers for training, conversion, and distribution. Do not use the project for impersonation or fraud.
- The MIT source license does not establish clearance of all training-audio rights or checkpoint redistribution terms. The report documents an open provenance and rights audit.

Report suspected misuse to [blaise@applio.org](mailto:blaise@applio.org).

## Citation

If you use HSVC in your research, please cite the technical report:

```bibtex
@misc{aznar2026hsvc,
  title={{HSVC}: Harmonic--Spectral Voice Conversion.
         Closed-Form Harmonic Excitation and Multi-Rate Synthesis from a Single {48 kHz} Checkpoint},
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
- [**VC Benchmark**](https://github.com/IAHispano/Applio/tree/ce22254e766227973e0012551dcac4d69663905a/tests/benchmark) — objective voice conversion evaluation and reporting harness.

## License

The HSVC package source is released under the [MIT License](LICENSE). The checkpoint repository displays MIT metadata; underlying corpus terms, speaker permissions, and checkpoint redistribution rights require separate review. See Section 7 of the technical report.
