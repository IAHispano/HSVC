# HSVC — Harmonic-Spectral Voice Conversion

[![PyPI version](https://img.shields.io/pypi/v/hsvc.svg)](https://pypi.org/project/hsvc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/IAHispano/HSVC/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://github.com/IAHispano/HSVC/blob/main/pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E.svg)](https://huggingface.co/IAHispano/HSVC-Base-48k_v5_21M)
[![Paper](https://img.shields.io/badge/Paper-20p%20PDF-B31B1B.svg)](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper.pdf)
[![Compact Paper](https://img.shields.io/badge/Compact%20Paper-5p%20PDF-8B1E3F.svg)](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper_Compact_5p.pdf)

**A strictly causal 48 kHz harmonic-spectral architecture for speech and singing voice conversion, one-shot vocal-color cloning, and multilingual TTS, with automatic multi-rate bandwidth adaptation (`sample_rate="auto"`) and 80 ms real-time streaming.**

> **Current release: HSVC V5** (`48000_v5`): 100% from-scratch native **SpIn v2** + **Causal `Spec2D`** (`CausalFreqGroupNorm`, exact 0.00 future leakage beyond 50 ms) + exact-linear soft limiter (`±0.85`) + 12-head SAN discriminator + decoupled ContentVec anchor. Ranks **#1** (`67.8 ± 1.8` Multi-Spk / `67.6 ± 1.8` One-Shot, `14–0` Holm–Bonferroni) on the 4,768-evaluation, 10-paradigm `vc-benchmark` suite (`79.1× RT` offline, `9.9 / 14.4 ms` 80 ms streaming, `-240.0 dBFS` silence & pauses, `0.918–0.922` Pitch F1 at `+12 st` octave-up), while 100-epoch `p225` fine-tuning (13 min on RTX 3060 Ti) cuts Spanish WER to **14.99–16.71%** vs. 21.22% for 200-epoch RVC v2 (44 min) across 348 unseen clips.

Developed by [AI Hispano](https://github.com/IAHispano), HSVC is a standalone Python package for research, training, real-time streaming, and integration into custom audio pipelines.

HSVC replaces transposed-convolution waveform upsampling with a harmonic-plus-noise source and learned complex spectral filters. Its closed-form raised-cosine harmonic excitation has computational cost independent of the number of partials for a fixed number of phase classes. A precomputed cepstral phase prior and inverse STFT complete the synthesis pipeline.

[Paper (20p PDF)](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper.pdf) · [Compact (5p PDF)](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper_Compact_5p.pdf) · [Pretrained models](https://huggingface.co/IAHispano/HSVC-Base-48k_v5_21M) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Citation](#citation)

## At a glance

| | HSVC Base V5 (default) |
| :--- | :--- |
| Config | `48000_v5` (Causal `Spec2D` + SpIn v2 + soft limiter + 12-head SAN) |
| Native sample rate | 48 kHz (adapts continuously to `16–48 kHz` or `auto`) |
| Generator / RefEnc / Disc | `21.80M` G · `2.64M` One-Shot RefEnc · `5.06M` 12-head SAN Disc |
| Released checkpoint | 330k steps from scratch on 729.8 h train (756 h total) multilingual speech + singing |
| Generator checkpoint size | `83.24 MiB` (FP32) / `41.66 MiB` (FP16) · RefEnc `5.06 MiB` (FP16) |
| `vc-benchmark` (4,320 evals) | **67.8 ± 1.8** Multi-Spk / **67.6 ± 1.8** One-Shot (`14–0` Holm–Bonferroni) |
| `+12 st` Pitch Stress (448 evals) | **0.918–0.922** Pitch F1 (`4.1–4.2%` oct err vs `17.0–50.5%` external SVC) |
| Speed / VRAM (RTX 3060 Ti) | **79.1× RT** offline (`1,643 MiB`) · **9.9 / 14.4 ms** per 80 ms chunk |
| Training corpus | 729.80 hours · 597 speaker IDs · 15 languages |
| Interfaces | Python API, CLI (`hsvc`), standalone Gradio UI (`hsvc ui` / `app.py`), and stateful streaming API |
| Source code license | MIT |

## Features

- **Closed-form harmonic excitation** — exact raised-cosine-tapered harmonic sum in real arithmetic, with cost independent of partial count for a fixed number of phase classes; learned complex harmonic and noise filtering.
- **Multi-rate inference from a single checkpoint** — adapt the 48 kHz model to supported sample rates without additional training, while maintaining near-constant frame durations and FFT-bin spacing.
- **True ring-buffer streaming** — `StatefulHSVCStreamer` maintains exact per-layer causal/lookahead Conv1d/Conv2d ring buffers and OLA STFT/iSTFT (`<= 47.5 ms` lookahead, `3.67×` faster on 4-thread CPU for real-time 48 kHz CPU streaming, `-29.6%` GPU VRAM, chunks down to 10–20 ms), alongside legacy windowed `HSVCStreamer`.
- **Silence-aware & broadband-noise-guarded decoding** — energy gating at the excitation, filtered spectrum, and output (`-240.0 dBFS` silence), plus a causal broadband pink-noise de-resonation guard (`42×` pink-noise voicing reduction with `0.00%` clean/whisper false triggers).
- **Cross-lingual adaptive FAISS & Embedded Native Index (`--adaptive-index`, `hsvc embed-index`)** — squared-cosine + voiced gating lets `index_rate=0.75` reinforce in-language timbre while automatically protecting cross-lingual intelligibility without language IDs. Fine-tuned checkpoints automatically embed a compact **3.0 MB INT8 pure-tensor index** (`4,096` centroids, **36× smaller** than 108 MB raw FAISS, **15.4× faster** on GPU, `weights_only=True` safe, zero `faiss-cpu` needed) directly inside the `.pth` file—so each trained voice is a single self-contained file. Pack any existing `.pth` + `.index` via `hsvc embed-index --model MyVoice.pth --index MyVoice.index`.
- **Fast 6 s test-time one-shot adaptation (`--adapt-steps`) & speech auto-pitch (`--auto-pitch`)** — optimizes a `17 KB` anchored timbre slot (or optional mergeable `FiLM-LoRA`) from a single 3–30 s reference clip, boosting both VC and HSTTS One-Shot speaker similarity with zero runtime overhead.
- **Standalone integration** — lightweight runtime with no `librosa` dependency and self-contained `.pth` checkpoints.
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
| **HSTTS** | `hsvc.tts` (`hsvc tts`, `hsvc train-tts`) | Trained voices, one-shot, & Style LoRA | 9-language eSpeak-IPA OT-CFM predicting HSVC's `256-d` `z_content` + 4 prosody channels at 50 Hz ([HSTTS-Base-48k_v5_31M](https://huggingface.co/IAHispano/HSTTS-Base-48k_v5_31M), `30.64M`, `21.7–22.1× RT`, `7.75%` EN WER one-shot / `0.899` WavLM-SV native VC reuse) |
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
# Offline one-shot conversion (add --adapt-steps 60 --auto-pitch 0.85 for 6 s 17 KB timbre boost on speech)
hsvc oneshot --model v5 --ref-encoder HSVC-Base-48k_v5_21M_ref_encoder_fp16.pth -r target_ref.wav -i input.wav -o out.wav

# Real-time chunked streaming one-shot conversion (uses StatefulHSVCStreamer on V5, down to 20 ms chunks)
hsvc oneshot --model v5 --ref-encoder HSVC-Base-48k_v5_21M_ref_encoder_fp16.pth -r target_ref.wav -i input.wav -o out_rt.wav --streaming --chunk-frames 4
```

```python
from hsvc import HSVCPipeline, StatefulHSVCStreamer, download_pretrained

ref_enc = download_pretrained("v5-ref-encoder-fp16")
pipe = HSVCPipeline.from_pretrained("v5", ref_encoder_path=ref_enc)
pipe.set_oneshot_reference("target_ref.wav", inject_sid=0, adapt_steps=60)  # optional 6 s 17 KB adaptation

# Offline or streaming file conversion using the cached one-shot voice
pipe.convert_oneshot_file("input.wav", "out.wav", streaming=True, chunk_frames=4, auto_pitch=0.85)

# True ring-buffer incremental real-time chunks (100 Hz feature chunks -> 48 kHz audio, <= 47.5 ms lookahead)
streamer = StatefulHSVCStreamer(pipe.model, sid=0)
# wav_chunk = streamer.stream_chunk(c_chunk, f0_chunk, vuv_chunk, e_chunk, hf_chunk)
```

### Multilingual Text-to-Speech (`HSTTS` / `hsvc.tts`)

`HSTTS` learns to predict the frozen HSVC V5 encoder's 256-dimensional content latent and four prosody controls at 50 Hz. The paired HSVC V5 decoder (or any user's fine-tuned HSVC V5 voice, or one-shot `HSVCReferenceEncoder`) renders them at 48 kHz.

Install the IPA frontend with `pip install "hsvc[tts]"` (or `pip install -e ".[tts]"` from source). On first generation, HSVC downloads and verifies [HSTTS-Base-48k_v5_31M](https://huggingface.co/IAHispano/HSTTS-Base-48k_v5_31M) and the paired HSVC V5 decoder. Checkpoints are cached under `~/.cache/hsvc/` (or `$HSVC_CACHE_DIR/`).

```bash
hsvc tts --list-speakers
hsvc tts --lang es --steps 8 \
  --text "Hola. ¿Escuchaste ese ruido?" --output saludo.wav
```

To train a new TTS checkpoint with HSVC V5:

```bash
hsvc train-tts --config tts_medium --hsvc-ckpt v5 --manifest manifest.json \
  --feat-dir features --transcripts transcripts.jsonl --output-dir runs/hstts
```

## Installation

Requires Python 3.10 or later.

```bash
pip install hsvc
```

Or with optional extras (training telemetry, FAISS index retrieval, and native 9-language TTS):

```bash
pip install "hsvc[all]"
```

For local development from source:

```bash
git clone https://github.com/IAHispano/HSVC.git
cd HSVC
pip install -e ".[all,dev]"
```

<details>
<summary>Optional dependencies</summary>

```bash
pip install "hsvc[ui]"       # Minimal standalone Gradio web UI (hsvc ui / python app.py)
pip install "hsvc[train]"    # TensorBoard and spectrogram/audio diagnostics
pip install "hsvc[faiss]"    # FAISS feature retrieval (.index support)
pip install "hsvc[tts]"      # eSpeak IPA frontend for multilingual HSTTS
pip install "hsvc[swiftf0]"  # ONNX Runtime CPU backend for SwiftF0 / auto F0
pip install "hsvc[all]"      # Training telemetry, FAISS, and TTS extras
pip install "hsvc[dev]"      # pytest, build, twine
```

</details>

> Install the PyTorch and torchaudio builds appropriate for your hardware (CUDA, ROCm, or CPU).

## Quickstart

### Standalone Gradio Web UI (No Applio Required)

Try Voice Conversion (Speaker, Fine-Tuned, One-Shot, Batch, and Streaming), Multilingual `HSTTS`, standalone Dataset Preparation & Training, and Checkpoint Tools in a single minimal Gradio app:

```bash
pip install "hsvc[ui]"
hsvc ui              # or: python app.py  /  python -m hsvc.app --port 7860
```

### Command line

Convert an audio file using the official pretrained model:

```bash
hsvc infer --model v5 -i input.wav -o output.wav --speaker exp_ex01 --pitch 0
```

To discover the available pretrained speakers:

```bash
hsvc infer --model v5 --list-speakers
```

### Python

```python
from hsvc import HSVCPipeline

pipe = HSVCPipeline.from_pretrained("v5")  # or "v5-fp16"

print(pipe.list_speakers()[:10])

pipe.convert_file(
    "input.wav",
    "output.wav",
    speaker_id="exp_ex01",  # Speaker name or integer ID
    pitch_shift=0.0,        # Semitones
    streaming=False,
)
```

The pretrained generator, RMVPE, and SpIn v2 embedder weights are downloaded and SHA-256 verified automatically. Files are stored in `~/.cache/hsvc` by default; set `HSVC_CACHE_DIR` to use another directory.

The examples above convert to an existing pretrained speaker. For a custom target voice, see [fine-tuning](#fine-tuning).

### Multi-rate inference

The same 48 kHz checkpoint can be adapted to any supported sample rate (`16000–48000 Hz`) without retraining:

```python
pipe_32k = HSVCPipeline.from_pretrained("v5-fp16", target_sr=32000)
pipe_32k.convert_file("input.wav", "output_32k.wav", speaker_id="exp_ex01")
```

You can also batch-convert a directory at 40 kHz using a local HSVC checkpoint:

```bash
hsvc infer --model my_voice.pth -i ./inputs/ -o ./outputs/ --target-sr 40000
```

## Pretrained models

The official [HSVC-Base-48k_v5_21M](https://huggingface.co/IAHispano/HSVC-Base-48k_v5_21M) release is hosted on Hugging Face.

| Model alias | Component | File | Size |
| :--- | :--- | :--- | ---: |
| `v5` *(default)* | FP32 generator (`48000_v5`, 330k from scratch) | `HSVC-Base-48k_v5_21M.pth` | 83.24 MiB |
| `v5-fp16` | FP16 generator (`48000_v5`, 330k from scratch) | `HSVC-Base-48k_v5_21M_fp16.pth` | 41.66 MiB |
| `v5-disc` | 12-head `MultiDomainSANDiscriminator` | `HSVC-Base-48k_v5_21M_d.pth` | 19.42 MiB |
| `v5-ref-encoder` | One-Shot `HSVCReferenceEncoder` (FP32) | `HSVC-Base-48k_v5_21M_ref_encoder.pth` | 10.10 MiB |
| `v5-ref-encoder-fp16` | One-Shot `HSVCReferenceEncoder` (FP16) | `HSVC-Base-48k_v5_21M_ref_encoder_fp16.pth` | 5.06 MiB |

```bash
hsvc download --all  # v5 generator, RMVPE, and SpIn v2
hsvc download --model v5 v5-fp16 v5-disc v5-ref-encoder-fp16
```

<details>
<summary>SHA-256 checksums</summary>

| Model alias | SHA-256 |
| :--- | :--- |
| `v5` | `aa37d08b03a6e0ee31852fcae65314fe490428192ed435674ee5dceae5be3763` |
| `v5-fp16` | `52835da0d3c95834ec86808d35d31680c5dd930c1915c9ad74bc6efb9efca5eb` |
| `v5-disc` | `c463d0f088550739a5851e3f36e841d3004d5f1d2e17d99daa5f0a7fc17c58ce` |
| `v5-ref-encoder` | `c53e15efa0726497f5c20a0d91e5bf066ef48d6c67976c4159ace5df518aa784` |
| `v5-ref-encoder-fp16` | `7be85ce8508065d1a5ac97ec5c90782688c7e671e813801626a8e6625c456091` |

</details>

## Streaming and integration

The high-level pipeline supports windowed streaming through `streaming=True` in Python or `--streaming` in the CLI:

```bash
hsvc infer --model logs/my_voice/my_voice.pth -i input.wav -o out.wav \
  --noise-gate-db -50 --streaming
```

### Low-level API

For custom inference engines, real-time streaming servers, or audio plugin hosts, HSVC exposes its generator and streaming synthesizer directly:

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

1. Builds a manifest and extracts sharded int8+scale `SpIn v2` and RMVPE/Hybrid pitch features into `logs/my_voice/prepared/`.
2. Downloads and verifies the pretrained generator (`v5`) and 12-head `MultiDomainSANDiscriminator` (`v5-disc`).
3. Adapts timbre, backbone, and lightly regularized `content_down` with domain-invariant pitch/spectral/bandwidth augmentations.
4. Exports the resulting checkpoint to `logs/my_voice/my_voice.pth`.

Additional options include `--fp16-export`, `--sample-rate auto` (or an explicit rate like `--sample-rate 40000`) for modulation-gated Auto-SR multi-rate fine-tuning, `--manifest` with `--feat-dir` for pre-extracted features, `--from-scratch` for scratch training, and `--exp-dir logs/my_voice` for experiment directories.

### One-click from-scratch pretraining (V5)

To train `48000_v5` from scratch with no pretrained weights on a single consumer GPU, run the launcher from inside the repo. It installs the environment, downloads the 756 h corpus and precomputed features, picks the batch size for your VRAM, and resumes automatically if interrupted.

```bash
bash scripts/train_v5_from_scratch.sh          # Linux
scripts\train_v5_from_scratch.bat              # Windows (double-click works)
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
hsvc convert-sr --input v5 --out-dir ./converted --rates 32000 40000 44100 48000 --fp16
```

Inspect a checkpoint:

```bash
hsvc info my_voice.pth
```

## CLI reference

| Command | Purpose |
| :--- | :--- |
| `hsvc ui` | Launch the minimal standalone Gradio web UI |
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
    C[SpIn v2 · 768-d] --> B[GRL content bottleneck · 256-d]
    P[F0 · voicing · energy] --> F[19-d prosody frontend]
    T[Target speaker ID or RefEncoder] --> M[Timbre memory bank · 16 prototypes]
    B --> N[100 Hz ConvNeXt-FiLM backbone]
    F --> N
    M --> N
    N --> R[200 Hz sub-frame refiner]
    R --> H[1D spectral head]
    R --> D[Causal Spec2D refiner · CausalFreqGroupNorm]
    P --> S[Closed-form O-C harmonic & glottal noise excitation]
    S --> A[STFT analysis]
    A --> D
    D --> K[256-band complex min-phase filters]
    H --> K
    A --> K
    K --> I[Half-hop polar harmonic + OLA iSTFT]
    I --> L[Exact-linear soft limiter ±0.85 + -240 dBFS silence gate]
    L --> O[48 kHz converted audio]
```

The released **HSVC V5** generator (`48000_v5`, 21.80M) uses native `spin-v2` conditioning, two bandlimited harmonic excitation channels (aligned and seven-class golden-angle phase-scattered), three glottal-modulated noise channels, per-frame `CausalFreqGroupNorm` (30 ms ConvNeXt/Spec2D block lookahead, ≤50 ms total neural+STFT horizon with bit-exact 0.00 leakage past 50 ms when `reduce_artifacts=False`), and learned complex filters on a **256-band Slaney Mel grid**. At 48 kHz, synthesis uses a 2048-point FFT, 20 ms Hann window, and 5 ms hop, paired with half-hop polar-interpolated shifted harmonic synthesis at inference to eliminate 200 Hz comb lines (−1.79 dB). The output passes through `soft_headroom_limit`, which is the exact identity below ±0.85 (−151.5 dB sub-knee IMD) and soft-clips smoothly up to ±0.995, replacing legacy global `tanh`.

Training uses a 5.06M 12-head `MultiDomainSANDiscriminator` with five period branches, three compressed-STFT branches, three HF-phase branches, and one 3–24 kHz Hilbert-envelope branch. On top of multi-scale Mel/STFT losses, it adds `HarmonicPeakValleyLoss`, a cross-speaker `swap_contrast_loss`, `SubbandEnvelopeLoss`, 45 Hz high-pass target alignment, and a decoupled ContentVec cross-speaker phonetic anchor during Stage-3 uncaging.

The earlier experimental `LinearFIRVocoder` (19.51M, `HSVC-FIR`) replaced STFT filtering with time-varying FIR synthesis and a fused Triton kernel, but showed lower noise and reverb robustness and 2× higher offline VRAM; see Section 3.4 and Section 6.1 of the report.

See Figure 1 and Sections 3–4 of the [paper](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper.pdf) for the full architecture, inference artifact controls, and formal DSP proofs (Appendix A).

### Training corpus

The training split contains **729.80 hours** across 566,485 clips and 597 dataset-scoped speaker IDs, with 15 language labels (755.97 h total including 4.37 h seen validation and 21.80 h disjoint source holdout). The manifest includes speech, singing, and a synthetic Vietnamese speech subset documented in `paper/data/corpus_sources.json`. The pretraining recipe uses modality-aware XLS-R temperature sampling (75% speech / 25% singing, language exponent 0.5), a gradient-reversal content regularizer, cross-speaker swap objectives, and multi-resolution spectral and adversarial losses.

See Section 4, Section 7, Appendix B, and Appendix C of the report for the audited split construction, source inventory, and provenance details.

## Evaluation

The following results are reported in the [paper](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper.pdf). The protocols measure different aspects of the system and should not be interpreted as a single quality or latency benchmark.

### Model size

| Component | **HSVC V5 (default)** | HSVC v4.1 | HSVC-FIR | RVC v2 (48 kHz) |
| :--- | ---: | ---: | ---: | ---: |
| Generator | **21.80M** | 21.80M | 19.51M | 37.64M (55.2M deploy) |
| Discriminator | **5.06M** | 5.06M | 5.06M | 71.41M |
| One-Shot RefEncoder | **2.64M** (5.06 MiB FP16) | — | — | — |

Parameter count alone does not establish a quality or speed advantage.

### `vc-benchmark` leaderboard (selected rows)

| Configuration | VC Score ↑ | W–L | Pitch F1 ↑ | RMS r ↑ | SV Target / Shift ↑ | HF 8–20 kHz (dB) | 80 ms compute / VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` (100k, 145 spk) | **70.8** ± 1.0 | 21–0 | **0.806** | 0.906 | **0.835 / +0.107** | −22.6 | 9.8 ms / 1670 MB |
| `v2` (156k) | 70.2 ± 1.0 | 16–0 | 0.780 | **0.908** | 0.811 / +0.066 | −25.2 | 9.9 ms / 1639 MB |
| `v3` (350k) | 69.5 ± 1.0 | 12–3 | 0.786 | **0.908** | 0.818 / +0.083 | −25.0 | 9.8 ms / 1693 MB |
| `v4.1` (15k) | **69.9** ± 1.0 | 15–1 | 0.790 | 0.907 | 0.815 / +0.072 | **−19.9** | 10.2 ms / **1631 MB** |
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

#### Matched `p225` comparison: HSVC V5 vs. HSVC v4.1 vs. RVC v2 (804 utterances)

Trained on identical 213 VCTK `p225` PCM-24 clips (`723.87 s`), identical `PairedBatches` (`seed=42`), shared RMVPE pitch contours, and shared FAISS IVF indices (`nprobe=8`, `pitch=0`), evaluated across **804 unseen utterances** (384 EN VCTK, 348 ES 16 kHz FLEURS, 72 multilingual singing clips) on an RTX 3060 Ti:

| Cohort / Metric | RVC v2 (200e, 44 min) | HSVC v4.1 CVec (100e, `ir=0.75`) | **HSVC V5 `spin-v2` (100e, `ir=0.0` / `0.30`)** |
| :--- | ---: | ---: | ---: |
| **EN (384)** WER ↓ / Pitch F1 ↑ / LUFS sd ↓ | 9.70% / 0.779 / **1.0 dB** | **9.16%** / **0.838** / 1.4 dB | 10.02% / 10.21% · 0.829 / 0.828 · 1.3 dB |
| **EN (384)** WavLM ↑ / WeSpk ↑ | **0.920** / **0.731** | 0.901 / 0.669 | 0.846 / 0.863 · 0.633 / 0.649 (`ir=0.75`: 0.896 / 0.669) |
| **ES (348, 16k)** WER ↓ / Pitch F1 ↑ / RMS r ↑ | 21.22% / 0.817 / 0.868 | 17.85% / **0.835** / 0.967 | **14.99%** / **16.71%** · 0.831 / 0.830 · **0.973** / 0.972 |
| **ES (348, 16k)** WavLM ↑ / WeSpk ↑ | **0.853** / **0.715** | 0.805 / 0.632 | 0.764 / 0.789 · 0.595 / 0.623 (`ir=0.75`: **0.866** / 0.685) |
| **Singing (72)** Pitch F1 ↑ / RMS r ↑ / LUFS sd ↓ | 0.908 / 0.933 / 1.3 dB | 0.943 / **0.965** / 1.0 dB | **0.944** / **0.965** / **0.9 dB** (`ir=0.30`) |
| **Singing (72)** WavLM ↑ / WeSpk ↑ | **0.834** / **0.633** | 0.813 / 0.540 | 0.765 / 0.780 · 0.444 / 0.475 (`ir=0.75`: 0.824 / 0.543) |
| **Runtime** Offline ×RT ↑ / 80 ms Stream ↓ / VRAM ↓ | 10.3× / N/A / 1,838 MB | **81.8×** / 10.1 ms / **1,642 MB** | 41.2× (FAISS) / 79.1× (isolated) · **9.9–10.4 ms** · **186 MB** gen stream |
| **Artifacts** Silence floor ↓ / 200 Hz comb ↓ | −52.8 dBFS / 5.34 dB | **−240.0 dBFS** / 2.88 dB | **−240.0 dBFS** / **−1.79 dB** |

See Section 6.3 of the [paper](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper.pdf) and the companion [`vc-benchmark` paper](https://github.com/IAHispano/vc-benchmark/blob/main/paper/VC_Benchmark_Paper.pdf) for the full 18-system, 10-paradigm comparison against 14 external zero-shot SOTA baselines plus `ShiroRVC`.

### Multi-rate synthesis

One 48 kHz checkpoint can be adapted to 32, 40, and 44.1 kHz without retraining. Across six held-out clips, output level drift stays within ±0.033 dB and sub-Nyquist log-PSD correlation is 0.979–0.998 against resampled 48 kHz output. This is a spectral agreement diagnostic, not a listening test.

### Reproducibility & Open-Science Artifacts

The repository includes anonymized benchmark rows, provenance records, SHA-256 checksums (`paper/data/SHA256SUMS.txt`), a structured [Model Card](https://github.com/IAHispano/HSVC/blob/main/MODEL_CARD.md), machine-readable [CITATION.cff](https://github.com/IAHispano/HSVC/blob/main/CITATION.cff), controlled ablation scripts, and DSP validation tools. From the repository root:

```bash
python paper/reproduce_paper.py --verify-only
python paper/benchmark_analysis.py --test
python paper/run_v5_ablation.py --device cuda
python paper/dsp_validation.py
python paper/engineering_checks.py
```

The 23-configuration leaderboard reproduces with `vc-bench-eval` from [IAHispano/vc-benchmark](https://github.com/IAHispano/vc-benchmark). See Appendix C of the report for commands, JSON logs, and SHA-256 digests. Historical waveform reruns require original data and software revisions that are not fully recorded.

## Limitations and responsible use

- **Blinded human listening tests (ITU-T P.800)** separating speech, singing, and vocal-color transfer across multiple unseen target speakers remain open alongside our automated benchmarks.
- **Zero-shot unseen-speaker similarity:** The 2.64M `HSVCReferenceEncoder` enables fast one-shot VC, vocal-color transfer, and one-shot TTS, but trails multi-step diffusion/flow baselines on unseen-speaker WeSpeaker similarity (`0.331` EN zero-shot vs. `0.658–0.669` fine-tuned). Single-speaker fine-tuning (`13 min`) remains recommended for maximum unseen target identity.
- **Reverberation and pink-noise gating:** Room reverberation remains the hardest acoustic degradation across all evaluated architectures, and `HSVC V5 Multi-Spk` shows `33.3%` spurious voicing on pure pink noise (`4.5%` on `One-Shot`).
- **End-to-end waveform causality:** While `CausalFreqGroupNorm` strictly bounds generator lookahead within `50 ms` (`reduce_artifacts=False`), replacing offline zero-phase 45 Hz `sosfiltfilt` preprocessing with a stateful causal IIR `sosfilt` filter remains future work for fully waveform-causal live deployment.
- **Consent and licensing:** Obtain explicit consent from target speakers for training, conversion, and distribution; do not use the project for impersonation or fraud. The MIT source license does not establish clearance of all training-audio rights (including GTSinger's noncommercial/share-alike license and a synthetic Vietnamese TTS subset documented in `paper/data/corpus_sources.json`). See Section 7 of the paper.

Report suspected misuse to [blaise@applio.org](mailto:blaise@applio.org).

## Citation

If you use HSVC in your research, please cite the paper:

```bibtex
@article{aznar2027hsvc,
  title={{HSVC}: Harmonic--Spectral Voice Conversion},
  author={Aznar, Pascal},
  year={2027},
  journal={Preprint},
  url={https://github.com/IAHispano/HSVC}
}
```

- [Paper — Full Version (20-page PDF)](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper.pdf)
- [Paper — Compact Conference Version (5-page PDF)](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Paper_Compact_5p.pdf)
- [LaTeX source and reproducibility artifacts](https://github.com/IAHispano/HSVC/tree/main/paper)
- [arXiv submission archive](https://github.com/IAHispano/HSVC/blob/main/paper/arxiv_submission.tar.gz)

## Related projects

- [**vc-benchmark**](https://github.com/IAHispano/vc-benchmark) — reproducible voice conversion evaluation suite.
- [**HSVocoder**](https://github.com/IAHispano/HSVocoder) — standalone mel / mel+F0 neural vocoder.

## License

The HSVC package source is released under the [MIT License](https://github.com/IAHispano/HSVC/blob/main/LICENSE). The checkpoint repository displays MIT metadata; underlying corpus terms, speaker permissions, and checkpoint redistribution rights require separate review. See Section 7 of the paper.
