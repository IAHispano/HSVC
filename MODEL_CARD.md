# Model Card — HSVC Base 48k V5 (`HSVC-Base-48k_v5_21M`) & Companion Artifacts

Following Mitchell et al. (2019), *Model Cards for Model Reporting*, this card documents the architecture, intended use, training data provenance, quantitative evaluation, controlled ablations, known limitations, and responsible-use boundaries for **HSVC V5**.

---

## 1. Model Details

| Field | Value |
| :--- | :--- |
| **Model Name** | `HSVC-Base-48k_v5_21M` (with `HSVC-Base-48k_v5_21M_ref_encoder` and `HSTTS-Base-48k_v5_31M`) |
| **Developer** | Pascal Aznar (AI Hispano) |
| **Version / Release** | `v5.0.0` (330,000 from-scratch pretraining steps; config `48000_v5.json`) |
| **Architecture** | 21.80M causal 48 kHz harmonic–spectral iSTFT generator (`SpIn v2` 768→256-d GRL bottleneck, 16-prototype `NeuralTimbreBank`, 8×100 Hz + 4×200 Hz `StreamingConvNeXtFiLMBlock`, closed-form $\mathcal{O}(C)$ bandlimited excitation, 4× `Causal Spec2D` with per-frame `CausalFreqGroupNorm`, liftered linear minimum-phase 256-band Slaney-Mel filters, half-hop polar iSTFT, exact-linear `±0.85` soft limiter, `-240 dBFS` silence gate) |
| **Companion Modules** | 5.06M 12-head `MultiDomainSANDiscriminator` (`v5-disc`), 2.64M (`5.06 MiB` FP16) `HSVCReferenceEncoder` (`v5-ref-encoder`), 30.64M 9-language eSpeak-IPA OT-CFM `HSTTS` (`HSTTS-Base-48k_v5_31M`) |
| **Native Sample Rate** | 48 kHz (prefix-sliced multi-rate inference & modulation-gated `Auto-SR` across 16–48 kHz) |
| **Code License** | MIT (`LICENSE`) |
| **Checkpoint Rights** | Pretrained weights aggregate heterogeneous third-party corpora (see Section 3); no commercial-use warranty is granted without an independent corpus licensing review. |
| **Technical Report** | [`paper/HSVC_Technical_Report.pdf`](paper/HSVC_Technical_Report.pdf) |
| **Contact** | `blaise@applio.org` |

---

## 2. Intended Use & Out-of-Scope Uses

### Primary Intended Uses
- **Research & Benchmarking:** Reproducible speech/singing voice conversion, causal real-time vocoding, and unified VC+TTS synthesis research.
- **Consented Voice Adaptation & Creative Audio:** Fine-tuned single-speaker conversion (13 min on an 8 GB GPU), zero-shot vocal-color styling (e.g., rap vs. melodic singing within the same consented vocalist), and multilingual speech synthesis using consented speaker recordings.
- **Low-Latency Real-Time Streaming:** Live 40–160 ms chunked voice conversion on consumer GPUs (`9.9–11.0 ms` median chunk compute, `174–186 MiB` generator VRAM).

### Out-of-Scope & Prohibited Uses
- **Non-consensual voice cloning, impersonation, fraud, or deception.** Explicit informed consent from the target speaker is mandatory before training, fine-tuning, converting, or distributing converted speech or singing.
- **Biometric spoofing or bypassing speaker verification systems.**
- **Safety-critical clinical, legal, or forensic audio reconstruction.**

---

## 3. Training Data & Compute Provenance

- **Training Split (`paper/data/corpus_summary.json`):** `729.80 hours` (`566,485` clips, `597` dataset-scoped speaker IDs, `15` language labels), plus `4.37 h` seen-speaker validation and `21.80 h` strictly disjoint source holdout (`755.97 h` total; `0` clip overlap and `0` speaker overlap between training and holdout).
- **Modality Balancing:** Hierarchical XLS-R temperature sampling ($\alpha = 0.5$) balanced to `75%` speech / `25%` singing.
- **Licensing & Synthetic Data Transparency (`paper/data/corpus_sources.json`):** Aggregates public speech and singing corpora with heterogeneous licenses (CC-BY, CC-BY-NC, CC-BY-NC-SA including GTSinger's noncommercial/share-alike terms, and a synthetic-speech Vietnamese TTS subset documented explicitly in `paper/data/corpus_sources.json`).
- **Training Compute & Estimated Footprint:**
  - `HSVC-Base-48k_v5_21M`: 330k steps from scratch on **1 × NVIDIA GeForce RTX 3060 Ti (8 GB)** (~43 GPU-hours, ~8.6 kWh wall power at ~200 W TDP, ≈ €1.8 electricity at €0.21/kWh).
  - `HSVCReferenceEncoder`: 35k steps (Phase A 10k + Phase B 25k) on 1 × RTX 3060 Ti (~65 min).
  - `HSTTS-Base-48k_v5_31M`: 120k steps on 286,950 eSpeak-IPA clips across 9 languages on 1 × RTX 3060 Ti.

---

## 4. Quantitative Evaluation Summary

Evaluated on a single RTX 3060 Ti (`PyTorch 2.11.0+cu128`) via [`IAHispano/vc-benchmark`](https://github.com/IAHispano/vc-benchmark):

- **Suite 1 (4,320 paired evals, 16 models × 9 unseen domains × 5 conditions × 3 disjoint targets):**
  - Composite VC Score: **67.8 ± 1.8** (Multi-Spk, clip-clustered `± 4.0`) / **67.6 ± 1.8** (One-Shot, `± 3.8`), tied `#1` (`14–0` Holm–Bonferroni, $\alpha=0.05$). *Disclosure: Suite 1's 3 targets belong to V5's 597-speaker training pool; Suite 3 evaluates strictly unseen `p225`.*
  - Pitch-Agnostic `VC-NoF0`: **64.2 ± 2.0** (`13/0/2`, statistically tied with `YingMusic-SVC` `63.4` and `Seed-VC Speech` `63.1`).
  - Forensics: `-240.0 dBFS` pure silence & inter-phrase pauses, `1.23 dB` ITU-R BS.1770-4 LUFS SD (Multi-Spk), `79.1× RT` offline, `9.9 / 14.4 ms` 80 ms streaming.
- **Suite 2 (+12 st Octave-Up Transposition, 448 evals):** **0.918–0.922** Pitch F1 (`4.1%–4.2%` octave error vs. `17.0%–50.5%` across external F0-conditioned models).
- **Suite 3 (Matched VCTK `p225`, strictly unseen target, 804 full / 128 screen utterances):**
  - Fine-tuned 100e (`13 min`, `ir=0.0 / 0.30`): **14.99% / 16.71%** full 348-clip ES WER (`13.84% / 15.40%` screen) vs. `21.22%` (`20.89%` screen) for 200e RVC v2 (`44 min`); **0.944** singing Pitch F1; **0.973** ES RMS corr; **`-1.79 dB`** 200 Hz comb.
  - One-Shot (`5.06 MiB` RefEnc): `7.56%` EN WER, `13.58%` ES WER, **0.958** singing Pitch F1, `73.9× RT`.
- **Controlled Single-Component Ablations (`paper/data/v5_component_ablation.json`):**
  - Silence gate removes `+162.4 dB` of silence/pause leakage (`-77.6 → -240.0 dBFS`).
  - Half-hop polar shifted harmonic synthesis adds `-6.0 dB` 200 Hz decoder-hop sideband rejection (`-20.0 → -26.0 dB`) for `5.1%` generator overhead.
  - Exact-linear soft limiter (`±0.85`) preserves real vocal peaks untouched (`0.749`) vs. `-1.44 dB` compression under legacy `tanh` (`0.635`).
  - Live incremental streaming (`40 / 80 / 160 ms`): `10.2–10.9 ms` p50 (`10.6–11.0 ms` p95), `174–186 MiB` generator VRAM, `0.996–0.997` offline RMS parity, `0.00` future leakage past `50 ms`.

---

## 5. Known Limitations & Failure Modes

1. **No Blinded Human Listening Study Yet:** Objective metrics (ContentVec, RMVPE, WavLM-SV, WeSpeaker, wav2vec2 CTC) are proxies; formal ITU-T P.800 / ITU-R BS.1534 MUSHRA listening tests remain open (tooling provided via `vc-bench-listen` in `vc-benchmark`).
2. **Zero-Shot Unseen-Speaker Similarity:** `HSVCReferenceEncoder` (`2.64M`) trails 25-step diffusion/flow baselines (`Seed-VC`, `YingMusic-SVC`) on unseen-speaker WeSpeaker similarity (`0.331` EN zero-shot vs. `0.658–0.669` fine-tuned). Fine-tuning (`13 min`) is recommended when maximum unseen speaker identity is required.
3. **Pink-Noise Spurious Voicing:** `HSVC V5 Multi-Spk` shows `25.4–33.3%` spurious voicing on pure `-20 dBFS` broadband pink noise (`4.5%` on `One-Shot`), mechanistically linked by our ablation (`paper/data/v5_component_ablation.json`) to upper-band unvoiced noise tapering (`25.4% → 15.9%` when disabled, trading off `-0.79 dB` click crest).
4. **Room Reverberation:** Heavy room reverberation degrades feed-forward conversion more strongly than 25-step flow/diffusion models (`-9.9` vs. `-5.2` to `-7.0` mean degraded drop).
5. **Cross-Lingual FAISS Index Bias:** High English-index blending (`ir=0.75`) degrades Spanish intelligibility (`13.84% → 29.68%` WER); keep `ir=0.0` for cross-lingual conversion and `ir=0.30` for balanced same-language use.
6. **Preprocessing Causality:** Offline zero-phase 45 Hz `sosfiltfilt` preprocessing should be replaced with stateful causal IIR `sosfilt` for fully waveform-causal live microphone chains.
