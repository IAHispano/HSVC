# HSVC Research & Publication Roadmap

Tracked checklist for bringing `HSVC_Technical_Report.pdf` to full publication readiness. Items marked `[x]` are implemented and backed by archived JSON/scripts in `paper/data/`; items marked `[ ]` await external baselines, matched single-component ablations, causal streaming refinements, or human listening evaluation.

> **Version naming:** **`v4`** denotes the time-domain `LinearFIRVocoder` architecture (`48000_v4.json`, 19.51M G / 5.06M 12-head SAN D, trained to `40k` steps). **`v4.1`** / **`v4.1.1`** denotes the released `Spec2D` + `soft_headroom_limit` + 12-head SAN + HNR/swap-contrast architecture (`48000_v4_spec.json`, 21.80M G / 5.06M 12-head SAN D, ContentVec, trained to `20k` steps, peaking at `15k`). **`v5`** (code config `48000_v4_2_spin.json` → `48000_v5.json`, planned release candidate default `HSVC-Base-48k_v5_21M`) denotes the first 100% from-scratch native `spin-v2` + `CausalFreqGroupNorm` (exact `0.0` future leak beyond 50 ms) + 12-head SAN foundation model on the 756h multilingual corpus (Stage-1 `150k` complete; Stage-2 `150k → 300k` active, extensible up to `500k`).

---

## Product & Training Roadmap — 2 Products × 2 Modes (Unified HSVC V5 Engine)

All four offerings share the **exact same frozen 21.8M 48 kHz HSVC V5 acoustic synthesizer** (`-240 dBFS` silence floor, exact 50 ms bounded lookahead, multi-SR reference-grid invariance) and the **exact same standalone ~2.4M (`~4.8 MB` FP16) `HSVCReferenceEncoder` sidecar**:

| Product | Mode | Core Artifacts | Status |
|---|---|---|---|
| **1. HSVC VC** | **1A. Trained / Fine-Tuned** | `HSVC-Base-48k_v5_21M{.pth,_fp16.pth,_d.pth}` | **In progress** (Stage-2 `150k → 300k`, up to `500k`) |
| **1. HSVC VC** | **1B. One-Shot / Vocal-Color** | Frozen V5 + `HSVC-Base-48k_v5_21M_ref_encoder.pth` | **Next** (~1–1.5h standalone training on frozen V5) |
| **2. HSVC TTS** | **2A. Trained / Native Voice** | `HSTTS` (`spin-v2` control frontend) + frozen V5 (`sid` / fine-tuned VC model + optional Style LoRA) | **Planned** (after VC One-Shot) |
| **2. HSVC TTS** | **2B. One-Shot Zero-Shot** | `HSTTS` + `StylePromptEncoder` + **same `v5_ref_encoder.pth`** + frozen V5 | **Planned** (reuses 1B encoder + 2A frontend) |

### Ordered Training & Release Checklist

1. **Stage 1 — HSVC V5 Base VC (Trained Mode — Active)**
   - [x] Stage-1 from-scratch pretraining (`0 → 150k` steps, `spin-v2` + `CausalFreqGroupNorm`, RTX 3060 Ti, ~17.6h / ~€1 electricity) + GPU milestone & `p225` diagnostic (`ES WER 13.84%` at `ir=0`, beating `v4.1 FT3` `17.58%`).
   - [ ] Complete Stage-2 continuation (`150k → 300k` steps with `--reset-scheduler --swap-every 2 --content-anchor-weight 14.0 --content-anchor-hinge 0.87`); evaluate `150k–300k` milestones on GPU and extend up to `500k` only if metrics are still climbing.
   - [ ] Lock peak V5 checkpoint → run official `vc-benchmark`, matched 804-utterance `p225` `spin-v2` fine-tuning, and the **19-configuration, 10-paradigm external SOTA GPU benchmark** (`Seed-VC`, `YingMusic-SVC`, `MeanVC 2`, `FreeSVC`, `HierSpeech++ 48k`, `FACodec v2`, `vec2wav 2.0`, `Chatterbox S3Gen`, `OpenVoice v2`, `FreeVC-24`, `kNN-VC`, `LinearVC`, `RVC v2`, `ShiroRVC`).
   - [ ] Publish `IAHispano/HSVC-Base-48k_v5_21M` (HF + `IAHispano/Applio` mirror), set **`v5`** as default across `HSVC` and `Applio`, and finalize `HSVC_Technical_Report.pdf` + `arxiv_submission.tar.gz`.

2. **Stage 2 — HSVC V5 Reference Encoder (VC One-Shot & Vocal-Color Mode)**
   - [ ] Implement `hsvc/vc/train_ref_encoder.py` to train standalone `HSVCReferenceEncoder` (`~2.4M` params, `~4.8 MB` FP16) against the **frozen V5 generator** (zero V5 weight changes):
     - **Phase A (~10 min)**: Latent alignment (`SmoothL1 + Cosine`) onto V5's 597-speaker `NeuralTimbreBank` `(global_emb, 16 proto_values)`.
     - **Phase B (~45–60 min)**: End-to-end frozen-generator acoustic refinement with **50% disjoint same-utterance segments** (captures intra-speaker vocal color / delivery: breathy vs. belted, dark vs. bright) + **50% cross-utterance same-speaker pairs** (generalizes zero-shot speaker identity to unseen voices), using multi-res STFT + log-mel + light timbre-bank anchor.
   - [ ] Benchmark **HSVC V5 One-Shot** on the exact same zero-shot `p225` split against all 14 external zero-shot SOTA baselines + verify intra-speaker vocal-color switching (keeping melody & timing fixed).
   - [ ] Publish `HSVC-Base-48k_v5_21M_ref_encoder.pth` alongside `v5` on HF (`HSVCPipeline(model_path="v5", ref_encoder_path=...)`).

3. **Stage 3 — HSVC V5 Native TTS (Trained Mode)**
   - [ ] Align `hsvc/tts/` control targets to V5's `spin-v2` latent space (`260-d`: `256-d` content bottleneck + F0/VUV/energy/HF) and train multilingual **HSTTS** foundation checkpoints (`tts_small` / `tts_base` / `tts_medium`) over the 756h corpus + transcribed multilingual speech.
   - [ ] Validate **native Applio VC model reuse**: any user's fine-tuned HSVC V5 voice speaks directly via `HSVCTTSPipeline` (`sid=0`, zero separate TTS vocoder) with optional lightweight `Style LoRA` (`hsvc/tts/lora.py`) for speaker-specific cadence/prosody.

4. **Stage 4 — HSVC V5 One-Shot TTS (Zero-Shot Cloning Mode)**
   - [ ] Wire and evaluate `HSVCTTSPipeline(..., ref_encoder_path="v5_ref_encoder")` pairing `StylePromptEncoder` (prosody/rhythm prompt) with the **exact same `HSVC-Base-48k_v5_21M_ref_encoder.pth`** (48 kHz timbre & vocal color) from a single 3–10 s audio clip.
   - [ ] Benchmark **HSVC TTS (Trained & One-Shot)** against external SOTA TTS systems (F5-TTS, Matcha-TTS, Chatterbox / CosyVoice) on WER/CER, speaker similarity, 48 kHz HF fidelity, silence floor, VRAM, and streaming latency, and publish the unified TTS weights on HF.

---

---

## P0 — Technical Correctness & Mathematical Rigor (7/8 Complete)

- [x] **Restrict complete-vocoder linearity claim & run superposition test ($\epsilon_{\mathrm{lin}}$)**
  - Archived in `paper/data/v4_superposition_and_residual.json`: core FIR (no residual) $\epsilon_{\mathrm{lin}} = 1.23 \times 10^{-7}$, frozen residual $\epsilon_{\mathrm{lin}} = 1.23 \times 10^{-7}$, full recomputed Gabor residual $\epsilon_{\mathrm{lin}} = 2.02 \times 10^{-2}$ ($2.02\%$).
- [x] **Clarify distortion probe scope**
  - Explicitly scoped two-tone 440+554 Hz THD+IMD probe (`-151.5 dB` vs `-27.98 dB` at peak `0.70`; `-51.41 dB` vs `-23.37 dB` at peak `0.95`) to the output limiter stage (`paper/data/v4_e2e_triton_and_imd.json`), with full-vocoder end-to-end distortion sweeps tracked under P2.
- [x] **Complete path-by-path generator receptive-field / lookahead proof (`Proposition A.4`) & restore `HSVCStreamer` details**
  - Derived exact Path A (`39.5 ms`), Path B (`45.4 ms`, distinguishing $W_{\mathrm{hp}}=960$ Hann window from $N_{\mathrm{FFT}}=1024$), and Path C (`75.4 ms` worst-case vs `53.54 ms` empirical reach) for `v4` (`LinearFIRVocoder`), and documented `HSVCStreamer`'s 600 ms history, 20 ms configured lookahead, float64 phase carry, shared noise, and 5 ms boundary decay.
- [x] **Validate Gabor residual bound & refine terminology**
  - Updated terminology to *per-band envelope-bounded residual* and measured empirical residual-to-core RMS ratios on `v4 (10k)` (`0.093` utterance-wide; `0.081 / 0.155 / 0.216` framewise p50/p95/max in `paper/data/v4_superposition_and_residual.json`).
- [x] **Document HSTTS glottal conditioning compatibility**
  - Documented current 260-d HSTTS compatibility (`HSVCGenerator` defaults `aperiodicity=0, tension=0` via `decode_from_content` for `v4`, and drives `v4.1` natively with zero unused glottal inputs) and tracked 262-d native glottal prediction under P3.
- [x] **Correct remaining terminology, notation, figure bias, and SHA-256 hashes**
  - Consistently use *continuously differentiable soft limiter with an exact linear pass-through region*; describe vocal tension as a *relative acoustic proxy for upper-harmonic phonation tilt* with documented numerical clamps; defined `SV Shift` formally; removed directional "Better" bias from `Figure 3(c)`; restored `HSVC_Hybrid (min)` in `pitch-benchmark` Table; added Mathematical Notation Table, explicit piecewise $w(f)$, and complete 64-hex SHA-256 digests for `v3`, `v4 (30k/40k)`, and `v4.1 (15k/20k/fp16/d)`.
- [ ] **Implement & validate streaming-compatible preprocessing (`causal_hp` + running tension)**
  - Replace offline zero-phase `sosfiltfilt` 45 Hz HPF with stateful causal IIR `sosfilt` and (for `v4`) utterance-level `nanmedian` tension with a causal EMA / running statistic; measure offline-vs-causal quality delta, run raw-waveform perturbation causality tests, and measure physical audio-loopback latency.
- [x] **Replace `Spec2D` 2D GroupNorm with per-frame `CausalFreqGroupNorm` in `v4.2`**
  - Implemented in `hsvc/vocoder/spectral.py` (`spec_2d_causal_norm=True` in `48000_v4_2_spin.json`, commit `8f9bac9`): normalizes `(C // 8, F)` independently per frame `t` (identical `2C` parameter count), eliminating full-window future leakage (`< 1e-6` beyond 30 ms vs `> 1e-4` for global 2D GroupNorm), matching training convergence (`mel 2.182 -> 0.464` vs `0.455`), and reducing offline-vs-80ms-streaming L1 drift (`0.00368` vs `0.00387`).

---

## P1 — Essential Scientific Validation (6/13 — Active / Next)

- [x] **Evaluate HSVC-v4 (`LinearFIRVocoder`) progression `10k → 40k` & diagnose architectural bottlenecks**
  - Archived in `paper/data/v4_path_a_vs_rc1_benchmark.json`: `v4` climbed `65.9 (10k) → 67.0 (20k) → 67.3 (30k)` (`Stream 80ms: 67.6`, `unseen_gtsinger: 89.4`) and reached `SV Shift +0.050/+0.053` (`SV Target 0.809/0.811`) at `40k`, but plateaued at `66.7/66.9` overall (`Pitch F1 0.743`, `RMS Corr 0.850`, `noisy_snr15 61.0`, `reverb_room 49.0`, `57.5× RT`, `13.6 ms` 80 ms p50, `3,308 MB` VRAM).
  - Diagnosed and fixed general signal-processing bugs in `hsvc` (`aperiodicity.py` proportional Hann-lobe mask $\min(52+0.025f, 0.40f_0)$, `PhaseAlignedSpectralLoss` `2800 Hz` cutoff to stop annihilating random-phase harmonics above `4 kHz`, `HarmonicPeakValleyLoss.swap_contrast_loss`, `LinearFIRVocoder` noise/high-$F_0$ smoothing). Even with fixes, perceptual listening on breathy/high-pitch audio showed `Spec2D` 2D time-frequency convolutions sounded cleaner and less processed than pointwise 1,814-channel FIR synthesis.
- [x] **Train & benchmark HSVC-v4.1 (`48000_v4_spec` — `Spec2D` + `soft_headroom_limit` + 12-head SAN + HNR/swap_contrast) `5k → 20k` (`batch_size=48`, A100)**
  - Archived in `paper/data/v4_path_a_vs_rc1_benchmark.json` (`23` configurations, `18,630` total evaluations): `v4.1` immediately surpassed `v3 (350k)` at `5k` (`69.7`) and **peaked at `15k` with `69.9 ± 1.0` (`15–1` Holm–Bonferroni wins–losses, statistically beating `v3 (350k)` `69.5` and beating `v4 (30k/40k)` by `+2.6 to +3.2 pts`, statistically tied with `v2`/`v3.1`)**, with `CV 0.856`, `Pitch F1 0.790/0.796`, `RMS Corr 0.907`, `SV Target 0.815 (+0.072)`, `Stream 80ms 69.2`, **`HF 8–20 kHz -19.9 / -18.3 dB` (`+5.1 dB` over `v3`'s `-25.0 dB`)**, `81.7× RT`, `10.2 ms` 80 ms p50, and **`1,631 MB` VRAM (`979 MB` stream, `2×` lower than `v4`)**. `20k` (`69.6 ± 1.0`, `RMS Corr 0.908`, `HF -19.5 / -18.2 dB`) confirmed convergence.
- [x] **Isolate additive-noise (`noisy_snr15`) and reverberation (`reverb_room`) regression causes**
  - Controlled comparison between `v4` (`LinearFIRVocoder` + source-extracted $(a_t, \eta_t)$) and `v4.1` (`Spec2D` + same 12-head SAN + same HNR/subband losses + 45 Hz HPF) directly isolated the regression: `v4.1` recovered **`+5.6 pts` on `noisy_snr15` (`61.0 → 66.6`)**, **`+3.6 pts` on `reverb_room` (`49.0 → 52.6`)**, **`+0.057` on `RMS Corr` (`0.850 → 0.907`)**, and **`+0.047` on `Pitch F1` (`0.743 → 0.790`)** while retaining full `+5.1 dB` 8–20 kHz brilliance.
- [x] **Validate downstream single-speaker fine-tuning on `v4.1 (15k)` vs `v3 (350k)` (`p225` A/B)**
  - Archived in `paper/data/v4_p225_finetune_ab.json`: fine-tuning `v4.1 (15k)` on VCTK `p225` for just **30 epochs (`6m10s`, `9 s/epoch` on RTX 3060 Ti)** beat 100-epoch `v3` across all three high-pitch/singing probes (`High_Pitch.wav`: `73.6` vs `73.2`, `SV Target 0.741` vs `0.713`; `m4_soprano`: `68.4` vs `65.8`, `SV Target 0.721` vs `0.649`, `SV Shift +0.150`; `ko_falsetto`: `78.5` vs `76.4`, `SV Target 0.814` vs `0.753`), with visibly deeper inter-harmonic valleys up to 16 kHz.
- [x] **Strict matched single-speaker `p225` comparison: HSVC-v4.1.1 vs RVC v2 (HiFi-GAN) across 804 unseen utterances**
  - Archived in `paper/data/p225_hsvc_v411_vs_rvc.json` (identical 213 PCM-24 clips, verified identical `PairedBatches` `seed=42`, shared ContentVec/RMVPE/FAISS index `nprobe=8`, `index_rate=0.75`, `pitch=0`, frozen wav2vec2 EN/ES CTC, WavLM-SV, WeSpeaker ResNet34-LM, Praat continuity, ITU-R BS.1770 LUFS): domain-invariant fine-tuning + active-RMS calibration (**HSVC-v4.1.1**, 100e / 13 min) beats 200-epoch RVC v2 (44 min) in English WER (`9.16%` vs `9.70%`), Spanish WER (`17.85%` vs `21.22%`, `p < 1e-4`), Pitch F1 on all three cohorts (`0.838/0.835/0.943` vs `0.779/0.817/0.908`, `p < 1e-4`), singing LUFS spread (`±1.0` vs `±1.3 dB`), offline speed (`81.8×` vs `10.3× RT`), native 80 ms streaming (`10.1 ms` vs N/A), silence floor (`-240.0` vs `-52.8 dBFS`), and 200 Hz comb (`2.88` vs `5.34 dB`), while cutting old HSVC's WeSpeaker gap by `60%–70%` (`+0.090` EN / `+0.164` ES / `+0.222` singing, reaching `0.753` vs `0.787` on same-gender female EN).
- [x] **Controlled embedder (`spin-v2`, XEUS), external flow baseline (`ShiroRVC`), and look-ahead limiter screen (`p225` 128 utterances)**
  - Archived in `paper/data/spin_xeus_shiro_experiments.json`: `spin-v2` matches ContentVec's exact speed/VRAM (`94.6M`, `450.6× RT`, `577.5 MB`) and boosts ES WavLM to `0.902` / EN WavLM `0.911` / Singing Pitch F1 `0.957` (requiring native 756h pretraining to avoid cross-lingual FT WER drift); XEUS (`576.5M`, `2,749 MB`, `139× RT`) is ruled out for consumer RT VC; `HSVC v4.1.1` runs `2.4×–3.1×` faster and `3.2×–4.0×` smaller than `ShiroRVC` (`Flow+Nagi2` / `Flow+ChouwaGAN`) while leading EN WavLM, EN Pitch F1, Singing WavLM, and ES WER; BS.1770 look-ahead limiting (`limit_loudness_lookahead`) cuts LUFS sd to `±0.35 / ±0.10 / ±0.03 dB` with zero quality loss.
- [ ] **Complete 756h from-scratch `HSVC v5` (`spin-v2 + CausalFreqGroupNorm`) pretraining & populate final `vc-benchmark` + matched `p225` rows** (Stage-1 `150k` done; Stage-2 `150k → 300k` active on RTX 3060 Ti with `--reset-scheduler --swap-every 2`, extensible to `500k`).
- [ ] **Investigate & push base-model speaker identity transfer (`SV Shift`) beyond `v3`/`v1`** (`v4.1 15k` reached `+0.072` vs `v3` `+0.083` and `v1` `+0.107`): Stage-2 `swap_every=2` + `300k–500k` scaling actively targeting this.
- [ ] **Run full GPU evaluation of the staged 19-configuration, 10-paradigm external SOTA VC benchmark suite** (all 14 external zero-shot systems staged & CPU smoke-verified with `wer=0.0` on probe; ready to run on RTX 3060 Ti right after V5 completes):
  - Trained-speaker / fine-tuned VC (`p225`): `HSVC v5`, `HSVC v4.1.1`, `RVC v2 (48k)`, `ShiroRVC (Flow+Nagi2)`, `ShiroRVC (Flow+ChouwaGAN)`
  - Zero-shot / text-free SOTA VC (14 configs across 8 paradigms): `Seed-VC Speech (25 NFE)`, `Seed-VC Singing 44.1k (25 NFE)`, `YingMusic-SVC 44.1k (25 NFE)`, `MeanVC 2 (1-NFE & 3-NFE causal)`, `FreeSVC (24k SPIN+VITS)`, `HierSpeech++ + SpeechSR-48k`, `FACodec v2`, `vec2wav 2.0`, `Chatterbox S3Gen`, `OpenVoice v2`, `FreeVC-24`, `kNN-VC`, `LinearVC` (+ `HSVC V5 One-Shot` once Stage-2 `HSVCReferenceEncoder` is trained).
- [ ] **Perform matched-budget single-component ablations** (identical init, dataset, seed, budget):
  1. `v4.1`: Remove `soft_headroom_limit` (revert to global `tanh`)
  2. `v4.1`: Remove `HarmonicPeakValleyLoss` + `swap_contrast_loss` + `SubbandEnvelopeLoss`
  3. `v4.1`: Replace 12-head `MultiDomainSANDiscriminator` with LS-GAN `DualDomainDiscriminator`
  4. `v4`: Remove Gabor residual / 6-harmonic glottal modulation / phase-locked glottal losses
- [ ] **Add independent evaluation metrics** to `vc-benchmark`: Whisper WER/CER, ECAPA-TDNN target similarity + source leakage, SwiftF0 independent pitch F1/RMSE, reference-based MCD / MR-STFT (on parallel/self-recon splits), UTMOS; check whether generation rankings shift without ContentVec/RMVPE.
- [ ] **Conduct blinded human perceptual listening tests (ITU-T P.800)** separating speech and singing: Naturalness MOS, Speaker Similarity MOS, A/B preference, and ABX (randomized, loudness-normalized, reported with recruitment, sample count, exclusion rules, and 95% CIs).
- [ ] **Upgrade `vc-benchmark` statistics to source-speaker clustered / hierarchical bootstrap & paired tests** (comparing clustered vs row-level 95% CIs) + composite weight sensitivity analysis + genuinely independent final test set (datasets contributing zero training speakers).

---

## P2 — Extended Efficiency & Signal-Processing Validation (2/11)

- [ ] **Benchmark complete GAN training iterations** (G + 12-head SAN D + swap + optimizer + DataLoader) with vs without Triton, plus FLOPs/MACs, GPU-hours, energy (W), and CPU inference (covering both `v4` and `v4.1`).
- [ ] **Optimize GPU closed-form harmonic summation** (dynamic CPU/GPU dispatch or fused Triton harmonic kernel; multi-$F_0$ sweep).
- [ ] **Validate end-to-end streaming latency & stability** across chunk sizes (`10, 20, 40, 80, 120, 160 ms`), reporting p50/p95/p99, underruns, cold-start, CPU load, long-duration stability, and automatic offline chunking vs unchunked parity.
- [ ] **Run full-vocoder end-to-end distortion & aliasing sweeps** (sinusoidal sweeps, multi-tone signals, rapidly varying conditioning on both `v4` and `v4.1`).
- [x] **Recreate multi-rate evaluation & figure natively on HSVC-v4 (32 / 40 / 44.1 / 48 kHz)** (`paper/figures/fig_v4_multi_sr.pdf`, `paper/data/v4_figures_data.json`: $\pm 0.033$\,dB $\Delta$RMS, $0.979$--$0.998$ log-PSD $r$, $7.2$--$7.6$\,dB 20\,ms LSD, $+28\%$ native throughput at 32\,kHz; perceptual ABX and phase coherence remain open under P1/P2).
- [x] **Regenerate Figure 2 natively for HSVC-v4** (`paper/figures/fig_v4_excitation_decomp.pdf`: aligned vs 7-class vs 32-class static vs 32-class 8\,Hz drifting crest factors, learned 1,104-tap near-minimum-phase FIR vs zero-phase IR, and real EARS harmonic + glottal noise + Gabor residual waveform decomposition).
- [ ] **Evaluate reference-based HF spectral fidelity** (HF spectral error, HNR, fricative accuracy, peak-to-valley match vs natural targets instead of raw band energy).
- [ ] **Validate breath, whisper, soft-consonant, and decay preservation** around the `-72 / -82 dBFS` silence gate (false-silence rates across thresholds).
- [ ] **Evaluate per-language performance across all 15 languages** (same-language, cross-language, macro vs weighted averages, proportional vs XLS-R $\alpha=0.5$ sampling, explaining English proportional vs raw duration share).
- [ ] **Create a dedicated singing voice conversion benchmark** (sustained notes, vibrato, falsetto, vocal fry, high-register soprano, breathy/shout/whisper, $\pm 12$ st pitch shifts).
- [ ] **Evaluate unseen target speakers (zero-shot & few-shot adaptation: 5 s, 15 s, 30 s, 1 m, 5 m, 10 m, 30 m)** + **validate speaker disentanglement** via linear/MLP speaker probes on frozen `z_c` before/after GRL and timbre-prototype specialization analysis.

---

## P3 — Research Ecosystem Validation (0/4)

- [ ] **Complete HSTTS quantitative evaluation** (`6M` vs `16M` vs `31M`: WER/CER, MOS, speaker similarity, ODE steps, CFG, 260-d vs 262-d glottal latent, Style LoRA rank/data/hardware/step counts, cross-language retention tests, external baselines Matcha-TTS / VITS / F5-TTS).
- [ ] **Develop standalone HSVocoder evaluation** (standardized mel/acoustic conditioning vs HiFi-GAN, BigVGAN, BigVSAN, Vocos, Wavehax, SiFiGAN, iSTFTNet, APNet2).
- [ ] **Validate `HSVC_Hybrid_Soft` pitch fusion** (independent threshold ablations, confirm calibration vs test split separation, compute overhead, streaming latency, pitch-range breakdown).
- [ ] **Expand `hsvc.prepare` benchmarks** across multi-hour datasets, audio formats, speaker counts, and per-stage ablations.

---

## P4 — Publication & Open Release (2/7)

- [x] **Update technical report & figures with complete `v4 (10k–40k)` vs `v4.1 (5k–20k)` + `p225` fine-tuning results** (`HSVC_Technical_Report.pdf`, `fig_v4_diagnostics.pdf`, `fig_v4_benchmark_robustness.pdf`, `v4_path_a_vs_rc1_benchmark.json`, `v4_p225_finetune_ab.json`, SHA-256 hashes).
- [x] **Publicly release `HSVC-Base-48k v4.1 (15k)` default weights on Hugging Face with complete SHA-256 hashes** (`IAHispano/HSVC-Base-48k_v4.1_21M` + mirrored to `IAHispano/Applio/Resources/hsvc/`, set as default in `HSVC` and `Applio`).
- [ ] **Verify bibliography & expand related work** (differentiable TV-FIR, glottal modeling, Gabor synthesis, phase-aware vocoding; check all DOIs/authors/years).
- [ ] **Complete dataset-by-dataset licensing audit & model card** (exact versions, licenses, permitted uses including synthetic Vietnamese TTS; consider clean commercial-license pretrained checkpoint).
- [ ] **Publish raw `vc-benchmark` JSON/CSV results & statistical analysis scripts**.
- [ ] **Create a public interactive audio demonstration page** (speech, singing, multilingual, pitch shifts, noisy/reverb, streaming, and explicit failure cases).
- [ ] **Submit finalized manuscript to arXiv** once external baselines, ablations, causal `Spec2D`, and human listening tests are complete (and evaluate splitting standalone `HSVocoder` / `HSTTS` / `vc-benchmark` papers).
