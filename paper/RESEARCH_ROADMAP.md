# HSVC Research & Publication Roadmap

Tracked checklist for bringing `HSVC_Technical_Report.pdf` from preliminary technical report (`8.1/10`) to full publication readiness. Items marked `[x]` are implemented and backed by archived JSON/scripts in `paper/data/`; items marked `[ ]` await ongoing 60k training, controlled experiments, or human listening evaluation.

---

## P0 — Technical Correctness & Mathematical Rigor (6/7 Complete)

- [x] **Restrict complete-vocoder linearity claim & run superposition test ($\epsilon_{\mathrm{lin}}$)**
  - Archived in `paper/data/v4_superposition_and_residual.json`: core FIR (no residual) $\epsilon_{\mathrm{lin}} = 1.23 \times 10^{-7}$, frozen residual $\epsilon_{\mathrm{lin}} = 1.23 \times 10^{-7}$, full recomputed Gabor residual $\epsilon_{\mathrm{lin}} = 2.02 \times 10^{-2}$ ($2.02\%$).
- [x] **Clarify distortion probe scope**
  - Explicitly scoped two-tone 440+554 Hz THD+IMD probe (`-151.5 dB` vs `-27.98 dB` at peak `0.70`; `-51.41 dB` vs `-23.37 dB` at peak `0.95`) to the output limiter stage (`paper/data/v4_e2e_triton_and_imd.json`), with full-vocoder end-to-end distortion sweeps tracked under P2.
- [x] **Complete path-by-path generator receptive-field / lookahead proof (`Proposition A.4`) & restore `HSVCStreamer` details**
  - Derived exact Path A (`39.5 ms`), Path B (`45.4 ms`, distinguishing $W_{\mathrm{hp}}=960$ Hann window from $N_{\mathrm{FFT}}=1024$), and Path C (`75.4 ms` worst-case vs `53.54 ms` empirical reach), and documented `HSVCStreamer`'s 600 ms history, 20 ms configured lookahead, float64 phase carry, shared noise, and 5 ms boundary decay.
- [x] **Validate Gabor residual bound & refine terminology**
  - Updated terminology to *per-band envelope-bounded residual* and measured empirical residual-to-core RMS ratios on `v4 RC.1 (10k)` (`0.093` utterance-wide; `0.081 / 0.155 / 0.216` framewise p50/p95/max in `paper/data/v4_superposition_and_residual.json`).
- [x] **Document HSTTS glottal conditioning compatibility**
  - Documented current 260-d HSTTS compatibility (`HSVCGenerator` defaults `aperiodicity=0, tension=0` via `decode_from_content`) and tracked 262-d native glottal prediction under P3.
- [x] **Correct remaining terminology, notation, figure bias, and hashes**
  - Consistently use *continuously differentiable soft limiter with an exact linear pass-through region*; describe vocal tension as a *relative acoustic proxy for upper-harmonic phonation tilt* with documented numerical clamps; defined `SV Shift` formally; removed directional "Better" bias from `Figure 3(c)`; identified `Figure 2` as illustrative 7-class / 800 Hz taper; restored `HSVC_Hybrid (min)` in `pitch-benchmark` Table; added Mathematical Notation Table, explicit piecewise $w(f)$, and complete 64-hex SHA-256 digests.
- [ ] **Implement & validate streaming-compatible preprocessing (`causal_hp` + running tension)**
  - Replace offline zero-phase `sosfiltfilt` 45 Hz HPF with stateful causal IIR `sosfilt` and utterance-level `nanmedian` tension with a causal EMA / running statistic; measure offline-vs-causal quality delta, determine whether fine-tuning/retraining is needed, run raw-waveform perturbation causality tests, and measure physical audio-loopback latency.

---

## P1 — Essential Scientific Validation (0/10 — Active / Next)

- [ ] **Complete HSVC-v4 RC.1 pretraining to 60k steps** *(actively running on Colab G4 Blackwell, `batch_size=48`)*
- [ ] **Publish full 10k / 20k / 30k / 40k / 50k / 60k checkpoint convergence curves** (VC Score, SV Target, SV Shift, CV, Pitch F1, Cents, Comb, HF error, streaming latency) + account for inherited v3 warm-start budget (plus matched-budget comparison).
- [ ] **Investigate & improve speaker identity transfer (`SV Shift`)** across 20k–60k: analyze swap schedule, speaker critic, prototype utilization, source-speaker leakage, and whether source-extracted $(a_t, \eta_t)$ interferes with target timbre.
- [ ] **Investigate additive-noise (`noisy_snr15`) and reverberation (`reverb_room`) regressions** vs `v3.1`: isolate whether sensitivity stems from explicit glottal/energy conditioning and test degradation-aware training or confidence-weighted conditioning.
- [ ] **Benchmark independent external VC baselines** under matched data, targets, degradations, and hardware (separated by task category):
  - Trained-speaker / fine-tuned VC: RVC v2, So-VITS-SVC, DDSP-SVC
  - Zero-shot / text-free VC: Seed-VC, FreeVC
  - Real-time / lightweight VC: LLVC, Beatrice
- [ ] **Perform the four critical matched-budget architectural ablations** (identical init, dataset, seed, budget):
  1. Remove Gabor residual
  2. Remove 6-harmonic glottal noise modulation
  3. Remove new glottal losses collectively (`PhaseAlignedSpectral`, `GlottalCycleEnvelope`, `HarmonicPeakValley`, `SubbandEnvelope`)
  4. Replace 12-head `MultiDomainSANDiscriminator` with LS-GAN `DualDomainDiscriminator`
  - *(Secondary high-priority ablations: phase locking, aperiodicity, tension, HF phase D, envelope D, 32-class drift, timbre prototypes, FIR control rates.)*
- [ ] **Add independent evaluation metrics** to `vc-benchmark`: Whisper WER/CER, ECAPA-TDNN target similarity + source leakage, SwiftF0 independent pitch F1/RMSE, reference-based MCD / MR-STFT (on parallel/self-recon splits), UTMOS; check whether generation rankings shift without ContentVec/RMVPE.
- [ ] **Conduct blinded human perceptual listening tests (ITU-T P.800)** separating speech and singing: Naturalness MOS, Speaker Similarity MOS, A/B preference, and ABX (randomized, loudness-normalized, reported with recruitment, sample count, exclusion rules, and 95% CIs).
- [ ] **Upgrade `vc-benchmark` statistics to source-speaker clustered / hierarchical bootstrap & paired tests** (comparing clustered vs row-level 95% CIs) + composite weight sensitivity analysis (equal, speaker-heavy, phonetic-heavy, MOS-calibrated).
- [ ] **Construct a genuinely independent final test set** (more source & target speakers, including datasets contributing zero training speakers, never used during hyperparameter/architecture tuning).

---

## P2 — Extended Efficiency & Signal-Processing Validation (2/11)

- [ ] **Benchmark complete GAN training iterations** (G + 12-head SAN D + swap + optimizer + DataLoader) with vs without Triton, plus FLOPs/MACs, GPU-hours, energy (W), and CPU inference.
- [ ] **Optimize GPU closed-form harmonic summation** (dynamic CPU/GPU dispatch or fused Triton harmonic kernel; multi-$F_0$ sweep).
- [ ] **Validate end-to-end streaming latency & stability** across chunk sizes (`10, 20, 40, 80, 120, 160 ms`), reporting p50/p95/p99, underruns, cold-start, CPU load, long-duration stability, and automatic offline chunking vs unchunked parity.
- [ ] **Run full-vocoder end-to-end distortion & aliasing sweeps** (sinusoidal sweeps, multi-tone signals, rapidly varying conditioning with Gabor residual + glottal modulation enabled).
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

## P4 — Publication & Open Release (0/7)

- [ ] **Verify bibliography & expand related work** (differentiable TV-FIR, glottal modeling, Gabor synthesis, phase-aware vocoding; check all DOIs/authors/years).
- [ ] **Complete dataset-by-dataset licensing audit & model card** (exact versions, licenses, permitted uses including synthetic Vietnamese TTS; consider clean commercial-license pretrained checkpoint).
- [ ] **Release final 60k HSVC-v4 checkpoints with complete SHA-256 hashes & tagged repository snapshot** (pinned dependency lockfile / Docker container, dataset split manifests, configs, seeds).
- [ ] **Publish raw `vc-benchmark` JSON/CSV results & statistical analysis scripts**.
- [ ] **Create a public interactive audio demonstration page** (speech, singing, multilingual, pitch shifts, noisy/reverb, streaming, and explicit failure cases).
- [ ] **Rewrite final Abstract & Conclusion** once 60k + external baselines + ablations + listening results are complete.
- [ ] **Submit finalized manuscript to arXiv** (and evaluate splitting standalone `HSVocoder` / `HSTTS` / `vc-benchmark` papers).
