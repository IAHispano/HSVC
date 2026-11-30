"""Numerical checks of the harmonic source, cepstral basis, and 44.1 kHz timing."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.signal import firwin, resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsvc.model import HSVCGenerator
from hsvc.source import bandlimited_pulse
from hsvc.spectral import build_erb_interpolation_matrix
from hsvc.streaming import HSVCStreamer


def source_check():
    errors = []
    rate = (16000, 24000, 32000, 40000, 44100, 48000)
    rng = np.random.default_rng(42)
    for sr in rate:
        top = 0.99 * sr / 2
        k = np.arange(1, int(top / 35) + 1)
        crossings = np.r_[top / k, (top - 800) / k]
        crossings = crossings[(crossings >= 35) & (crossings <= 2400)]
        near = np.array([0, -1e-8, 1e-8, -1e-6, 1e-6])
        pitches = np.r_[np.geomspace(35, 2400, 40), (crossings[:, None] * (1 + near)).ravel()]
        f0 = np.repeat(pitches.astype(np.float32), 8)
        for classes in (1, 2, 7, 16):
            phases = np.remainder(np.arange(classes) * 2 * np.pi / ((1 + np.sqrt(5)) / 2)**2, 2 * np.pi)
            phases = phases.astype(np.float32)
            slope = classes * pitches / 1600
            turns = (np.c_[np.zeros(len(pitches)), np.full(len(pitches), 1e-8),
                           np.full(len(pitches), 1 - 1e-8), np.full(len(pitches), (1 - 1e-8) / classes),
                           -slope / classes, slope / classes,
                           rng.random(len(pitches)), rng.random(len(pitches))] % 1).ravel()
            estimate = bandlimited_pulse(torch.from_numpy(turns[None]), torch.from_numpy(f0[None]),
                                         torch.from_numpy(phases), top)[0].numpy()
            abs_max = error_power = ref_power = 0.0
            for start in range(0, len(f0), 256):
                stop = start + 256
                pitch = f0[start:stop].astype(np.float64)
                frequencies = pitch[:, None] * k
                taper = 0.5 + 0.5 * np.cos(np.pi * np.clip((frequencies - top + 800) / 800, 0, 1))
                phase = (2 * np.pi) * turns[start:stop, None] * k + phases[k % classes]
                ref = (taper * np.cos(phase)).sum(axis=1) * 0.25 / np.sqrt(0.5 * np.maximum(1, top / pitch - 0.5))
                error = estimate[start:stop] - ref
                abs_max = max(abs_max, np.max(np.abs(error)))
                error_power += np.sum(error**2)
                ref_power += np.sum(ref**2)
            errors.append(dict(sr=sr, classes=classes, cases=len(f0), max_abs=abs_max,
                               relative_rms=np.sqrt(error_power / ref_power)))
    return errors


def crest_check():
    """Compare phase-domain peaks using a dense periodic grid and exact mean power."""
    rng = np.random.default_rng(42)
    offsets = np.arange(7)
    golden = 2 * np.pi * offsets / ((1 + np.sqrt(5)) / 2)**2
    phase_sets = np.vstack([np.zeros(7), golden, offsets * 2 * np.pi / 7,
                            rng.uniform(0, 2 * np.pi, (16, 7))])
    values = []
    n = 16384
    for sr in (16000, 24000, 32000, 40000, 44100, 48000):
        top = 0.99 * sr / 2
        for f0 in np.geomspace(35, 2400, 40):
            k = np.arange(1, int(top / f0) + 1)
            w = (1 + np.cos(np.pi * np.clip((k * f0 - top + 800) / 800, 0, 1))) / 2
            coeffs = np.zeros((len(phase_sets), n // 2 + 1), dtype=np.complex128)
            coeffs[:, k] = n / 2 * w * np.exp(1j * phase_sets[:, k % 7])
            peaks = np.max(np.abs(np.fft.irfft(coeffs, n=n)), axis=1)
            values.append(20 * np.log10(peaks[1:] / peaks[0]))
    values = np.asarray(values)
    return {
        label: np.percentile(delta, [5, 50, 95]).tolist()
        for label, delta in (("golden", values[:, 0]), ("uniform_class_offset", values[:, 1]),
                             ("random_class_offsets", values[:, 2:].ravel()))
    }


def modulation_check():
    """Measure disagreement with an oversampled, low-pass reference for isolated sources."""
    sr, factor = 48000, 8
    top = 0.99 * sr / 2
    results = {}
    taps = firwin(4097, 1 / factor, window=("kaiser", 12))
    t = np.arange(2 * sr * factor, dtype=np.float64) / (sr * factor)
    for probe in ("stationary", "pitch_modulation", "amplitude_modulation", "tanh"):
        pitch = 600 + 90 * np.sin(2 * np.pi * 140 * t) if probe == "pitch_modulation" else np.full_like(t, 600)
        # Exact phase integral for the sinusoidal pitch trajectory.
        turns = 600 * t
        if probe == "pitch_modulation":
            turns += 90 * (1 - np.cos(2 * np.pi * 140 * t)) / (2 * np.pi * 140)
        wsum = np.zeros_like(t)
        for k in range(1, int(top / pitch.min()) + 1):
            taper = (1 + np.cos(np.pi * np.clip((k * pitch - top + 800) / 800, 0, 1))) / 2
            wsum += taper * np.cos(2 * np.pi * k * turns)
        wave = 0.25 * wsum / np.sqrt(0.5 * np.maximum(1, top / pitch - 0.5))
        if probe == "amplitude_modulation":
            wave *= 0.5 + 0.5 * np.sin(2 * np.pi * 1200 * t)
        if probe == "tanh":
            wave = np.tanh(wave)
        # A long Kaiser filter keeps reference rolloff well above the stationary source.
        reference = resample_poly(wave, 1, factor, window=taps)[sr // 10 : -sr // 10]
        native = wave[::factor][sr // 10 : -sr // 10]
        results[probe] = float(10 * np.log10(np.mean((native - reference)**2) / np.mean(reference**2)))
    return results


def phase_check():
    erb, basis = build_erb_interpolation_matrix(256, 2048, 960, 48000)
    rng = torch.Generator().manual_seed(42)
    bands = torch.randn(256, 256, generator=rng)
    q = torch.arange(2048)
    lifter = torch.where(q < 480, (1 + torch.cos(torch.pi * q / 480)) / 2, 0)
    lifter[1:480] *= 2
    expected = torch.fft.rfft(torch.fft.irfft(bands @ erb) * lifter).imag
    return dict(max_abs_rad=float((expected - bands @ basis).abs().max()),
                reference_nyquist_max_abs=float(basis[:, -1].abs().max()),
                sliced_44100_nyquist_max_abs=float(basis[:, 941].abs().max()))


@torch.inference_mode()
def timing_check(checkpoint, device):
    generator, _ = HSVCGenerator.from_package(str(checkpoint), device=device, target_sr=44100)
    streamer = HSVCStreamer(generator)
    hop_in = generator.config.hop_in
    hop_dec = generator.config.hop_dec
    feature_dim = generator.config.content_dim

    results = []
    for seconds, chunk_frames in [(10, 8), (60, 1000), (300, 1000), (600, 1000)]:
        frames = seconds * 100
        time = np.arange(frames, dtype=np.float32) / 100
        f0 = 150 + 20 * np.sin(2 * np.pi * 0.5 * time)
        controls = (np.zeros((frames, feature_dim), dtype=np.float32), f0,
                    np.ones_like(f0), np.full_like(f0, -24), np.full_like(f0, -40))
        waveform = streamer.stream_full_features(*controls, sid=0, chunk_frames=chunk_frames,
                                                 noise_scale=0.0)
        expected = frames * hop_in
        if waveform.shape != (expected,) or not np.isfinite(waveform).all():
            raise AssertionError(f"Incorrect or nonfinite output at {seconds} s: {waveform.shape}")
        windows = range(0, frames, chunk_frames)
        # Compare absolute sample coordinates of each reset grid with the global STFT lattice.
        offsets = [(max(0, pos - streamer.context_frames) * hop_in) % hop_dec for pos in windows]
        results.append(dict(seconds=seconds, chunk_frames=chunk_frames, samples=len(waveform),
                            sample_count_error=len(waveform) - expected, windows=len(offsets),
                            max_grid_offset_samples=max(min(i, hop_dec - i) for i in offsets)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Run long-form timing with these HSVC weights.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = {"torch": torch.__version__, "source_fp32": source_check(), "phase_fp32": phase_check(),
              "crest_delta_db_percentiles_5_50_95": crest_check(),
              "oversampling_disagreement_db_48k": modulation_check()}
    if args.checkpoint:
        result["timing_44100"] = timing_check(args.checkpoint, args.device)
    print(json.dumps(result, indent=2))
