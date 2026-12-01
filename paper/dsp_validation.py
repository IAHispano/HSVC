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


def gradient_check():
    """Verify backward stability for both filter synthesis (used in training) and bandlimited_pulse."""
    erb, basis = build_erb_interpolation_matrix(256, 2048, 960, 48000)
    erb64, basis64 = erb.double(), basis.double()
    rng = torch.Generator().manual_seed(42)
    h_log = torch.randn(1, 2, 256, 8, generator=rng, dtype=torch.float64, requires_grad=True)
    h_dph = torch.randn(1, 2, 256, 8, generator=rng, dtype=torch.float64, requires_grad=True)
    n_log = torch.randn(1, 3, 256, 8, generator=rng, dtype=torch.float64, requires_grad=True)
    n_re = torch.randn(1, 3, 256, 8, generator=rng, dtype=torch.float64, requires_grad=True)
    n_im = torch.randn(1, 3, 256, 8, generator=rng, dtype=torch.float64, requires_grad=True)
    harm_stft = torch.complex(
        torch.randn(1, 2, 1025, 8, generator=rng, dtype=torch.float64),
        torch.randn(1, 2, 1025, 8, generator=rng, dtype=torch.float64),
    )
    noise_stft = torch.complex(
        torch.randn(1, 3, 1025, 8, generator=rng, dtype=torch.float64),
        torch.randn(1, 3, 1025, 8, generator=rng, dtype=torch.float64),
    )
    win = torch.hann_window(960, dtype=torch.float64)

    def filter_synth(hl, hd, nl, nr, ni):
        hl_c = hl.clamp(-12.0, 4.5)
        hd_c = torch.tanh(hd) * np.pi
        h_log_lin = torch.einsum("bcet,ef->bcft", hl_c, erb64)
        h_ph_lin = torch.einsum("bcet,ef->bcft", hl_c, basis64) + torch.einsum("bcet,ef->bcft", hd_c, erb64)
        spec_h = (harm_stft * torch.polar(torch.exp(h_log_lin), h_ph_lin)).sum(dim=1)
        n_log_lin = torch.einsum("bcet,ef->bcft", nl.clamp(-12.0, 4.5), erb64)
        nr_l = torch.einsum("bcet,ef->bcft", nr, erb64)
        ni_l = torch.einsum("bcet,ef->bcft", ni, erb64)
        n_norm = torch.sqrt(nr_l * nr_l + ni_l * ni_l + 1e-6)
        n_mag = torch.exp(n_log_lin)
        spec_n = (noise_stft * torch.complex(n_mag * (nr_l / n_norm), n_mag * (ni_l / n_norm))).sum(dim=1)
        wav = torch.istft(spec_h + spec_n, n_fft=2048, hop_length=240, win_length=960,
                          window=win, center=True, length=1680)
        return torch.tanh(wav)

    inputs = (h_log, h_dph, n_log, n_re, n_im)
    out = filter_synth(*inputs)
    weight = torch.randn(out.shape, generator=rng, dtype=torch.float64)
    grads = torch.autograd.grad((out * weight).sum(), inputs)
    eps = 1e-6
    filter_path = {}
    for name, x, g in zip(("h_log", "h_dph", "n_log", "n_re", "n_im"), inputs, grads):
        direction = torch.randn(x.shape, generator=rng, dtype=torch.float64)
        direction = direction / direction.norm()
        with torch.no_grad():
            f_plus = (filter_synth(*[t + eps * direction if t is x else t for t in inputs]) * weight).sum()
            f_minus = (filter_synth(*[t - eps * direction if t is x else t for t in inputs]) * weight).sum()
        fd = float((f_plus - f_minus) / (2 * eps))
        ag = float((g * direction).sum().detach())
        filter_path[name] = dict(
            finite=bool(torch.isfinite(g).all()),
            directional_rel_err=abs(ag - fd) / max(abs(fd), 1e-12),
        )

    # Differentiate bandlimited_pulse directly against float64 direct summation
    sr = 48000
    top_hz = 0.99 * sr / 2.0
    phases_val = torch.tensor([0.0, 2.39996, 4.79993, 0.91671, 3.31667, 5.71664, 1.83342], dtype=torch.float32)

    def direct_pulse(turns, f0, phases):
        k = torch.arange(1, int(top_hz / 35.0) + 1, dtype=torch.float64)
        f = f0.double()[..., None] * k
        start_hz = top_hz - 800.0
        taper = 0.5 + 0.5 * torch.cos(np.pi * ((f - start_hz) / 800.0).clamp(0.0, 1.0))
        taper = torch.where(f >= top_hz, torch.zeros_like(taper), taper)
        ph = 2.0 * np.pi * turns.double()[..., None] * k + phases.double()[k.long() % len(phases)]
        raw = (taper * torch.cos(ph)).sum(dim=-1)
        n_harm = (top_hz / f0.double() - 0.5).clamp_min(1.0)
        return raw * torch.rsqrt(0.5 * n_harm) * 0.25

    cases = {
        "interior": (
            torch.tensor([[0.1234, 0.3712, 0.6180, 0.8871]], dtype=torch.float64),
            torch.tensor([[110.0, 220.0, 440.0, 880.0]], dtype=torch.float32),
        ),
        "exact_singularity": (
            torch.tensor([[0.0, 1.0 / 7.0, 2.0 / 7.0, 0.5]], dtype=torch.float64),
            torch.tensor([[150.0, 150.0, 300.0, 600.0]], dtype=torch.float32),
        ),
        "near_singularity_guard": (
            torch.tensor([[4.5e-8, 5.0e-8, 1.0e-7, 1.0e-6]], dtype=torch.float64),
            torch.tensor([[150.0, 150.0, 150.0, 150.0]], dtype=torch.float32),
        ),
        "taper_boundary": (
            torch.tensor([[0.13, 0.27, 0.41, 0.73]], dtype=torch.float64),
            torch.tensor([[top_hz / 100.0, (top_hz - 800.0) / 100.0,
                           top_hz / 50.0 - 1e-3, (top_hz - 800.0) / 50.0 + 1e-3]], dtype=torch.float32),
        ),
    }
    source_path = {}
    for label, (t_val, f_val) in cases.items():
        t_c = t_val.clone().requires_grad_(True)
        f_c = f_val.clone().requires_grad_(True)
        p_c = phases_val.clone().requires_grad_(True)
        gt_c, gf_c, gp_c = torch.autograd.grad(bandlimited_pulse(t_c, f_c, p_c, top_hz).sum(), (t_c, f_c, p_c))
        t_d = t_val.clone().requires_grad_(True)
        f_d = f_val.double().clone().requires_grad_(True)
        p_d = phases_val.double().clone().requires_grad_(True)
        gt_d, gf_d, gp_d = torch.autograd.grad(direct_pulse(t_d, f_d, p_d).sum(), (t_d, f_d, p_d))
        entry = {}
        for var, gc, gd in (("turns", gt_c, gt_d), ("f0", gf_c, gf_d), ("phases", gp_c, gp_d)):
            gc64 = gc.double()
            entry[var] = dict(
                finite=bool(torch.isfinite(gc).all()),
                max_abs=float((gc64 - gd).abs().max()),
                relative_l2=float((gc64 - gd).norm() / gd.norm().clamp_min(1e-12)),
            )
        source_path[label] = entry
    return {"filter_synthesis_fp64": filter_path, "bandlimited_pulse_fp32_vs_fp64_direct": source_path}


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
              "oversampling_disagreement_db_48k": modulation_check(),
              "gradients": gradient_check()}
    if args.checkpoint:
        result["timing_44100"] = timing_check(args.checkpoint, args.device)
    print(json.dumps(result, indent=2))
