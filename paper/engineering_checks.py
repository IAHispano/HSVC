"""Reproduce the kernel timings and fixed-control multi-rate and streamer probes."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

import numpy as np
from scipy.signal import welch
import soundfile as sf
import soxr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsvc.model import HSVCGenerator
from hsvc.pipeline import HSVCPipeline
from hsvc.source import bandlimited_pulse
from hsvc.spectral import build_erb_interpolation_matrix
from hsvc.streaming import HSVCStreamer


RATES = (16000, 24000, 32000, 40000, 44100, 48000)
ENDPOINT_SEED = 42


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(operation, device, warmup=3, rounds=9):
    for _ in range(warmup):
        operation()
    synchronize(device)
    if device.type == "cuda":
        base_memory = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    elapsed = []
    for _ in range(rounds):
        start = time.perf_counter()
        operation()
        synchronize(device)
        elapsed.append(1000 * (time.perf_counter() - start))
    result = {"median_ms": float(np.median(elapsed))}
    if device.type == "cuda":
        result["extra_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device) - base_memory
    return result


@torch.inference_mode()
def kernel_checks(device):
    harmonic = []
    for sr in (16000, 48000):
        top = 0.99 * sr / 2
        for batch in (1, 4):
            for pitch in (100, 800):
                f0 = torch.full((batch, sr // 20), float(pitch), device=device)
                turns = (torch.arange(1, f0.shape[-1] + 1, device=device, dtype=torch.float64)
                         * (pitch / sr)).remainder(1).expand_as(f0)
                k = torch.arange(1, int(top / pitch) + 1, device=device)
                phases = (2 * torch.pi * torch.arange(7, device=device) / ((1 + np.sqrt(5)) / 2)**2)
                phase_offsets = phases[k % 7]

                def direct():
                    # The count is fixed for this stationary pitch. The direct computation
                    # does not pay for partials that could only appear at other pitches.
                    frequencies = f0[..., None] * k
                    taper = 0.5 + 0.5 * torch.cos(torch.pi * ((frequencies - top + 800) / 800).clamp(0, 1))
                    carrier = (2 * torch.pi * turns.float()[..., None]) * k + phase_offsets
                    return (taper * carrier.cos()).sum(-1) * 0.25 * torch.rsqrt(0.5 * (top / f0 - 0.5).clamp_min(1))

                def closed():
                    return bandlimited_pulse(turns, f0, phases, top)

                error = float((direct() - closed()).abs().max())
                harmonic.append(dict(sr=sr, batch=batch, pitch_hz=pitch, classes=7, partials=len(k),
                                     max_abs_fp32_difference=error, direct=measure(direct, device),
                                     closed_form=measure(closed, device)))

    erb, basis = (x.to(device) for x in build_erb_interpolation_matrix(256, 2048, 960, 48000))
    q = torch.arange(2048, device=device)
    lifter = torch.where(q < 480, (1 + torch.cos(torch.pi * q / 480)) / 2, 0)
    lifter[1:480] *= 2
    phase = []
    torch.manual_seed(42)
    for frames in (32, 256, 2048):
        bands = torch.randn(frames, 256, device=device)

        def dense():
            return bands @ basis

        def fft():
            return torch.fft.rfft(torch.fft.irfft(bands @ erb) * lifter).imag

        phase.append(dict(frames=frames, max_abs_radians=float((dense() - fft()).abs().max()),
                          dense=measure(dense, device), batched_fft=measure(fft, device)))
    return {"harmonic_fp32": harmonic, "cepstral_fp32": phase}


def rms(wave):
    return float(np.sqrt(np.mean(wave.astype(np.float64)**2)))


def compare(ref, wave, rate):
    count = min(len(ref), len(wave))
    ref, wave = ref[:count], wave[:count]
    frequencies, base_psd = welch(ref, fs=rate, nperseg=1024)
    _, psd = welch(wave, fs=rate, nperseg=1024)
    keep = frequencies <= 0.9 * rate / 2
    base_db, db = (10 * np.log10(x[keep] + 1e-12) for x in (base_psd, psd))
    return dict(rms_delta_db=20 * np.log10((rms(wave) + 1e-12) / (rms(ref) + 1e-12)),
                log_psd_corr=float(np.corrcoef(base_db, db)[0, 1]),
                log_psd_mae_db=float(np.mean(np.abs(base_db - db))))


def load_probe_inputs(checkpoint, applio_root, device):
    pipe = HSVCPipeline(str(checkpoint), device=str(device),
                        rmvpe_path=str(applio_root / "models/predictors/rmvpe.pt"),
                        embedder_name=str(applio_root / "models/embedders/contentvec"))
    data = json.loads((applio_root / "logs/pretrain_v2/manifest.json").read_bytes())
    selections = ("unseen_vctk", "unseen_ears", "unseen_gtsinger", "unseen_vocalset", "unseen_m4singer", "unseen_spanish")
    controls = {}
    for split in selections:
        rows = data[split]
        # Select a deterministic clip long enough for a four-second probe.
        row = next(item for item in rows if item["duration"] >= 4.1)
        audio, input_rate = sf.read(row["path"], frames=192000, dtype="float32")
        controls[split] = pipe.extract_features(audio, input_rate)
    target = pipe.resolve_speaker("ears_p001")
    return pipe.model, controls, target


@torch.inference_mode()
def endpoint_checks(checkpoint, applio_root, device):
    model, controls, target = load_probe_inputs(checkpoint, applio_root, device)
    speaker = torch.tensor([target], dtype=torch.long, device=device)
    original_istft = model._istft

    def projected_istft(spectrum, length):
        # A real inverse FFT uses only the real parts at the two self-conjugate bins.
        spectrum = spectrum.clone()
        spectrum.imag[:, (0, -1), :] = 0
        return original_istft(spectrum, length)

    results = {}
    for rate in (16000, 24000, 44100, 48000):
        model.adapt_sample_rate(rate)
        basis = model.W_minphase
        # The sliced buffer may share storage with the reference basis.
        zeroed = basis.clone()
        zeroed[:, -1] = 0
        cases = {}
        for case, values in controls.items():
            features = [torch.as_tensor(x, device=device)[None] for x in values]
            torch.manual_seed(ENDPOINT_SEED)
            ref = model(*features, speaker)[0, 0].cpu().numpy()
            torch.manual_seed(ENDPOINT_SEED)
            with patch.object(model, "_istft", side_effect=projected_istft):
                projected = model(*features, speaker)[0, 0].cpu().numpy()
            torch.manual_seed(ENDPOINT_SEED)
            with patch.object(model, "W_minphase", zeroed):
                zero_prior = model(*features, speaker)[0, 0].cpu().numpy()
            delta = zero_prior - ref
            cases[case] = {
                "projection_max_abs_sample_error": float(np.max(np.abs(projected - ref))),
                "zero_prior_max_abs_sample_error": float(np.max(np.abs(delta))),
                "zero_prior_difference_rms": rms(delta),
                "original_rms": rms(ref),
            }
        results[str(rate)] = {"sliced_nyquist_max_abs_rad": float(basis[:, -1].abs().max()), "cases": cases}
    return {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "precision": "float32", "synthesis_seed": ENDPOINT_SEED, "rates": results}


@torch.inference_mode()
def checkpoint_checks(checkpoint, applio_root, device):
    model, controls, target = load_probe_inputs(checkpoint, applio_root, device)
    speaker = torch.tensor([target], dtype=torch.long, device=device)

    outputs = {}
    for rate in RATES:
        model.adapt_sample_rate(rate)
        outputs[rate] = {}
        for case, values in controls.items():
            features = [torch.as_tensor(x, device=device)[None] for x in values]
            torch.manual_seed(42)
            wave = model(*features, speaker)[0, 0].cpu().numpy()
            outputs[rate][case] = wave
    rows = {
        str(rate): {case: compare(soxr.resample(outputs[48000][case], 48000, rate, quality="HQ"), wave, rate)
                    for case, wave in outputs[rate].items()}
        for rate in RATES
    }

    # Replay existing controls in sequence to measure sustained runtime and duration.
    # Cycle the six probe streams twice to keep the workload reproducible without device I/O.
    joined = tuple(np.concatenate(items * 2, axis=0) for items in zip(*controls.values()))
    streaming = []
    for rate in (44100, 48000):
        model.adapt_sample_rate(rate)
        streamer = HSVCStreamer(model)
        starts = []

        def start_window(_model, _args):
            starts.append(time.perf_counter())

        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(42)
            hook = model.register_forward_pre_hook(start_window)
            try:
                begin = time.perf_counter()
                waveform = streamer.stream_full_features(*joined, sid=target)
                end = time.perf_counter()
            finally:
                hook.remove()

        # Window-start intervals include the forward call, transfer and overlap handling.
        # The final interval also includes final output assembly.
        intervals = 1000 * np.diff([*starts, end])
        frames = len(joined[1])
        if len(waveform) != frames * model.config.hop_in or not np.isfinite(waveform).all():
            raise AssertionError(f"Incorrect or nonfinite streamer output at {rate} Hz")
        streaming.append(dict(sr=rate, frames=frames, samples=len(waveform), windows=len(starts),
                              processing_rtf=(end - begin) / (len(waveform) / rate),
                              block_ms_percentiles_50_95_99=np.percentile(intervals, (50, 95, 99)).tolist(),
                              intervals_over_80ms=int((intervals > 80).sum())))
    return {"multi_rate": rows, "feature_stream": streaming,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--applio-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--endpoint-only", action="store_true", help="Run the fixed-control Nyquist intervention.")
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.applio_root):
        parser.error("--checkpoint and --applio-root must be supplied together")
    if args.endpoint_only and not args.checkpoint:
        parser.error("--endpoint-only requires --checkpoint and --applio-root")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    result = {"device": str(device), "torch": torch.__version__, "platform": platform.platform(),
              "cpu_threads": torch.get_num_threads()}
    if device.type == "cuda":
        result["gpu"] = torch.cuda.get_device_name(device)
    if args.endpoint_only:
        result.update(endpoint_checks(args.checkpoint, args.applio_root, device))
    else:
        result.update(timing_warmup_calls=3, timing_rounds=9)
        result.update(kernel_checks(device))
        if args.checkpoint:
            result.update(checkpoint_checks(args.checkpoint, args.applio_root, device))
    print(json.dumps(result, indent=2))
