"""Generate HSVC-v4 native analytical, decomposition, and multi-rate figures."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
from scipy.signal import welch

from hsvc.vc.model import HSVCConfig, HSVCGenerator
from hsvc.vc.pipeline import HSVCPipeline
from hsvc.vocoder.linear_fir import SCATTER_DRIFT_HZ, _multiclass_harmonic_pulse

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
DATA_DIR = PAPER_DIR / "data"
CKPT_PATH = "/home/pascal/Applio/logs/pretrain_v4_rc1_colab/checkpoints/hsvc_base_48k_v4_rc1_10k.pth"
MANIFEST_PATH = "/home/pascal/Applio/logs/pretrain_v2/manifest.json"

BLUE = "#1B4F72"
TEAL = "#0E8A7D"
ORANGE = "#D95F02"
SLATE = "#334155"
PURPLE = "#6D28D9"
SKY = "#0284C7"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
})


def crest_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10((np.max(np.abs(x)) + 1e-12) / (np.sqrt(np.mean(x ** 2)) + 1e-12)))


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt.get("weight", ckpt))
    mcfg = HSVCConfig(**ckpt["config"])
    model = HSVCGenerator(mcfg).to(device).eval()
    model.load_state_dict(sd, strict=True)
    voc = model.fir_vocoder

    # 1. Excitation classes (C=1 aligned, C=7 golden, C=32 static, C=32 8Hz drifting)
    sr = 48000
    n_exc = int(sr * 0.20)
    f0_sr = torch.full((1, n_exc), 150.0, device=device)
    turns = torch.remainder(torch.cumsum(f0_sr.double() / sr, dim=-1), 1.0)
    start_hz = sr / 2.0 - 2000.0  # 22k -> 23k (v4 1 kHz taper)
    taper_hz = 1000.0

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    ph_1 = torch.zeros(1, device=device)
    ph_7 = torch.tensor([(2.0 * math.pi * c / (phi ** 2)) % (2.0 * math.pi) for c in range(7)], device=device)
    ph_32 = voc.scatter_phases.to(device)

    torch.manual_seed(42)
    knots = max(2, int(math.ceil(n_exc * SCATTER_DRIFT_HZ / sr)) + 2)
    drift = torch.randn(1, 32, knots, device=device)
    drift = F.interpolate(drift, size=n_exc, mode="linear", align_corners=True)
    ph_32_drift = ph_32.view(1, -1, 1) + 1.0 * drift

    with torch.no_grad():
        p1 = _multiclass_harmonic_pulse(turns, f0_sr, ph_1, start_hz, taper_hz)[0].cpu().numpy()
        p7 = _multiclass_harmonic_pulse(turns, f0_sr, ph_7, start_hz, taper_hz)[0].cpu().numpy()
        p32 = _multiclass_harmonic_pulse(turns, f0_sr, ph_32, start_hz, taper_hz)[0].cpu().numpy()
        p32d = _multiclass_harmonic_pulse(turns, f0_sr, ph_32_drift, start_hz, taper_hz)[0].cpu().numpy()

    cf = {
        "aligned_c1_db": round(crest_db(p1), 2),
        "golden_c7_db": round(crest_db(p7), 2),
        "static_c32_db": round(crest_db(p32), 2),
        "drifting_c32_db": round(crest_db(p32d), 2),
    }
    print("Crest factors (150 Hz, 48 kHz, 1 kHz taper):", cf)

    # 2. Pick 6 diverse held-out real clips from pretrain_v2 manifest
    with open(MANIFEST_PATH) as f:
        man = json.load(f)
    wanted = [
        ("unseen_vctk", "VCTK (speech)", BLUE, "-"),
        ("unseen_ears", "EARS (speech)", TEAL, "-"),
        ("unseen_spanish", "Spanish (speech)", SLATE, "-"),
        ("unseen_gtsinger", "GTSinger (sing)", ORANGE, "--"),
        ("unseen_m4singer", "M4Singer (sing)", PURPLE, "--"),
        ("unseen_vocalset", "VocalSet (sing)", SKY, "--"),
    ]
    selected = []
    for key, label, col, ls in wanted:
        entries = man.get(key, [])
        for item in entries:
            p = item.get("path", item.get("audio_path", "")) if isinstance(item, dict) else str(item)
            if p and Path(p).exists():
                info = sf.info(p)
                if info.duration >= 2.5:
                    selected.append((key, label, col, ls, p))
                    break
    print("Selected held-out clips:", [(k, Path(p).name) for k, _, _, _, p in selected])

    pipe = HSVCPipeline(CKPT_PATH, device=device)
    sid_t = torch.tensor([pipe.resolve_speaker("exp_ex01")], device=device)

    # 3. Real speech decomposition + learned 1,104-tap FIR kernel (EARS or VCTK)
    decomp_key, decomp_lbl, _, _, decomp_path = selected[1] if len(selected) > 1 else selected[0]
    wav_in, sr_in = sf.read(decomp_path, dtype="float32")
    if wav_in.ndim > 1:
        wav_in = wav_in.mean(axis=1)
    wav_in = wav_in[: int(sr_in * 2.5)]
    content, f0_np, vuv_np, e_np, hf_np, ap_np, tn_np = pipe.extract_features(wav_in, sr_in, return_v4=True)

    t_d = len(f0_np)
    samples_d = t_d * 480
    c_t = torch.from_numpy(content).unsqueeze(0).to(device)
    f0_t = torch.from_numpy(f0_np).unsqueeze(0).to(device)
    vuv_t = torch.from_numpy(vuv_np).unsqueeze(0).to(device)
    e_t = torch.from_numpy(e_np).unsqueeze(0).to(device)
    hf_t = torch.from_numpy(hf_np).unsqueeze(0).to(device)
    ap_t = torch.from_numpy(ap_np).unsqueeze(0).to(device)
    tn_t = torch.from_numpy(tn_np).unsqueeze(0).to(device)

    with torch.inference_mode():
        z_c = model.encode_content(c_t)
        prosody, g_sil = model.build_prosody_features(f0_t, vuv_t, e_t, hf_t)
        proj_in = model.content_up(z_c) + model.prosody_proj(prosody) + model.v4_prosody_proj(torch.stack([ap_t, tn_t], dim=-1))
        base_feat = model.in_norm(proj_in)
        spk, local_timbre = model.timbre_bank(base_feat, sid_t)
        h = (base_feat + local_timbre).transpose(1, 2)
        for blk in model.enc_blocks:
            h = blk(h, spk)

        hop, margin = voc.control_hop, voc.margin
        steps = samples_d // hop + 2 * margin + 1
        voiced_100 = (f0_t > 1.0).float()
        log_f0_100 = ((torch.log2(f0_t.clamp_min(50.0)) - math.log2(200.0)) / 2.0) * voiced_100
        e_norm_100 = ((e_t + 80.0) / 80.0).clamp(0.0, 1.0)
        cond = torch.stack([log_f0_100, voiced_100, vuv_t.clamp(0.0, 1.0), e_norm_100, ap_t, tn_t], dim=1)
        x_ctrl = voc._to_steps(voc.project(torch.cat([h, cond], dim=1)), steps, mode="cubic")
        for blk in voc.control_blocks:
            x_ctrl = blk(x_ctrl, spk)
        controls = voc.head(voc.control_norm(x_ctrl.transpose(1, 2))).transpose(1, 2).float()
        pulses, noises, _, _ = voc._generate_excitations(f0_t, vuv_t, g_sil, samples_d)

        tract, scatter, turn, noise_raw, mod_raw = controls.split(voc.splits, dim=1)
        ratio, n_hop = voc.noise_ratio, voc.noise_hop
        e_steps = voc._to_steps(e_t.unsqueeze(1), steps, mode="linear")
        v_steps = voc._to_steps(voiced_100.unsqueeze(1), steps, mode="linear")
        e_offset = ((e_steps + 20.0) / 20.0 * math.log(10.0)).clamp(-5.5, 1.5)
        log_pulse = (tract + e_offset - 6.0 * (1.0 - v_steps)).clamp(-14.0, 4.5)
        e_noise_steps = voc._to_steps(e_t.unsqueeze(1), steps * ratio, mode="linear", hop=n_hop)
        e_noise_offset = ((e_noise_steps + 20.0) / 20.0 * math.log(10.0)).clamp(-5.5, 1.5)
        log_noise = (voc._noise_steps(noise_raw) + e_noise_offset).clamp(-14.0, 4.5)

        blocks = slice(margin - 1, steps - margin + 1)
        pulse_kernels = voc._pulse_kernels(log_pulse[..., blocks], scatter[..., blocks], turn[..., blocks])
        modulation = voc._noise_steps(mod_raw).reshape(1, 2 * voc.noise_harmonics, voc.noise_bands, steps * ratio)
        n_blocks = slice(margin * ratio - 1, margin * ratio + samples_d // n_hop + 2)
        f0_nb = voc._to_steps(f0_t.unsqueeze(1), steps * ratio, mode="linear", hop=n_hop)[:, 0, n_blocks]
        v_mask_100 = (f0_t > 50.0).float() * ((vuv_t - 0.15) / 0.25).clamp(0.0, 1.0)
        v_nb = voc._to_steps(v_mask_100.unsqueeze(1), steps * ratio, mode="linear", hop=n_hop)[:, 0, n_blocks]
        noise_kernels = voc._noise_kernels(log_noise[..., n_blocks], modulation[..., n_blocks], f0_nb, v_nb)

        wav_harm = voc._overlap_add(voc._apply_fir(pulses, pulse_kernels, voc.pulse_pre, hop), voc.window, hop, samples_d)
        wav_noise = voc._overlap_add(voc._apply_fir(noises, noise_kernels, voc.noise_taps // 2, n_hop), voc.noise_window, n_hop, samples_d)
        wav_noise = voc._highpass_noise_mono(wav_noise, f0_t, vuv_t)
        audio_core = wav_harm + wav_noise

        log_noise_ctrl = log_noise.reshape(1, voc.noise_bands, steps, ratio).mean(dim=-1)
        env_res = torch.logaddexp(
            torch.einsum("brs,rf->bfs", log_pulse, voc.band_to_res),
            torch.einsum("brs,rf->bfs", log_noise_ctrl, voc.noise_to_res),
        )
        e_ceil = ((e_steps + 16.0) / 20.0 * math.log(10.0)).clamp(-8.0, 1.0)
        log_bound = (env_res + math.log(voc.residual_ceiling)).minimum(e_ceil)
        f0_ctrl = voc._to_steps(f0_t.unsqueeze(1), steps, mode="linear")
        res_hz = voc.res_centers.float().view(1, -1, 1)
        sub_mask = ((0.82 - res_hz / f0_ctrl.clamp_min(100.0)) / 0.18).clamp(0.0, 1.0)
        unv_low = ((160.0 - res_hz) / 60.0).clamp(0.0, 1.0)
        log_bound = (log_bound - 9.0 * v_steps * sub_mask - 6.0 * (1.0 - v_steps) * unv_low).clamp(-14.0, 2.0)
        carriers = voc._carriers(steps)
        analysis = torch.cat((voc._analyze_gabor(noises[:, 0]) / voc.atom_norm, voc._analyze_band_envelopes(audio_core, log_bound, carriers)), dim=1)
        y_res = voc.res_project(x_ctrl) + voc.res_input(analysis.to(x_ctrl.dtype))
        for rblk in voc.res_blocks:
            y_res = rblk(y_res, spk)
        res_raw = voc.res_head(voc.res_norm(y_res.transpose(1, 2))).transpose(1, 2).float()
        wav_res = voc._synthesize_residual(res_raw, log_bound, carriers, samples_d)

        g_zero = ((e_t - (-82.0)) / 6.0).clamp(0.0, 1.0)
        sil_sr = F.interpolate((g_sil.float() * g_zero).unsqueeze(1), size=samples_d, mode="linear", align_corners=False)[0, 0]
        wh_np = (wav_harm[0] * sil_sr).cpu().numpy()
        wn_np = (wav_noise[0] * sil_sr).cpu().numpy()
        wr_np = (wav_res[0] * sil_sr).cpu().numpy()
        wt_np = wh_np + wn_np + wr_np

        best_blk = int(log_pulse[0, :, blocks].mean(dim=0).argmax().item())
        k_mp = pulse_kernels[0, best_blk, 0].cpu().numpy()
        mag_b = torch.exp(torch.einsum("r,rf->f", log_pulse[0, :, blocks][:, best_blk], voc.band_bins))
        ang_b = 0.5 * math.pi * torch.einsum("r,rf->f", torch.sigmoid(scatter[0, :, blocks][:, best_blk]), voc.band_bins)
        ir_zp = torch.fft.irfft(mag_b * torch.cos(ang_b), n=voc.pulse_fft)
        k_zp = (torch.cat((ir_zp[-voc.pulse_pre:], ir_zp[:voc.pulse_taps - voc.pulse_pre])) * voc.pulse_fade).cpu().numpy()

    real_res_ratio = float(np.sqrt(np.mean(wr_np ** 2)) / (np.sqrt(np.mean((wh_np + wn_np) ** 2)) + 1e-12))
    real_noise_ratio = float(np.sqrt(np.mean(wn_np ** 2)) / (np.sqrt(np.mean(wh_np ** 2)) + 1e-12))
    print(f"Real speech ({decomp_key}) decomp: noise/harm={real_noise_ratio:.3f}, gabor_res/core={real_res_ratio:.3f}")

    # Plot Figure 2: HSVC-v4 Excitation, Learned 1,104-Tap FIR, and Component Decomposition
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), constrained_layout=True)

    ax = axes[0]
    n_show = int(sr * 0.014)
    t_ms = np.arange(n_show) / sr * 1000.0
    ax.plot(t_ms, p1[:n_show] / (np.max(np.abs(p1[:n_show])) + 1e-9) * 1.1, color=SLATE, lw=0.9, label=f"Aligned C=1 (CF {cf['aligned_c1_db']:.1f} dB)")
    ax.plot(t_ms, p7[:n_show] / (np.max(np.abs(p1[:n_show])) + 1e-9) * 1.1 - 1.5, color=BLUE, lw=0.9, label=f"v1-v3 C=7 golden (CF {cf['golden_c7_db']:.1f} dB)")
    ax.plot(t_ms, p32[:n_show] / (np.max(np.abs(p1[:n_show])) + 1e-9) * 1.1 - 2.6, color=TEAL, lw=0.95, label=f"v4 C=32 static (CF {cf['static_c32_db']:.1f} dB)")
    ax.plot(t_ms, p32d[:n_show] / (np.max(np.abs(p1[:n_show])) + 1e-9) * 1.1 - 3.6, color=ORANGE, lw=0.95, label=f"v4 C=32 8 Hz drift (CF {cf['drifting_c32_db']:.1f} dB)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Equal-RMS Offset Waveforms")
    ax.set_title("(a) 150 Hz Excitation Classes (1 kHz Taper)")
    ax.set_yticks([])
    ax.set_xlim(0, 14)
    ax.set_ylim(-4.5, 2.2)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6)
    ax.grid(axis="x", linestyle="--", alpha=0.7)

    ax = axes[1]
    t_ir = (np.arange(len(k_mp)) - voc.pulse_pre) / sr * 1000.0
    norm_ir = max(np.max(np.abs(k_mp)), np.max(np.abs(k_zp)), 1e-8)
    ax.plot(t_ir, k_zp / norm_ir, color=SLATE, lw=0.9, alpha=0.65, linestyle="--", label="Zero-phase IR (symmetric)")
    ax.plot(t_ir, k_mp / norm_ir, color=TEAL, lw=1.15, label="v4 Learned 1,104-tap Near-Min-Phase")
    ax.axvline(0.0, color=ORANGE, lw=0.8, linestyle=":")
    ax.axvspan(-voc.pulse_pre / sr * 1000.0, 0.0, color=ORANGE, alpha=0.07, label="276-tap pre-ring (5.75 ms)")
    ax.set_xlim(-5.75, 11.5)
    ax.set_xlabel("Impulse Lag (ms)")
    ax.set_ylabel("Normalized Amplitude")
    ax.set_title("(b) Learned 1,104-Tap Harmonic FIR Kernel")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6)
    ax.grid(True, linestyle="--", alpha=0.7)

    ax = axes[2]
    e_frames = np.sqrt(np.mean(wt_np[: (len(wt_np) // 480) * 480].reshape(-1, 480) ** 2, axis=1))
    peak_f = int(np.argmax(e_frames))
    s0 = max(0, (peak_f - 10) * 480)
    s1 = min(len(wt_np), s0 + int(0.30 * sr))
    t_dec = np.arange(s1 - s0) / sr * 1000.0
    scale_w = max(np.max(np.abs(wt_np[s0:s1])), 1e-6)
    ax.plot(t_dec, wh_np[s0:s1] / scale_w + 1.8, color=BLUE, lw=0.75, label="Harmonic FIR (800 Hz)")
    ax.plot(t_dec, wn_np[s0:s1] / scale_w + 0.0, color=TEAL, lw=0.75, label=f"Glottal Noise FIR ({20*np.log10(real_noise_ratio+1e-9):.1f} dB vs harm)")
    ax.plot(t_dec, 3.0 * wr_np[s0:s1] / scale_w - 1.4, color=ORANGE, lw=0.8, label=f"Gabor Residual (3x zoom, {20*np.log10(real_res_ratio+1e-9):.1f} dB)")
    ax.set_xlabel(f"Time (ms) — Real {decomp_lbl}")
    ax.set_ylabel("Offset Components")
    ax.set_title("(c) HSVC-v4 Waveform Decomposition")
    ax.set_yticks([])
    ax.set_xlim(0, t_dec[-1])
    ax.set_ylim(-2.2, 3.4)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6)
    ax.grid(axis="x", linestyle="--", alpha=0.7)

    fig.savefig(FIG_DIR / "fig_v4_excitation_decomp.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved", FIG_DIR / "fig_v4_excitation_decomp.pdf")

    # 4. Native HSVC-v4 Multi-Sample-Rate Evaluation (32, 40, 44.1, 48 kHz) on 6 real clips
    target_srs = [32000, 40000, 44100, 48000]
    multi_sr_data = {}

    for key, label, col, ls, p in selected:
        wav_r, sr_r = sf.read(p, dtype="float32")
        if wav_r.ndim > 1:
            wav_r = wav_r.mean(axis=1)
        wav_r = wav_r[: int(sr_r * 3.5)]
        model.adapt_sample_rate(48000)
        c_np, f0_np, vuv_np, e_np, hf_np, ap_np, tn_np = pipe.extract_features(wav_r, sr_r, return_v4=True)
        c_t = torch.from_numpy(c_np).unsqueeze(0).to(device)
        f0_t = torch.from_numpy(f0_np).unsqueeze(0).to(device)
        vuv_t = torch.from_numpy(vuv_np).unsqueeze(0).to(device)
        e_t = torch.from_numpy(e_np).unsqueeze(0).to(device)
        hf_t = torch.from_numpy(hf_np).unsqueeze(0).to(device)
        ap_t = torch.from_numpy(ap_np).unsqueeze(0).to(device)
        tn_t = torch.from_numpy(tn_np).unsqueeze(0).to(device)

        with torch.inference_mode():
            torch.manual_seed(77)
            y48 = model(c_t, f0_t, vuv_t, e_t, hf_t, sid_t, aperiodicity=ap_t, tension=tn_t)[0, 0].cpu().numpy()

        clip_res = {}
        for tsr in target_srs:
            model.adapt_sample_rate(tsr)
            with torch.inference_mode():
                torch.manual_seed(77)
                _ = model(c_t, f0_t, vuv_t, e_t, hf_t, sid_t, aperiodicity=ap_t, tension=tn_t)
                torch.cuda.synchronize()
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    torch.manual_seed(77)
                    ysr_t = model(c_t, f0_t, vuv_t, e_t, hf_t, sid_t, aperiodicity=ap_t, tension=tn_t)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
                ysr = ysr_t[0, 0].cpu().numpy()

            y48_rs = soxr.resample(y48, 48000, tsr, quality="HQ") if tsr != 48000 else y48
            L = min(len(ysr), len(y48_rs))
            ysr, y48_rs = ysr[:L], y48_rs[:L]

            rms_nat = 20.0 * np.log10(np.sqrt(np.mean(ysr ** 2)) + 1e-12)
            rms_rs = 20.0 * np.log10(np.sqrt(np.mean(y48_rs ** 2)) + 1e-12)
            drms = float(rms_nat - rms_rs)

            fw, p_nat = welch(ysr, fs=tsr, nperseg=1024)
            _, p_rs = welch(y48_rs, fs=tsr, nperseg=1024)
            m_w = fw <= 0.45 * tsr
            corr = float(np.corrcoef(10 * np.log10(p_nat[m_w] + 1e-12), 10 * np.log10(p_rs[m_w] + 1e-12))[0, 1])

            nfft_l = max(512, int(round(1024 * tsr / 48000 / 2)) * 2)
            hop_l = max(128, int(round(240 * tsr / 48000)))
            win_l = torch.hann_window(nfft_l)
            s_nat = torch.stft(torch.from_numpy(ysr), nfft_l, hop_l, nfft_l, win_l, return_complex=True).abs()
            s_rs = torch.stft(torch.from_numpy(y48_rs), nfft_l, hop_l, nfft_l, win_l, return_complex=True).abs()
            k_max = int(0.90 * (nfft_l // 2))
            lp_n = 20.0 * torch.log10(s_nat[:k_max].clamp_min(1e-5))
            lp_r = 20.0 * torch.log10(s_rs[:k_max].clamp_min(1e-5))
            fr_p = s_rs[:k_max].pow(2).mean(dim=0)
            act = fr_p > fr_p.max() * 1e-5
            lsd = float(torch.sqrt((lp_n[:, act] - lp_r[:, act]).pow(2).mean(dim=0)).mean().item()) if act.any() else 0.0

            dur_s = len(ysr) / float(tsr)
            xrt = float(dur_s / np.median(ts))
            clip_res[str(tsr)] = {
                "delta_rms_db": round(drms, 3),
                "psd_corr": round(corr, 4),
                "time_local_lsd_db": round(lsd, 2),
                "speed_xrt": round(xrt, 1),
            }
        multi_sr_data[key] = clip_res
        print(f"v4 Multi-SR {key}: 32k r={clip_res['32000']['psd_corr']} LSD={clip_res['32000']['time_local_lsd_db']}dB {clip_res['32000']['speed_xrt']}x | 44.1k r={clip_res['44100']['psd_corr']} LSD={clip_res['44100']['time_local_lsd_db']}dB {clip_res['44100']['speed_xrt']}x | 48k {clip_res['48000']['speed_xrt']}x")

    out_json = {
        "crest_factors_150hz": cf,
        "real_speech_decomp": {
            "subset": decomp_key,
            "noise_to_harm_rms": round(real_noise_ratio, 4),
            "gabor_to_core_rms": round(real_res_ratio, 4),
        },
        "v4_multi_sr_6clips": multi_sr_data,
    }
    with open(DATA_DIR / "v4_figures_data.json", "w") as f:
        json.dump(out_json, f, indent=2)

    # Plot Figure 4: Native HSVC-v4 Multi-SR across 32, 40, 44.1, 48 kHz
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.25), constrained_layout=True)
    sr_khz = [s / 1000.0 for s in target_srs]
    for key, label, col, ls, _ in selected:
        clip_res = multi_sr_data[key]
        drms_v = [clip_res[str(s)]["delta_rms_db"] for s in target_srs]
        corr_v = [clip_res[str(s)]["psd_corr"] for s in target_srs]
        spd_v = [clip_res[str(s)]["speed_xrt"] for s in target_srs]
        axes[0].plot(sr_khz, drms_v, marker="o", ms=4, lw=1.25, color=col, linestyle=ls, label=label)
        axes[1].plot(sr_khz, corr_v, marker="o", ms=4, lw=1.25, color=col, linestyle=ls, label=label)
        axes[2].plot(sr_khz, spd_v, marker="o", ms=4, lw=1.25, color=col, linestyle=ls, label=label)

    axes[0].axhline(0.0, color="#94A3B8", lw=0.8, linestyle=":")
    axes[0].set_title("(a) Output Level Drift vs. 48 kHz Resampled")
    axes[0].set_xlabel("Target Output Rate (kHz)")
    axes[0].set_ylabel(r"$\Delta$RMS (dB)")
    axes[0].set_xticks(sr_khz)
    axes[0].grid(True, linestyle="--", alpha=0.7)

    axes[1].set_title("(b) Sub-Nyquist Log-PSD Correlation")
    axes[1].set_xlabel("Target Output Rate (kHz)")
    axes[1].set_ylabel("Welch Log-PSD Pearson $r$")
    axes[1].set_xticks(sr_khz)
    axes[1].set_ylim(0.976, 1.0015)
    axes[1].grid(True, linestyle="--", alpha=0.7)

    axes[2].set_title("(c) Native Generator Speed (RTX 3060 Ti)")
    axes[2].set_xlabel("Target Output Rate (kHz)")
    axes[2].set_ylabel(r"Throughput ($\times$RT, $\uparrow$)")
    axes[2].set_xticks(sr_khz)
    axes[2].set_ylim(75, 115)
    axes[2].grid(True, linestyle="--", alpha=0.7)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=len(selected), frameon=False, fontsize=7.5)
    fig.savefig(FIG_DIR / "fig_v4_multi_sr.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved", FIG_DIR / "fig_v4_multi_sr.pdf")


if __name__ == "__main__":
    main()
