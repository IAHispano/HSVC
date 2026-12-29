"""Training CLI for HSVC-TTS (multilingual pretraining + rapid Style LoRA adaptation)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import time
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, WeightedRandomSampler

from hsvc.hub import PRETRAINED_ALIASES, _sha256_file, is_pretrained_variant, resolve_model_path
from hsvc.vc.model import HSVCGenerator
from hsvc.tts.lora import extract_style_lora_state, inject_style_lora, style_lora_parameters
from hsvc.tts.model import HSVCTTS, HSVCTTSConfig
from hsvc.tts.pipeline import pack_hsvc_targets
from hsvc.tts.text import SUPPORTED_LANGUAGES, VOCAB_SIZE, MultilingualTextFrontend


def _load_content_50hz(npz_data) -> np.ndarray:
    if "content_q" in npz_data.files:
        cq = npz_data["content_q"].astype(np.float32)
        sc = npz_data["content_scale"].astype(np.float32)[:, None]
        return cq * sc
    return npz_data["content_50hz"].astype(np.float32)


def _feat_path(feat_dir: str, cid: str) -> str:
    b = hashlib.md5(cid.encode("utf-8")).hexdigest()[:2]
    p = os.path.join(feat_dir, b, f"{cid}.npz")
    if os.path.isfile(p):
        return p
    return os.path.join(feat_dir, f"{cid}.npz")


def _pack_prosody_50hz(
    T_50: int,
    f0_100: np.ndarray,
    vuv_100: np.ndarray,
    e_100: np.ndarray,
    hf_100: np.ndarray,
    spk_median_f0: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """Pack 100 Hz prosody arrays into 50 Hz ``[T_50, 4]`` tensor (bit-exact to ``pack_hsvc_targets``)."""

    def _down50(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).view(1, 1, -1)
        return F.interpolate(t, size=T_50, mode="linear", align_corners=False)[0, 0]

    f0_arr = np.asarray(f0_100, dtype=np.float32).reshape(-1)
    voiced = f0_arr > 40.0
    if spk_median_f0 is None or spk_median_f0 <= 40.0:
        med_f0 = float(np.median(f0_arr[voiced])) if voiced.any() else 180.0
    else:
        med_f0 = float(spk_median_f0)

    if voiced.any():
        v_idx = np.flatnonzero(voiced).astype(np.float32)
        v_vals = np.clip(np.log2(np.maximum(f0_arr[voiced], 40.0) / max(med_f0, 40.0)), -2.0, 2.0).astype(np.float32)
        grid = np.arange(len(f0_arr), dtype=np.float32)
        log_f0_cont = np.interp(grid, v_idx, v_vals).astype(np.float32)
        rel_log_f0 = _down50(log_f0_cont).clamp(-2.0, 2.0)
    else:
        rel_log_f0 = torch.zeros(T_50, dtype=torch.float32)

    vuv_50 = _down50(vuv_100).clamp(0.0, 1.0)
    e_50 = _down50(e_100).clamp(-80.0, 0.0)
    hf_50 = _down50(hf_100).clamp(-80.0, 0.0)
    e_norm = ((e_50 + 80.0) / 80.0).clamp(0.0, 1.0)
    hf_norm = ((hf_50 + 80.0) / 80.0).clamp(0.0, 1.0)
    return torch.stack([rel_log_f0, vuv_50, e_norm, hf_norm], dim=-1), med_f0


class HSVCTTSFeatureDataset(Dataset):
    """Pairs cached HSVC ``.npz`` features with multilingual transcripts from ``transcripts.jsonl``."""

    def __init__(
        self,
        manifest_path: str,
        feat_dir: str,
        transcripts_jsonl: str,
        frontend: MultilingualTextFrontend,
        max_frames_50hz: int = 600,
        speaker_filter: Optional[str] = None,
    ):
        self.max_frames_50hz = int(max_frames_50hz)

        tx_map: Dict[str, Tuple[str, str, Optional[List[int]], Optional[int]]] = {}
        with open(transcripts_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cid = str(rec.get("id", ""))
                txt = str(rec.get("text", "")).strip()
                toks_cached = rec.get("tokens")
                lid_cached = rec.get("lang_id")
                if cid and (txt or toks_cached):
                    tx_map[cid] = (
                        txt,
                        str(rec.get("lang", "")),
                        toks_cached if isinstance(toks_cached, list) else None,
                        lid_cached if type(lid_cached) is int else None,
                    )

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.items: List[Dict] = []
        self.by_speaker: Dict[int, List[int]] = {}
        for it in manifest.get("train", []):
            if it.get("quarantine_reason"):
                continue
            if speaker_filter and str(it.get("speaker", "")) != speaker_filter:
                continue
            cid = it["id"]
            if cid not in tx_map:
                continue
            fp = _feat_path(feat_dir, cid)
            if not os.path.isfile(fp):
                continue
            txt, tx_lang, toks_cached, lid_cached = tx_map[cid]
            lang = tx_lang or str(it.get("lang", "en"))
            valid_cache = (
                toks_cached
                and all(type(token) is int and 0 < token < VOCAB_SIZE for token in toks_cached)
                and lid_cached is not None
                and 0 <= lid_cached < len(SUPPORTED_LANGUAGES)
                and (not tx_lang or lid_cached == frontend.resolve_lang_id(tx_lang))
            )
            if valid_cache:
                toks, lang_id = toks_cached, lid_cached
            elif txt:
                toks, lang_id = frontend.encode(txt, lang=lang)
            else:
                continue
            if len(toks) < 3 or it.get("duration", 0) > self.max_frames_50hz / 50:
                continue
            idx = len(self.items)
            self.items.append(
                {
                    "sid": int(it.get("sid", 0)),
                    "fp": fp,
                    "lang": SUPPORTED_LANGUAGES[lang_id],
                    "domain": it.get("domain", "speech_custom"),
                    "duration": float(it.get("duration") or 4.0),
                    "quality_score": float(it.get("quality_score", 1.0)),
                    "tokens": toks,
                    "lang_id": lang_id,
                }
            )
            self.by_speaker.setdefault(int(it.get("sid", 0)), []).append(idx)

    def __len__(self) -> int:
        return len(self.items)

    def _read_npz(self, fp: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with np.load(fp) as d:
            c50 = _load_content_50hz(d)[: self.max_frames_50hz]
            n100 = c50.shape[0] * 2
            f0 = d["f0_100hz"][:n100].astype(np.float32)
            vuv = d["vuv_conf"][:n100].astype(np.float32)
            e = d["energy_db"][:n100].astype(np.float32)
            hf = d["hf_energy_db"][:n100].astype(np.float32)
        return c50, f0, vuv, e, hf

    def __getitem__(self, idx: int) -> Dict:
        it = self.items[idx]
        toks = it["tokens"]
        lang_id = it["lang_id"]
        c50, f0, vuv, e, hf = self._read_npz(it["fp"])

        same_spk = self.by_speaker.get(it["sid"], [idx])
        ref_idx = random.choice(same_spk) if len(same_spk) > 1 else idx
        if ref_idx == idx and len(same_spk) > 1:
            ref_idx = same_spk[(same_spk.index(idx) + 1) % len(same_spk)]
        rc50, rf0, rvuv, re_db, rhf = self._read_npz(self.items[ref_idx]["fp"])
        if rc50.shape[0] > 250:
            s = random.randint(0, rc50.shape[0] - 250)
            rc50 = rc50[s : s + 250]
            rf0 = rf0[s * 2 : (s + 250) * 2]
            rvuv = rvuv[s * 2 : (s + 250) * 2]
            re_db = re_db[s * 2 : (s + 250) * 2]
            rhf = rhf[s * 2 : (s + 250) * 2]

        pros_y, med_f0 = _pack_prosody_50hz(c50.shape[0], f0, vuv, e, hf)
        pros_r, _ = _pack_prosody_50hz(rc50.shape[0], rf0, rvuv, re_db, rhf, spk_median_f0=med_f0)

        return {
            "tokens": torch.tensor(toks, dtype=torch.long),
            "lang_id": lang_id,
            "c50": torch.from_numpy(np.ascontiguousarray(c50, dtype=np.float32)),
            "pros_y": pros_y,
            "rc50": torch.from_numpy(np.ascontiguousarray(rc50, dtype=np.float32)),
            "pros_r": pros_r,
        }


def collate_tts_batch(batch: List[Dict]) -> Dict:
    B = len(batch)
    max_x = max(b["tokens"].shape[0] for b in batch)
    max_y = max(b["c50"].shape[0] for b in batch)
    max_r = max(b["rc50"].shape[0] for b in batch)
    c_dim = batch[0]["c50"].shape[-1]

    tokens = torch.zeros(B, max_x, dtype=torch.long)
    x_lengths = torch.zeros(B, dtype=torch.long)
    lang_ids = torch.zeros(B, dtype=torch.long)
    c50_y = torch.zeros(B, max_y, c_dim, dtype=torch.float32)
    pros_y = torch.zeros(B, max_y, 4, dtype=torch.float32)
    y_lengths = torch.zeros(B, dtype=torch.long)
    c50_r = torch.zeros(B, max_r, c_dim, dtype=torch.float32)
    pros_r = torch.zeros(B, max_r, 4, dtype=torch.float32)
    ref_lengths = torch.zeros(B, dtype=torch.long)

    for i, b in enumerate(batch):
        lx = b["tokens"].shape[0]
        ly = b["c50"].shape[0]
        lr = b["rc50"].shape[0]
        tokens[i, :lx] = b["tokens"]
        x_lengths[i] = lx
        lang_ids[i] = b["lang_id"]
        c50_y[i, :ly] = b["c50"]
        pros_y[i, :ly] = b["pros_y"]
        y_lengths[i] = ly
        c50_r[i, :lr] = b["rc50"]
        pros_r[i, :lr] = b["pros_r"]
        ref_lengths[i] = lr

    return {
        "tokens": tokens,
        "x_lengths": x_lengths,
        "lang_ids": lang_ids,
        "c50_y": c50_y,
        "pros_y": pros_y,
        "y_lengths": y_lengths,
        "c50_r": c50_r,
        "pros_r": pros_r,
        "ref_lengths": ref_lengths,
    }


class DurationBatchSampler(BatchSampler):
    """Sort limited pools of randomly sampled clips to reduce acoustic padding."""

    def __init__(self, sampler, batch_size: int, drop_last: bool, durations: list[float]):
        super().__init__(sampler, batch_size, drop_last)
        self.durations = durations

    def __iter__(self):
        sample = iter(self.sampler)
        while pool := list(islice(sample, 24 * self.batch_size)):
            pool.sort(key=self.durations.__getitem__)
            batches = [
                pool[i : i + self.batch_size] for i in range(0, len(pool), self.batch_size)
            ]
            if self.drop_last and len(batches[-1]) < self.batch_size:
                batches.pop()
            random.shuffle(batches)
            yield from batches


@torch.no_grad()
def _update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float = 0.999) -> None:
    for pe, p in zip(ema.parameters(), model.parameters()):
        if p.requires_grad:
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train(args: argparse.Namespace) -> None:
    from hsvc.tts import load_tts_config

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.style_lora_only and not args.init_from:
        raise ValueError("--style-lora-only requires a trained --init-from package.")
    if args.style_lora_only and args.resume:
        raise ValueError("Style LoRA training exports adapters. --resume is for full training.")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    ckpt_path = out_dir / "latest_ckpt.pt"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True) if args.resume and ckpt_path.is_file() else None
    if checkpoint is not None:
        cfg = HSVCTTSConfig.from_dict(checkpoint["config"])
        model = HSVCTTS(cfg).to(device).train()
        model.package_metadata = checkpoint["metadata"]
    elif args.init_from:
        model = HSVCTTS.from_package(args.init_from, device=str(device)).train()
        cfg = model.config
    else:
        cfg = load_tts_config(args.config)
        model = HSVCTTS(cfg).to(device).train()

    source_metadata = model.package_metadata
    hsvc_model_name = args.hsvc_ckpt or source_metadata.get("hsvc_variant")
    if hsvc_model_name is None:
        if source_metadata.get("hsvc_sha256"):
            raise ValueError("Pass the local HSVC checkpoint used by this TTS model via --hsvc-ckpt.")
        hsvc_model_name = PRETRAINED_ALIASES["default"]
    resolved_hsvc = resolve_model_path(hsvc_model_name, cache_dir=args.cache_dir)
    hsvc_sha256 = _sha256_file(Path(resolved_hsvc))
    if source_metadata.get("hsvc_sha256", hsvc_sha256) != hsvc_sha256:
        raise ValueError("The HSVC checkpoint differs from the one used to train this TTS model.")
    hsvc_model, _ = HSVCGenerator.from_package(resolved_hsvc, device=str(device))
    hsvc_model.eval().requires_grad_(False)
    hsvc_embedder = str(getattr(hsvc_model.config, "embedder_model", "contentvec") or "contentvec")
    with open(args.manifest, "r", encoding="utf-8") as _mf:
        _manifest_embedder = str(json.load(_mf).get("embedder", "contentvec") or "contentvec")
    if _manifest_embedder.strip().lower() != hsvc_embedder.strip().lower():
        raise ValueError(
            f"Manifest features use embedder '{_manifest_embedder}', but HSVC checkpoint '{hsvc_model_name}' "
            f"expects '{hsvc_embedder}'. Re-extract features or pass a matching --hsvc-ckpt."
        )

    if args.style_lora_only:
        n_rep = inject_style_lora(model, rank=args.lora_rank, alpha=args.lora_rank * 2.0)
        params = style_lora_parameters(model)
        print(f"[HSVC-TTS] Style-LoRA mode: {n_rep} Linear layers adapted ({sum(p.numel() for p in params)/1e6:.3f}M trainable)")
    else:
        params = list(model.parameters())
        print(f"[HSVC-TTS] Full training: {model.count_parameters()/1e6:.2f}M params | config={args.config} | device={device}")

    ema_model = copy.deepcopy(model).eval()
    expected_phonemizer = source_metadata.get("phonemizer_active")
    frontend = MultilingualTextFrontend(use_phonemizer=not args.no_phonemizer and expected_phonemizer is not False)
    if expected_phonemizer is not None and frontend.phonemizer_active != expected_phonemizer:
        raise ValueError("The text frontend differs from training. Check eSpeak NG and --no-phonemizer.")
    metadata = {
        "hsvc_sha256": hsvc_sha256,
        "hsvc_variant": hsvc_model_name if is_pretrained_variant(hsvc_model_name) else None,
        "embedder_model": hsvc_embedder,
        "phonemizer_active": frontend.phonemizer_active,
    }
    if args.v3_sampling:
        metadata.update(
            manifest_sha256=_sha256_file(Path(args.manifest)),
            transcripts_sha256=_sha256_file(Path(args.transcripts)),
        )
        if checkpoint is not None and any(
            source_metadata.get(key, metadata[key]) != metadata[key]
            for key in ("manifest_sha256", "transcripts_sha256")
        ):
            raise ValueError("The training pairs changed. Resume with the original snapshot.")

    dataset = HSVCTTSFeatureDataset(
        args.manifest,
        args.feat_dir,
        args.transcripts,
        frontend=frontend,
        speaker_filter=args.speaker_filter,
    )
    if len(dataset) == 0:
        raise RuntimeError("No matching (feature, transcript) pairs found.")
    if any(item["lang_id"] >= cfg.num_languages for item in dataset.items):
        raise ValueError("The training data includes a language outside the TTS checkpoint's language table.")
    print(f"[HSVC-TTS] Matched clips={len(dataset):,} | phonemizer_active={frontend.phonemizer_active}", flush=True)

    # Calibrate per-dimension 260-d latent mean/std on fresh runs for unit-variance OT-CFM & MAS
    if not args.init_from and checkpoint is None:
        n_stat = min(len(dataset), 512)
        stat_indices = np.linspace(0, len(dataset) - 1, num=n_stat, dtype=int).tolist()
        sum_y = torch.zeros(cfg.target_dim, dtype=torch.float64)
        sum_y2 = torch.zeros(cfg.target_dim, dtype=torch.float64)
        total_frames = 0
        with torch.inference_mode():
            for idx in stat_indices:
                features = dataset._read_npz(dataset.items[idx]["fp"])
                y_i, _ = pack_hsvc_targets(hsvc_model, *(torch.from_numpy(value) for value in features))
                y_cpu = y_i.detach().cpu().double()
                sum_y += y_cpu.sum(dim=0)
                sum_y2 += y_cpu.pow(2).sum(dim=0)
                total_frames += int(y_cpu.shape[0])
        if total_frames > 0:
            mean_y = (sum_y / total_frames).float()
            var_y = (sum_y2 / total_frames - mean_y.double().pow(2)).clamp_min(1e-6)
            std_y = torch.sqrt(var_y).float()
            model.set_latent_stats(mean_y, std_y, min_std=0.05)
            ema_model.set_latent_stats(mean_y, std_y, min_std=0.05)
            print(
                f"[HSVC-TTS] Calibrated latent stats over {n_stat} clips ({total_frames:,} 50Hz frames): "
                f"std min/med/max={std_y.min():.3f}/{std_y.median():.3f}/{std_y.max():.3f}",
                flush=True,
            )

    lang_counts = Counter(it["lang"] for it in dataset.items)
    if not args.init_from or "languages" in source_metadata:
        metadata["languages"] = sorted(set(lang_counts) | set(source_metadata.get("languages", [])))
    print(f"[HSVC-TTS] Language distribution: {dict(lang_counts)}", flush=True)
    sampler = None
    if args.v3_sampling:
        from hsvc.vc.pretrain import compute_xlsr_sampling_weights

        weights, lang_share, _ = compute_xlsr_sampling_weights(
            [(item, item["fp"]) for item in dataset.items],
            sampling_alpha=0.5,
            singing_ratio=0.0,
        )
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
        print(f"[HSVC-TTS] V3 sampling language targets (%): {lang_share}", flush=True)
    elif args.balance_languages and len(lang_counts) > 1:
        sample_weights = [lang_counts[it["lang"]] ** -0.5 for it in dataset.items]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(dataset), replacement=True)

    drop_last = len(dataset) >= args.batch_size
    if args.bucket_batches:
        batch_options = {
            "batch_sampler": DurationBatchSampler(
                sampler if sampler is not None else RandomSampler(dataset),
                args.batch_size,
                drop_last,
                [item["duration"] for item in dataset.items],
            )
        }
    else:
        batch_options = {
            "batch_size": args.batch_size,
            "sampler": sampler,
            "shuffle": sampler is None,
            "drop_last": drop_last,
        }
    loader = DataLoader(
        dataset,
        num_workers=args.num_workers,
        collate_fn=collate_tts_batch,
        pin_memory=(device.type == "cuda"),
        persistent_workers=args.num_workers > 0,
        **batch_options,
    )

    optim = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.steps, eta_min=args.lr_min)

    from hsvc.runtime import configure_training_runtime

    rt = configure_training_runtime(device, precision=args.precision)
    print(f"[HSTTS] Runtime: {rt.summary_line()}", flush=True)
    for note in rt.notes:
        print(f"[HSTTS] Note: {note}", flush=True)
    use_amp = rt.use_amp
    amp_dtype = rt.amp_dtype
    scaler = torch.amp.GradScaler("cuda", enabled=rt.use_scaler)

    step = 0
    if checkpoint is not None:
        if not args.reset_scheduler and checkpoint["sched"]["T_max"] != args.steps:
            raise ValueError("Resume with the original --steps (or pass --reset-scheduler) to continue training.")
        model.load_state_dict(checkpoint["model"])
        ema_model.load_state_dict(checkpoint["ema_model"])
        optim.load_state_dict(checkpoint["optim"])
        scaler.load_state_dict(checkpoint["scaler"])
        step = checkpoint["step"]
        if args.reset_scheduler:
            remaining = max(1, args.steps - step)
            for pg in optim.param_groups:
                pg["lr"] = args.lr
                pg["initial_lr"] = args.lr
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=remaining, eta_min=args.lr_min)
            print(
                f"[HSVC-TTS] Resumed from {ckpt_path} at step {step}/{args.steps} "
                f"with fresh cosine schedule (lr={args.lr:.2e}, rem={remaining})",
                flush=True,
            )
        else:
            sched.load_state_dict(checkpoint["sched"])
            print(f"[HSVC-TTS] Resumed from {ckpt_path} at step {step}/{args.steps}", flush=True)
        del checkpoint

    t0 = time.perf_counter()
    start_step = step
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            tokens = batch["tokens"].to(device, non_blocking=True)
            x_lengths = batch["x_lengths"].to(device, non_blocking=True)
            lang_ids = batch["lang_ids"].to(device, non_blocking=True)
            y_lengths = batch["y_lengths"].to(device, non_blocking=True)
            c50_y = batch["c50_y"].to(device, non_blocking=True)
            pros_y = batch["pros_y"].to(device, non_blocking=True)

            drop_ref = random.random() < 0.25
            with torch.no_grad():
                z_y = hsvc_model.encode_content(c50_y).float()
                y_mask = (torch.arange(z_y.shape[1], device=device)[None, :] < y_lengths[:, None]).unsqueeze(-1)
                target_y = torch.cat([z_y, pros_y], dim=-1) * y_mask
                if drop_ref:
                    ref_y = ref_lengths = None
                else:
                    ref_lengths = batch["ref_lengths"].to(device, non_blocking=True)
                    c50_r = batch["c50_r"].to(device, non_blocking=True)
                    pros_r = batch["pros_r"].to(device, non_blocking=True)
                    z_r = hsvc_model.encode_content(c50_r).float()
                    r_mask = (torch.arange(z_r.shape[1], device=device)[None, :] < ref_lengths[:, None]).unsqueeze(-1)
                    ref_y = torch.cat([z_r, pros_r], dim=-1) * r_mask

            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                losses = model.compute_loss(
                    tokens, x_lengths, lang_ids, target_y, y_lengths, ref_latents=ref_y, ref_lengths=ref_lengths
                )

            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            _update_ema(ema_model, model, decay=args.ema_decay)
            step += 1

            if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
                done = max(1, step - start_step)
                ms = ((time.perf_counter() - t0) / done) * 1000.0
                eta_m = ((args.steps - step) * (ms / 1000.0)) / 60.0
                print(
                    f"[HSVC-TTS] step={step}/{args.steps} | total={losses['total'].item():.4f} | "
                    f"cfm={losses['cfm'].item():.4f} | prior={losses['prior'].item():.4f} | "
                    f"dur={losses['dur'].item():.4f} | lr={optim.param_groups[0]['lr']:.2e} | "
                    f"{ms:.1f} ms/step | ETA={eta_m:.1f}m",
                    flush=True,
                )

            if step % args.save_every == 0 or step == args.steps:
                if args.style_lora_only:
                    lora_sd = extract_style_lora_state(ema_model)
                    torch.save(
                        {"architecture": "hsvc_tts_style_lora", "rank": args.lora_rank, "step": step, "weight": lora_sd},
                        str(out_dir / f"style_lora_step_{step}.pth"),
                    )
                else:
                    package_metadata = {**metadata, "step": step}
                    ema_model.export_package(out_dir / f"hsvc_tts_step_{step}.pth", metadata=package_metadata)
                    ema_model.export_package(out_dir / f"hsvc_tts_step_{step}_fp16.pth", fp16=True, metadata=package_metadata)
                    latest = out_dir / "hsvc_tts_latest.pth"
                    latest_tmp = latest.with_suffix(".tmp")
                    ema_model.export_package(latest_tmp, metadata=package_metadata)
                    os.replace(latest_tmp, latest)

                    # Publish resume state after the matching inference packages are complete.
                    tmp_ck = ckpt_path.with_suffix(".tmp")
                    torch.save(
                        {
                            "step": step,
                            "metadata": metadata,
                            "config": cfg.to_dict(),
                            "scaler": scaler.state_dict(),
                            "model": model.state_dict(),
                            "ema_model": ema_model.state_dict(),
                            "optim": optim.state_dict(),
                            "sched": sched.state_dict(),
                        },
                        tmp_ck,
                    )
                    os.replace(tmp_ck, ckpt_path)



def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train multilingual HSVC-TTS or rapid speaker Style LoRA")
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--feat-dir", type=str, required=True)
    p.add_argument("--transcripts", type=str, required=True, help="JSONL with {id, text, lang}")
    p.add_argument("--hsvc-ckpt", type=str, default=None, help="Frozen HSVC checkpoint or variant providing z_content (default variant for fresh training)")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--config", type=str, default="tts_base", help="Preset (tts_medium, tts_base, tts_small) or JSON path")
    p.add_argument("--init-from", type=str, default=None, help="Pretrained hsvc_tts .pth (required for --style-lora-only)")
    p.add_argument("--resume", action="store_true", help="Resume from latest_ckpt.pt in --output-dir if present")
    p.add_argument("--reset-scheduler", action="store_true", help="Start a fresh cosine LR schedule on resume (for Stage-2 continuation).")
    p.add_argument("--balance-languages", action=argparse.BooleanOptionalAction, default=True, help="Temperature-balanced language sampling (alpha=0.5)")
    p.add_argument("--v3-sampling", action="store_true", help="Reuse V3 language, domain, and acoustic quality sampling.")
    p.add_argument("--bucket-batches", action="store_true", help="Group clips of similar duration to reduce padding.")
    p.add_argument("--style-lora-only", action="store_true", help="Freeze phoneme encoder and adapt tiny style/prosody LoRA")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--speaker-filter", type=str, default=None, help="Optional speaker name filter for style LoRA adaptation")
    p.add_argument("--steps", type=int, default=150000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--precision", type=str, choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--no-phonemizer", action="store_true")
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    train(build_argparser().parse_args(argv))


if __name__ == "__main__":
    main()
