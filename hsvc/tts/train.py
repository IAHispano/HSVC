"""Training CLI for HSVC-TTS (multilingual pretraining + rapid Style LoRA adaptation)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from hsvc.hub import resolve_model_path
from hsvc.vc.model import HSVCGenerator
from hsvc.tts.lora import extract_style_lora_state, inject_style_lora, style_lora_parameters
from hsvc.tts.model import HSVCTTS, HSVCTTSConfig
from hsvc.tts.pipeline import pack_hsvc_targets
from hsvc.tts.text import MultilingualTextFrontend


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
        self.frontend = frontend
        self.max_frames_50hz = int(max_frames_50hz)

        tx_map: Dict[str, Tuple[str, str]] = {}
        with open(transcripts_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cid = str(rec.get("id", ""))
                txt = str(rec.get("text", "")).strip()
                if cid and txt:
                    tx_map[cid] = (txt, str(rec.get("lang", "")))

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
            txt, tx_lang = tx_map[cid]
            lang = tx_lang or str(it.get("lang", "en"))
            idx = len(self.items)
            self.items.append({"id": cid, "sid": int(it.get("sid", 0)), "fp": fp, "text": txt, "lang": lang})
            self.by_speaker.setdefault(int(it.get("sid", 0)), []).append(idx)

    def __len__(self) -> int:
        return len(self.items)

    def _read_npz(self, fp: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = np.load(fp)
        c50 = _load_content_50hz(d)[: self.max_frames_50hz]
        n100 = c50.shape[0] * 2
        f0 = d["f0_100hz"].astype(np.float32)[:n100]
        vuv = d["vuv_conf"].astype(np.float32)[:n100]
        e = d["energy_db"].astype(np.float32)[:n100]
        hf = d["hf_energy_db"].astype(np.float32)[:n100]
        return c50, f0, vuv, e, hf

    def __getitem__(self, idx: int) -> Dict:
        it = self.items[idx]
        toks, lang_id = self.frontend.encode(it["text"], lang=it["lang"])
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

        return {
            "tokens": torch.tensor(toks, dtype=torch.long),
            "lang_id": lang_id,
            "c50": torch.from_numpy(c50),
            "f0": torch.from_numpy(f0),
            "vuv": torch.from_numpy(vuv),
            "e": torch.from_numpy(e),
            "hf": torch.from_numpy(hf),
            "rc50": torch.from_numpy(rc50),
            "rf0": torch.from_numpy(rf0),
            "rvuv": torch.from_numpy(rvuv),
            "re": torch.from_numpy(re_db),
            "rhf": torch.from_numpy(rhf),
        }


def collate_tts_batch(batch: List[Dict]) -> Dict:
    B = len(batch)
    max_x = max(b["tokens"].shape[0] for b in batch)
    tokens = torch.zeros(B, max_x, dtype=torch.long)
    x_lengths = torch.zeros(B, dtype=torch.long)
    lang_ids = torch.zeros(B, dtype=torch.long)
    for i, b in enumerate(batch):
        lx = b["tokens"].shape[0]
        tokens[i, :lx] = b["tokens"]
        x_lengths[i] = lx
        lang_ids[i] = b["lang_id"]
    return {"tokens": tokens, "x_lengths": x_lengths, "lang_ids": lang_ids, "raw_items": batch}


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

    resolved_hsvc = resolve_model_path(args.hsvc_ckpt, cache_dir=args.cache_dir)
    hsvc_model, _ = HSVCGenerator.from_package(resolved_hsvc, device=str(device))
    for p in hsvc_model.parameters():
        p.requires_grad_(False)

    cfg: HSVCTTSConfig = load_tts_config(args.config)
    if args.init_from:
        model = HSVCTTS.from_package(args.init_from, device=str(device)).train()
    else:
        model = HSVCTTS(cfg).to(device).train()

    if args.style_lora_only:
        n_rep = inject_style_lora(model, rank=args.lora_rank, alpha=args.lora_rank * 2.0)
        params = style_lora_parameters(model)
        print(f"[HSVC-TTS] Style-LoRA mode: {n_rep} Linear layers adapted ({sum(p.numel() for p in params)/1e6:.3f}M trainable)")
    else:
        params = list(model.parameters())
        print(f"[HSVC-TTS] Full training: {model.count_parameters()/1e6:.2f}M params | config={args.config} | device={device}")

    ema_model = copy.deepcopy(model).eval()
    frontend = MultilingualTextFrontend(use_phonemizer=(not args.no_phonemizer))
    dataset = HSVCTTSFeatureDataset(
        args.manifest,
        args.feat_dir,
        args.transcripts,
        frontend=frontend,
        speaker_filter=args.speaker_filter,
    )
    if len(dataset) == 0:
        raise RuntimeError("No matching (feature, transcript) pairs found.")
    print(f"[HSVC-TTS] Matched clips={len(dataset):,} | phonemizer_active={frontend.phonemizer_active}")

    # Calibrate per-dimension 260-d latent mean/std on fresh runs for unit-variance OT-CFM & MAS
    if not args.init_from and not args.style_lora_only:
        n_stat = min(len(dataset), 512)
        stat_indices = np.linspace(0, len(dataset) - 1, num=n_stat, dtype=int).tolist()
        sum_y = torch.zeros(cfg.target_dim, dtype=torch.float64)
        sum_y2 = torch.zeros(cfg.target_dim, dtype=torch.float64)
        total_frames = 0
        with torch.inference_mode():
            for idx in stat_indices:
                item = dataset[idx]
                y_i, _ = pack_hsvc_targets(
                    hsvc_model,
                    torch.from_numpy(item["content_50hz"]),
                    torch.from_numpy(item["f0_100hz"]),
                    torch.from_numpy(item["vuv_100hz"]),
                    torch.from_numpy(item["energy_db_100hz"]),
                    torch.from_numpy(item["hf_energy_db_100hz"]),
                )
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
                f"std min/med/max={std_y.min():.3f}/{std_y.median():.3f}/{std_y.max():.3f}"
            )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_tts_batch,
        drop_last=(len(dataset) >= args.batch_size),
    )

    optim = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.steps, eta_min=args.lr_min)

    use_amp = device.type == "cuda" and args.precision in ("bf16", "fp16")
    amp_dtype = (
        torch.bfloat16
        if (use_amp and args.precision == "bf16" and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_amp else torch.float32)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    step = 0
    t0 = time.perf_counter()
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            tokens = batch["tokens"].to(device)
            x_lengths = batch["x_lengths"].to(device)
            lang_ids = batch["lang_ids"].to(device)

            y_list, r_list = [], []
            for item in batch["raw_items"]:
                y_lat, med_f0 = pack_hsvc_targets(hsvc_model, item["c50"], item["f0"], item["vuv"], item["e"], item["hf"])
                r_lat, _ = pack_hsvc_targets(
                    hsvc_model, item["rc50"], item["rf0"], item["rvuv"], item["re"], item["rhf"], spk_median_f0=med_f0
                )
                y_list.append(y_lat)
                r_list.append(r_lat)

            B = len(y_list)
            D = y_list[0].shape[-1]
            max_y = max(y.shape[0] for y in y_list)
            max_r = max(r.shape[0] for r in r_list)
            target_y = torch.zeros(B, max_y, D, device=device)
            y_lengths = torch.zeros(B, dtype=torch.long, device=device)
            ref_y = torch.zeros(B, max_r, D, device=device)
            ref_lengths = torch.zeros(B, dtype=torch.long, device=device)
            for i, (yl, rl) in enumerate(zip(y_list, r_list)):
                target_y[i, : yl.shape[0]] = yl
                y_lengths[i] = yl.shape[0]
                ref_y[i, : rl.shape[0]] = rl
                ref_lengths[i] = rl.shape[0]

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

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                ms = ((time.perf_counter() - t0) / step) * 1000.0
                print(
                    f"[HSVC-TTS] step={step}/{args.steps} | total={losses['total'].item():.4f} | "
                    f"cfm={losses['cfm'].item():.4f} | prior={losses['prior'].item():.4f} | "
                    f"dur={losses['dur'].item():.4f} | lr={optim.param_groups[0]['lr']:.2e} | {ms:.1f} ms/step",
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
                    ema_model.export_package(out_dir / f"hsvc_tts_step_{step}.pth", fp16=False, metadata={"step": step})
                    ema_model.export_package(out_dir / f"hsvc_tts_step_{step}_fp16.pth", fp16=True, metadata={"step": step})


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train multilingual HSVC-TTS or rapid speaker Style LoRA")
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--feat-dir", type=str, required=True)
    p.add_argument("--transcripts", type=str, required=True, help="JSONL with {id, text, lang}")
    p.add_argument("--hsvc-ckpt", type=str, default="v2", help="Frozen HSVC checkpoint or variant ('v2') providing z_content")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--config", type=str, default="tts_base", help="Preset (tts_base, tts_small, base, small) or JSON path")
    p.add_argument("--init-from", type=str, default=None, help="Pretrained hsvc_tts .pth (required for --style-lora-only)")
    p.add_argument("--style-lora-only", action="store_true", help="Freeze phoneme encoder and adapt tiny style/prosody LoRA")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--speaker-filter", type=str, default=None, help="Optional speaker name filter for style LoRA adaptation")
    p.add_argument("--steps", type=int, default=150000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--precision", type=str, choices=["bf16", "fp16", "fp32"], default="bf16")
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
