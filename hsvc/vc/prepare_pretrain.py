"""Prepare a single- or multi-speaker audio dataset and extract compact HSVC features.

Supports three layouts automatically:
  1. Flat single-speaker folder: ``<dataset_dir>/*.{flac,wav,ogg}``
  2. 2-level speaker layout: ``<dataset_dir>/<speaker>/*.{flac,wav,ogg}``
  3. 3-level domain layout: ``<dataset_dir>/<domain>/<speaker>/*.{flac,wav,ogg}``
     (Domains starting with ``singing`` are balanced in the singing pool during pretraining.)

Extracted ``.npz`` features are stored in 256-bucket MD5 shards (``<feat_dir>/<xx>/<clip_id>.npz``)
using per-frame int8-quantized ContentVec (``content_q`` int8 + ``content_scale`` fp16,
cos_sim=0.99986, ~50% disk footprint) alongside RMVPE ``f0_100hz``, ``vuv_conf``,
``energy_db``, and ``hf_energy_db``.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import queue
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
import torch

from hsvc.audio import compute_energy_100hz_torch
from hsvc.hub import download_rmvpe, load_embedder
from hsvc.vc.predictors.rmvpe import RMVPE0Predictor

AUDIO_EXTS = (".flac", ".wav", ".ogg")


def compute_energy_fast(wav: np.ndarray, n_frames: int, hop: int = 480) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 100 Hz full-band RMS and >3 kHz HF RMS in dBFS using pure PyTorch (no librosa)."""
    sr = int(hop * 100)
    wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0)
    e_db, hf_db = compute_energy_100hz_torch(wav_t, sr=sr, n_frames=n_frames)
    return e_db[0].numpy().astype(np.float16), hf_db[0].numpy().astype(np.float16)


def pad_or_trim_1d(arr: np.ndarray, length: int) -> np.ndarray:
    if len(arr) >= length:
        return arr[:length]
    return np.pad(arr, (0, length - len(arr)), mode="edge")


def quantize_content_int8(c50: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = c50.astype(np.float32)
    scale = np.maximum(np.max(np.abs(c), axis=1, keepdims=True), 1e-6) / 127.0
    cq = np.clip(np.round(c / scale), -127, 127).astype(np.int8)
    return cq, scale.squeeze(1).astype(np.float16)


def feat_path_for(feat_dir: str, clip_id: str) -> str:
    """256-bucket sharded feature path so 100k+ files stay fast on ext4/NTFS/APFS."""
    bucket = hashlib.md5(clip_id.encode("utf-8")).hexdigest()[:2]
    return os.path.join(feat_dir, bucket, f"{clip_id}.npz")


def _infer_lang_from_domain(domain: str, default_lang: str = "en") -> str:
    toks = domain.lower().replace("-", "_").split("_")
    known = {"en", "es", "fr", "de", "it", "pt", "ru", "zh", "ja", "ko", "ar", "hi", "ta", "tr", "vi", "th"}
    for tok in reversed(toks):
        if tok in known:
            return tok
    return default_lang


def build_manifest_from_directory(
    dataset_dir: str,
    manifest_out: str,
    default_domain: str = "speech_custom",
    default_lang: str = "en",
    min_sec: float = 0.5,
    max_sec: float = 60.0,
    holdout_speakers: Optional[List[str]] = None,
    single_speaker_name: Optional[str] = None,
) -> Dict:
    """Scan ``<dataset_dir>`` into a manifest JSON for training or pretraining."""
    holdout_set = set(holdout_speakers or [])
    root = os.path.abspath(dataset_dir)
    audio_files = sorted(
        p
        for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
        if os.path.isfile(p) and os.path.splitext(p)[1].lower() in AUDIO_EXTS
    )
    if not audio_files:
        raise FileNotFoundError(f"No audio files ({AUDIO_EXTS}) found under {root}")

    train_items: List[dict] = []
    unseen_items: List[dict] = []
    speakers_seen: List[str] = []
    speaker_to_id: Dict[str, int] = {}

    for path in audio_files:
        rel = os.path.relpath(path, root)
        parts = rel.split(os.sep)
        if single_speaker_name:
            domain = default_domain
            speaker = single_speaker_name
        elif len(parts) >= 3:
            domain = parts[0]
            speaker = f"{domain}_{parts[1]}"
        elif len(parts) == 2:
            domain = default_domain
            speaker = parts[0]
        else:
            domain = default_domain
            speaker = "speaker_0"

        try:
            info = sf.info(path)
            dur = float(info.duration)
        except Exception:
            continue
        if dur < min_sec or dur > max_sec:
            continue

        stem = os.path.splitext(os.path.basename(path))[0]
        h8 = hashlib.md5(rel.encode("utf-8")).hexdigest()[:8]
        clip_id = f"{speaker}_{stem}_{h8}"
        lang = _infer_lang_from_domain(domain, default_lang=default_lang)

        entry = {
            "id": clip_id,
            "path": os.path.abspath(path),
            "speaker": speaker,
            "domain": domain,
            "lang": lang,
            "style": domain,
            "duration": round(dur, 3),
        }
        if speaker in holdout_set or (len(parts) >= 2 and parts[-2] in holdout_set):
            unseen_items.append(entry)
        else:
            if speaker not in speaker_to_id:
                speaker_to_id[speaker] = len(speakers_seen)
                speakers_seen.append(speaker)
            entry["sid"] = speaker_to_id[speaker]
            train_items.append(entry)

    manifest = {
        "num_speakers": len(speaker_to_id),
        "speaker_to_id": speaker_to_id,
        "train": train_items,
        "unseen_eval": unseen_items,
    }
    os.makedirs(os.path.dirname(os.path.abspath(manifest_out)), exist_ok=True)
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    tot_h = sum(it["duration"] for it in train_items) / 3600.0
    print(
        f"[Prepare] Built manifest -> {manifest_out} "
        f"({len(train_items):,} train clips, {tot_h:.2f}h, {len(speaker_to_id)} speakers, {len(unseen_items):,} unseen)",
        flush=True,
    )
    return manifest


def collect_pending_items(
    manifest_path: str, feat_dir: str, reuse_feat_dir: str = ""
) -> Tuple[List[Tuple[dict, str]], int]:
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    items: List[Tuple[dict, str]] = []
    seen = set()
    for _, val in manifest.items():
        if not (isinstance(val, list) and val and isinstance(val[0], dict) and "path" in val[0]):
            continue
        for it in val:
            cid = it["id"]
            if cid in seen:
                continue
            seen.add(cid)
            out_p = feat_path_for(feat_dir, cid)
            flat_p = os.path.join(feat_dir, f"{cid}.npz")
            if os.path.exists(out_p) or os.path.exists(flat_p):
                continue
            if reuse_feat_dir:
                for cand in (feat_path_for(reuse_feat_dir, cid), os.path.join(reuse_feat_dir, f"{cid}.npz")):
                    if os.path.exists(cand):
                        os.makedirs(os.path.dirname(out_p), exist_ok=True)
                        try:
                            os.link(cand, out_p)
                            break
                        except OSError:
                            pass
                if os.path.exists(out_p):
                    continue
            if os.path.exists(it["path"]):
                items.append((it, out_p))
    return items, len(seen)


def extract_features(
    manifest_path: str,
    feat_dir: str,
    sample_rate: int = 48000,
    device: Optional[str] = None,
    embedder: str = "contentvec",
    rmvpe_path: Optional[str] = None,
    reuse_feat_dir: str = "",
    readers: int = 6,
    writers: int = 4,
    cache_dir: Optional[str] = None,
) -> None:
    resolved_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if resolved_dev.startswith("cuda") and not torch.cuda.is_available():
        resolved_dev = "cpu"

    hop = sample_rate // 100
    os.makedirs(feat_dir, exist_ok=True)
    all_items, total_seen = collect_pending_items(manifest_path, feat_dir, reuse_feat_dir=reuse_feat_dir)
    print(f"[Prepare] Pending clips: {len(all_items):,} (total unique in manifest: {total_seen:,})", flush=True)
    if not all_items:
        print("[Prepare] All features already extracted!", flush=True)
        return

    if resolved_dev.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resolved_rmvpe = (
        rmvpe_path
        if (rmvpe_path and os.path.isfile(rmvpe_path))
        else download_rmvpe(cache_dir=cache_dir)
    )
    rmvpe = RMVPE0Predictor(resolved_rmvpe, device=resolved_dev)
    cv_model = load_embedder(embedder, cache_dir=cache_dir).to(resolved_dev).eval()

    in_q: queue.Queue = queue.Queue(maxsize=96)
    out_q: queue.Queue = queue.Queue(maxsize=96)
    idx_lock = threading.Lock()
    next_idx = [0]

    def cpu_worker():
        while True:
            with idx_lock:
                i = next_idx[0]
                if i >= len(all_items):
                    break
                next_idx[0] += 1
            it, out_p = all_items[i]
            try:
                wav, sr = sf.read(it["path"], dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != sample_rate:
                    wav = soxr.resample(wav, sr, sample_rate, quality="HQ").astype(np.float32)
                n_frames = len(wav) // hop
                if n_frames < 20:
                    continue
                wav = wav[: n_frames * hop]
                wav_16k = soxr.resample(wav, sample_rate, 16000, quality="HQ").astype(np.float32)
                e_db, hf_db = compute_energy_fast(wav, n_frames, hop=hop)
                in_q.put((out_p, n_frames, wav_16k, e_db, hf_db))
            except Exception as exc:
                print(f"  [Warn] {it['id']}: {exc}", flush=True)

    def writer_worker():
        while True:
            item = out_q.get()
            if item is None:
                break
            out_p, cq, cscale, f0, vuv, e_db, hf_db, n_frames = item
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            tmp_p = out_p + ".tmp.npz"
            try:
                np.savez(
                    tmp_p,
                    content_q=cq,
                    content_scale=cscale,
                    f0_100hz=f0,
                    vuv_conf=vuv,
                    energy_db=e_db,
                    hf_energy_db=hf_db,
                    n_frames=np.int32(n_frames),
                )
                os.replace(tmp_p, out_p)
            except Exception as exc:
                if os.path.exists(tmp_p):
                    try:
                        os.remove(tmp_p)
                    except OSError:
                        pass
                print(f"  [WriteWarn] {out_p}: {exc}", flush=True)
            out_q.task_done()

    reader_threads = [threading.Thread(target=cpu_worker, daemon=True) for _ in range(readers)]
    writer_threads = [threading.Thread(target=writer_worker, daemon=True) for _ in range(writers)]
    for t in reader_threads + writer_threads:
        t.start()

    def _watcher():
        for t in reader_threads:
            t.join()
        in_q.put(None)

    threading.Thread(target=_watcher, daemon=True).start()

    done = 0
    tot_dur = 0.0
    t0 = time.time()
    use_amp = resolved_dev.startswith("cuda")
    with torch.inference_mode():
        while True:
            job = in_q.get()
            if job is None:
                break
            out_p, n_frames, wav_16k, e_db, hf_db = job
            audio_t = torch.from_numpy(wav_16k).to(resolved_dev, non_blocking=True).unsqueeze(0)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    c50 = cv_model(audio_t)["last_hidden_state"][0].float().cpu().numpy()
            else:
                c50 = cv_model(audio_t)["last_hidden_state"][0].float().cpu().numpy()
            cq, cscale = quantize_content_int8(c50)

            mel = rmvpe.mel_extractor(audio_t, center=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    hidden = rmvpe.mel2hidden(mel)
            else:
                hidden = rmvpe.mel2hidden(mel)
            hidden_np = hidden.squeeze(0).float().cpu().numpy()
            vuv = pad_or_trim_1d(np.max(hidden_np, axis=1), n_frames).astype(np.float16)
            f0 = pad_or_trim_1d(rmvpe.decode(hidden_np, thred=0.03), n_frames).astype(np.float32)

            out_q.put((out_p, cq, cscale, f0, vuv, e_db, hf_db, n_frames))
            done += 1
            tot_dur += n_frames * 0.01
            if done % 1000 == 0 or done == len(all_items):
                el = time.time() - t0
                rt = tot_dur / max(el, 1.0)
                eta_m = ((len(all_items) - done) / max(done / max(el, 1.0), 1e-3)) / 60.0
                print(
                    f"  [Prepare] {done:,}/{len(all_items):,} | {tot_dur / 3600:.2f}h | "
                    f"{el / 60:.1f}m elapsed ({rt:.0f}x RT) | ETA={eta_m:.1f}m",
                    flush=True,
                )

    for _ in range(writers):
        out_q.put(None)
    for t in writer_threads:
        t.join()
    el = time.time() - t0
    print(f"[Prepare] DONE! {done:,} clips ({tot_dur / 3600:.2f}h) in {el / 60:.1f}m", flush=True)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build manifest and extract HSVC features for any audio corpus.")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Root folder of audio files.")
    parser.add_argument("--manifest", type=str, required=True, help="Output manifest path (with --dataset-dir) or existing manifest.")
    parser.add_argument("--feat-dir", type=str, default="logs/hsvc_pretrain/features", help="Directory to store sharded .npz features.")
    parser.add_argument("--reuse-feat-dir", type=str, default="", help="Optional existing feature dir to hardlink matching clip IDs from.")
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--default-domain", type=str, default="speech_custom")
    parser.add_argument("--default-lang", type=str, default="en")
    parser.add_argument("--min-sec", type=float, default=1.0)
    parser.add_argument("--max-sec", type=float, default=30.0)
    parser.add_argument("--holdout-speakers", type=str, default="", help="Comma-separated speaker folder names to exclude from train.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--embedder", type=str, default="contentvec")
    parser.add_argument("--rmvpe-path", type=str, default=None)
    parser.add_argument("--readers", type=int, default=6)
    parser.add_argument("--writers", type=int, default=4)
    parser.add_argument("--manifest-only", action="store_true", help="Only build manifest.json without running feature extraction.")
    args = parser.parse_args(argv)

    if args.dataset_dir:
        holdouts = [s.strip() for s in args.holdout_speakers.split(",") if s.strip()]
        build_manifest_from_directory(
            dataset_dir=args.dataset_dir,
            manifest_out=args.manifest,
            default_domain=args.default_domain,
            default_lang=args.default_lang,
            min_sec=args.min_sec,
            max_sec=args.max_sec,
            holdout_speakers=holdouts,
        )

    if not args.manifest_only:
        extract_features(
            manifest_path=args.manifest,
            feat_dir=args.feat_dir,
            sample_rate=args.sample_rate,
            device=args.device,
            embedder=args.embedder,
            rmvpe_path=args.rmvpe_path,
            reuse_feat_dir=args.reuse_feat_dir,
            readers=args.readers,
            writers=args.writers,
        )


if __name__ == "__main__":
    main()
