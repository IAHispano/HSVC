"""Fast, resumable, length-bucketed embedder feature converter for HSVC pretraining caches.

Replaces only ``content_q`` and ``content_scale`` inside existing sharded ``.npz`` feature
files (leaving RMVPE ``f0_100hz``, ``vuv_conf``, ``energy_db``, ``hf_energy_db``, and
``n_frames`` intact) so switching an existing 756 h feature cache from ContentVec to
``spin-v2`` takes ~20-35 minutes on a consumer RTX GPU with zero extra disk footprint.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
import torch

from hsvc.hub import load_embedder
from hsvc.vc.prepare_pretrain import feat_path_for, quantize_content_int8


def _npz_has_embedder(fp: str, embedder_name: str) -> bool:
    try:
        with np.load(fp, allow_pickle=False) as d:
            if "embedder" not in d.files:
                return False
            return str(d["embedder"].item()) == embedder_name
    except Exception:
        return False


def _read_wav_16k(path: str, n_frames_hint: int = 0) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = soxr.resample(wav, sr, 16000, quality="HQ").astype(np.float32)
    if n_frames_hint > 0:
        target_16k = int(n_frames_hint) * 160
        if len(wav) > target_16k:
            wav = wav[:target_16k]
        elif len(wav) < target_16k:
            wav = np.pad(wav, (0, target_16k - len(wav)), mode="constant")
    return np.ascontiguousarray(wav, dtype=np.float32)


def _build_tight_batches(
    entries: List[Tuple[dict, str, float]],
    max_batch_sec: float = 128.0,
    max_batch_size: int = 48,
    max_len_ratio: float = 1.08,
) -> List[List[Tuple[dict, str, float]]]:
    """Group duration-sorted items into tight length buckets (>0.999 cosine vs bs=1)."""
    batches: List[List[Tuple[dict, str, float]]] = []
    cur: List[Tuple[dict, str, float]] = []
    min_d = 0.0
    max_d = 0.0
    for item in entries:
        dur = max(0.2, float(item[2]))
        if cur:
            new_max = max(max_d, dur)
            too_long = (len(cur) + 1) * new_max > max_batch_sec
            too_many = len(cur) >= max_batch_size
            too_wide = (new_max / max(min_d, 1e-3)) > max_len_ratio
            if too_long or too_many or too_wide or dur > 25.0:
                batches.append(cur)
                cur = []
        if not cur:
            min_d = max_d = dur
        else:
            max_d = max(max_d, dur)
        cur.append(item)
        if dur > 25.0:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)
    return batches


def reextract_embedder_features(
    manifest_path: str,
    feat_dir: str,
    embedder_name: str = "spin-v2",
    markers_dir: Optional[str] = None,
    device: Optional[str] = None,
    max_batch_sec: float = 128.0,
    max_batch_size: int = 48,
    max_len_ratio: float = 1.08,
    readers: int = 4,
    writers: int = 4,
    cache_dir: Optional[str] = None,
    force: bool = False,
) -> int:
    """Convert ``content_q``/``content_scale`` across all manifest clips to ``embedder_name``.

    Processes the 16 MD5 hex-prefix shards (``0..f``) sequentially with per-shard completion
    markers and atomic ``.npz`` updates so interruption or reboot resumes cleanly without
    duplicating disk space.

    Returns:
        int: Number of clips newly converted in this invocation.
    """
    man_p = Path(manifest_path)
    with man_p.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if not force and str(manifest.get("embedder", "")).strip().lower() == embedder_name.lower():
        print(f"[ReExtract] Manifest already marked embedder='{embedder_name}'; skipping.", flush=True)
        return 0

    mark_p = Path(markers_dir) if markers_dir else (Path(feat_dir).parent / ".markers")
    mark_p.mkdir(parents=True, exist_ok=True)
    safe_tag = embedder_name.replace("/", "_").replace("\\", "_")

    # Deduplicate all clips across splits and group by first hex char of MD5 bucket (16 shards)
    shards: Dict[str, List[Tuple[dict, str, float]]] = {h: [] for h in "0123456789abcdef"}
    seen_ids = set()
    for split_val in manifest.values():
        if not isinstance(split_val, list):
            continue
        for it in split_val:
            if not isinstance(it, dict) or it.get("quarantine_reason"):
                continue
            cid = it.get("id")
            if not cid or cid in seen_ids:
                continue
            seen_ids.add(cid)
            fp = feat_path_for(feat_dir, cid)
            if not os.path.isfile(fp):
                alt = os.path.join(feat_dir, f"{cid}.npz")
                if os.path.isfile(alt):
                    fp = alt
                else:
                    continue
            h = hashlib.md5(cid.encode("utf-8")).hexdigest()[0]
            dur = float(it.get("duration", 0.0) or 0.0)
            shards[h].append((it, fp, dur))

    pending_shards = [
        h for h in "0123456789abcdef" if shards[h] and (force or not (mark_p / f"embedder_{safe_tag}_shard_{h}.done").is_file())
    ]
    if not pending_shards:
        manifest["embedder"] = embedder_name
        tmp_m = man_p.with_suffix(".tmp")
        tmp_m.write_text(json.dumps(manifest), encoding="utf-8")
        tmp_m.replace(man_p)
        print(f"[ReExtract] All 16 shards already converted to '{embedder_name}'.", flush=True)
        return 0

    resolved_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if resolved_dev.startswith("cuda") and not torch.cuda.is_available():
        resolved_dev = "cpu"
    use_cuda = resolved_dev.startswith("cuda")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = torch.float32

    total_clips_remaining = sum(len(shards[h]) for h in pending_shards)
    print(
        f"[ReExtract] Converting {total_clips_remaining:,} clips across {len(pending_shards)}/16 shards "
        f"to '{embedder_name}' on {resolved_dev} (dtype={amp_dtype})...",
        flush=True,
    )
    model = load_embedder(embedder_name, cache_dir=cache_dir).to(resolved_dev).eval()

    converted_total = 0
    audio_sec_total = 0.0
    t_global = time.time()

    write_q: queue.Queue = queue.Queue(maxsize=256)
    write_errors: List[str] = []

    def _writer_loop():
        while True:
            job = write_q.get()
            if job is None:
                write_q.task_done()
                break
            fp, cq, cscale = job
            tmp_p = fp + ".tmp.npz"
            try:
                with np.load(fp, allow_pickle=False) as d:
                    payload = {k: d[k] for k in d.files}
                payload["content_q"] = cq
                payload["content_scale"] = cscale
                payload["embedder"] = np.array(embedder_name)
                np.savez(tmp_p, **payload)
                os.replace(tmp_p, fp)
            except Exception as exc:
                write_errors.append(f"{fp}: {exc}")
                if os.path.exists(tmp_p):
                    try:
                        os.remove(tmp_p)
                    except OSError:
                        pass
            finally:
                write_q.task_done()

    writer_threads = [threading.Thread(target=_writer_loop, daemon=True) for _ in range(max(1, writers))]
    for t in writer_threads:
        t.start()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, readers)) as pool:
            for s_idx, h in enumerate(pending_shards, start=1):
                shard_items = shards[h]
                # Filter already-converted clips inside an interrupted shard
                todo: List[Tuple[dict, str, float]] = []
                for it, fp, dur in shard_items:
                    if not force and _npz_has_embedder(fp, embedder_name):
                        continue
                    if dur <= 0.0:
                        try:
                            with np.load(fp, allow_pickle=False) as d:
                                dur = float(int(d["n_frames"])) * 0.01
                        except Exception:
                            dur = 4.0
                    todo.append((it, fp, dur))

                if not todo:
                    (mark_p / f"embedder_{safe_tag}_shard_{h}.done").touch()
                    continue

                todo.sort(key=lambda x: x[2])
                batches = _build_tight_batches(
                    todo,
                    max_batch_sec=max_batch_sec,
                    max_batch_size=max_batch_size,
                    max_len_ratio=max_len_ratio,
                )

                def _decode_batch(batch_entries):
                    decoded = []
                    for it, fp, _ in batch_entries:
                        try:
                            with np.load(fp, allow_pickle=False) as d:
                                nf = int(d["n_frames"])
                            w16 = _read_wav_16k(it["path"], n_frames_hint=nf)
                            if len(w16) >= 400:
                                decoded.append((fp, w16))
                        except Exception as exc:
                            print(f"  [ReExtract Warn] {it.get('id')}: {exc}", flush=True)
                    return decoded

                # Prefetch up to 4 decoded batches ahead of GPU
                inflight: List[concurrent.futures.Future] = []
                b_iter = iter(batches)
                for _ in range(min(4, len(batches))):
                    inflight.append(pool.submit(_decode_batch, next(b_iter)))

                with torch.inference_mode():
                    while inflight:
                        decoded = inflight.pop(0).result()
                        try:
                            inflight.append(pool.submit(_decode_batch, next(b_iter)))
                        except StopIteration:
                            pass
                        if not decoded:
                            continue

                        lengths = [len(w) for _, w in decoded]
                        max_l = max(lengths)
                        bsz = len(decoded)
                        batch_np = np.zeros((bsz, max_l), dtype=np.float32)
                        mask_np = np.zeros((bsz, max_l), dtype=np.int64)
                        for i, (_, w) in enumerate(decoded):
                            batch_np[i, : len(w)] = w
                            mask_np[i, : len(w)] = 1

                        bt = torch.from_numpy(batch_np).to(resolved_dev, non_blocking=True)
                        mt = torch.from_numpy(mask_np).to(resolved_dev, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            out = model(bt, attention_mask=mt)["last_hidden_state"]
                        out_np = out.float().cpu().numpy()

                        len_t = torch.tensor(lengths, dtype=torch.long)
                        if hasattr(model, "_get_feat_extract_output_lengths"):
                            out_lens = model._get_feat_extract_output_lengths(len_t).tolist()
                        else:
                            out_lens = [max(1, l // 320) for l in lengths]

                        for i, (fp, w) in enumerate(decoded):
                            ti = max(1, min(int(out_lens[i]), out_np.shape[1]))
                            cq, cscale = quantize_content_int8(out_np[i, :ti])
                            write_q.put((fp, cq, cscale))
                            converted_total += 1
                            audio_sec_total += len(w) / 16000.0

                write_q.join()
                if write_errors:
                    sample_err = "; ".join(write_errors[:3])
                    raise RuntimeError(f"Write errors in shard {h} ({len(write_errors)} total): {sample_err}")

                (mark_p / f"embedder_{safe_tag}_shard_{h}.done").touch()
                el = max(time.time() - t_global, 1e-3)
                xrt = audio_sec_total / el
                rem_shards = len(pending_shards) - s_idx
                eta_m = (el / s_idx) * rem_shards / 60.0
                print(
                    f"  [ReExtract] Shard {s_idx}/{len(pending_shards)} ({h}) done | "
                    f"{converted_total:,} clips | {audio_sec_total / 3600:.1f}h | "
                    f"{xrt:.0f}x RT | ETA={eta_m:.1f}m",
                    flush=True,
                )
    finally:
        for _ in writer_threads:
            write_q.put(None)
        for t in writer_threads:
            t.join()

    manifest["embedder"] = embedder_name
    tmp_m = man_p.with_suffix(".tmp")
    tmp_m.write_text(json.dumps(manifest), encoding="utf-8")
    tmp_m.replace(man_p)
    el = time.time() - t_global
    print(
        f"[ReExtract] COMPLETE: {converted_total:,} clips ({audio_sec_total / 3600:.1f}h) -> '{embedder_name}' "
        f"in {el / 60:.1f} min ({audio_sec_total / max(el, 1.0):.0f}x RT).",
        flush=True,
    )
    return converted_total


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Convert cached HSVC .npz content features to another embedder (e.g. spin-v2).")
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--feat-dir", type=str, required=True)
    p.add_argument("--embedder", type=str, default="spin-v2")
    p.add_argument("--markers-dir", type=str, default="")
    p.add_argument("--device", type=str, default="")
    p.add_argument("--max-batch-sec", type=float, default=128.0)
    p.add_argument("--max-batch-size", type=int, default=48)
    p.add_argument("--readers", type=int, default=4)
    p.add_argument("--writers", type=int, default=4)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    reextract_embedder_features(
        manifest_path=args.manifest,
        feat_dir=args.feat_dir,
        embedder_name=args.embedder,
        markers_dir=args.markers_dir or None,
        device=args.device or None,
        max_batch_sec=args.max_batch_sec,
        max_batch_size=args.max_batch_size,
        readers=args.readers,
        writers=args.writers,
        force=args.force,
    )


if __name__ == "__main__":
    main()
