#!/usr/bin/env python3
"""One-click from-scratch pretraining launcher for HSVC-Base-48k v4.2 (48000_v4_2_spin).

Designed for single-GPU consumer cards (tuned for RTX 3060 Ti 8 GB & RTX 4070 12 GB, BF16)
on Linux or Windows. For automatic environment setup, run the companion script:

    Linux   : bash scripts/train_v4_2_from_scratch.sh
    Windows : scripts\train_v4_2_from_scratch.bat   (or double-click it)

Or run directly in an existing CUDA PyTorch environment:

    python scripts/train_v4_2_from_scratch.py

What it does automatically (100% resumable if interrupted or rebooted):
  1. Verifies Python, CUDA GPU, and installs any missing lightweight runtime packages.
  2. Auto-selects safe batch size / LR / DataLoader workers for the detected GPU VRAM
     (RTX 3060 Ti 8 GB -> bs=12, ~5.3 GB VRAM; RTX 4070 12 GB -> bs=16, ~6.5 GB VRAM).
  3. Streams and extracts the 756 h 48 kHz FLAC corpus directly from Hugging Face
     (`IAHispano/hsvc-48k-flac-756h`) with zero duplicate .tar storage on disk.
  4. Downloads, SHA-256 verifies, and extracts all precomputed .npz features and
     manifest from `IAHispano/hsvc-48k-flac-756h-features` (566,463 clips, 597 speakers).
  5. Converts cached .npz content features in-place to `spin-v2` via tight length-bucketed
     BF16 batching (~20-35 min, 0 GiB extra disk, 16 resumable shards; skipped if already done).
  6. Launches full from-scratch training of HSVC-v4.2 (`48000_v4_2_spin`: spin-v2 +
     causal per-frame Spec2D + soft_headroom_limit + 12-head MultiDomainSANDiscriminator +
     HarmonicPeakValley + swap_contrast + SubbandEnvelope + 45 Hz HPF + spin-v2 anchor +
     pretrain HF bandwidth-extension dropout + cached real discriminator fmaps + torch.compile)
     with NO pretrained weights, saving milestones every 10k steps and auto-resuming.

Disk requirement: ~210 GiB free SSD space (pass `--work-dir /path/to/ssd` if needed).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import getpass
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CORPUS_REPO = "IAHispano/hsvc-48k-flac-756h"
CORPUS_REVISION = "fa4392176b9f54126f678b0b461a41f73c4db239"
CORPUS_BASE_URL = f"https://huggingface.co/datasets/{CORPUS_REPO}/resolve/{CORPUS_REVISION}/archives"
FEATURES_REPO = "IAHispano/hsvc-48k-flac-756h-features"

ALL_ARCHIVES = [
    "arabic.tar",
    "ears.tar",
    "expresso_conv.tar",
    "gtsinger_v2.tar",
    "hifitts.tar",
    "hindi.tar",
    "m4singer.tar",
    "openslr_es.tar",
    "openslr_uk.tar",
    "pt_br.tar",
    "ravdess.tar",
    "slavic.tar",
    "tamil.tar",
    "turkish.tar",
    "v1_wavs.tar",
    "vietnamese.tar",
]

REQUIRED_PACKAGES = [
    ("huggingface_hub", "huggingface_hub>=0.25.0"),
    ("zstandard", "zstandard>=0.22.0"),
    ("soundfile", "soundfile"),
    ("soxr", "soxr"),
    ("scipy", "scipy"),
    ("numpy", "numpy"),
    ("transformers", "transformers"),
    ("einops", "einops"),
    ("tensorboard", "tensorboard"),
    ("tqdm", "tqdm"),
    ("torchaudio", "torchaudio"),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_dependencies(auto_install: bool = True, dry_run: bool = False) -> None:
    if importlib.util.find_spec("torch") is None:
        launcher_hint = (
            r"scripts\train_v4_2_from_scratch.bat"
            if platform.system() == "Windows"
            else "bash scripts/train_v4_2_from_scratch.sh"
        )
        raise RuntimeError(
            "PyTorch is not installed in this Python environment.\n"
            f"Run `{launcher_hint}` to auto-install the full env, or install CUDA PyTorch:\n"
            "  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128"
        )

    missing = [pip_spec for mod, pip_spec in REQUIRED_PACKAGES if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    if dry_run:
        log(f"[dry-run] Would auto-install missing packages on real run: {', '.join(missing)}")
        return
    if not auto_install:
        raise RuntimeError(f"Missing required packages: {', '.join(missing)}. Install with pip/uv and retry.")
    log(f"Installing missing Python packages: {', '.join(missing)}")
    if importlib.util.find_spec("pip") is not None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    elif shutil.which("uv"):
        subprocess.run(["uv", "pip", "install", "--python", sys.executable, "-q", *missing], check=True)
    else:
        raise RuntimeError(
            f"Neither `pip` nor `uv` was found to install missing packages: {', '.join(missing)}."
        )


def detect_gpu_profile() -> Tuple[str, float, int, float, float, int]:
    """Return (gpu_name, vram_gib, batch_size, lr_g, lr_d, num_workers).

    Probes CUDA inside a short-lived subprocess so the parent launcher process
    never creates a CUDA context (saving ~400-600 MiB of VRAM for training).
    """
    probe_code = (
        "import json, torch; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "p = torch.cuda.get_device_properties(0); "
        "print(json.dumps({'name': p.name, 'vram_gib': p.total_memory / (1024**3), "
        "'bf16': bool(torch.cuda.is_bf16_supported())}))"
    )
    try:
        raw = subprocess.check_output(
            [sys.executable, "-c", probe_code], text=True, encoding="utf-8", errors="replace"
        ).strip()
        info = json.loads(raw.splitlines()[-1])
    except Exception as exc:
        raise RuntimeError(
            "CUDA GPU not detected by PyTorch (`torch.cuda.is_available() == False`).\n"
            f"Make sure NVIDIA drivers and CUDA-enabled PyTorch are installed. ({exc})"
        ) from None

    gpu_name = str(info["name"])
    vram_gib = float(info["vram_gib"])
    bf16_ok = bool(info["bf16"])
    log(f"Detected GPU: {gpu_name} ({vram_gib:.1f} GiB VRAM, BF16={'yes' if bf16_ok else 'no'})")

    # Safe peak VRAM targets for 48000_v4_2_spin (disc_frames=48 + cached fmap_r)
    if vram_gib >= 36.0:
        bs, lr_g, lr_d = 48, 2.5e-4, 1.8e-4
    elif vram_gib >= 22.0:
        bs, lr_g, lr_d = 24, 2.2e-4, 1.6e-4
    elif vram_gib >= 10.5:
        # RTX 4070 / 4070 Super (12 GiB) & 16 GiB cards: bs=16 uses ~6.5 GiB VRAM
        bs, lr_g, lr_d = 16, 2.2e-4, 1.6e-4
    elif vram_gib >= 7.5:
        # RTX 3060 Ti / 3070 / 4060 (8 GiB): bs=12 uses ~5.3 GiB VRAM with cached fmap_r + disc_frames=48
        bs, lr_g, lr_d = 12, 2.0e-4, 1.5e-4
    else:
        bs, lr_g, lr_d = 8, 1.6e-4, 1.2e-4

    cpus = os.cpu_count() or 4
    if platform.system() == "Windows":
        workers = min(4, max(2, cpus // 2))
    else:
        workers = min(6, max(2, cpus // 2))
    return gpu_name, vram_gib, bs, lr_g, lr_d, workers


def resolve_hf_token(cli_token: str, cli_token_file: str, features_repo: str) -> Optional[str]:
    from huggingface_hub import HfApi, get_token

    token = cli_token.strip()
    if not token and cli_token_file:
        p = Path(cli_token_file).expanduser()
        if not p.is_file():
            raise RuntimeError(f"HF token file not found: {p}")
        token = p.read_text(encoding="utf-8").strip()
    if not token:
        token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        token = (get_token() or "").strip()

    try:
        HfApi(token=token or None).dataset_info(features_repo)
        return token or None
    except Exception as exc:
        if token:
            raise RuntimeError(
                f"Provided Hugging Face token could not access {features_repo}: {exc}"
            ) from None

    if sys.stdin.isatty():
        log(f"Dataset '{features_repo}' requires Hugging Face authentication.")
        entered = getpass.getpass("Paste Hugging Face read token (input hidden): ").strip()
        if entered:
            HfApi(token=entered).dataset_info(features_repo)
            return entered

    raise RuntimeError(
        f"Dataset '{features_repo}' is private/gated and no HF token was found.\n"
        "Run `hf auth login` (or set `HF_TOKEN=hf_...`) and re-run this script."
    )


def _tar_extractall(tar: tarfile.TarFile, dest: Path) -> None:
    if sys.version_info >= (3, 12):
        tar.extractall(dest, filter="data")
    else:
        tar.extractall(dest)


def stream_extract_audio_archive(
    name: str,
    audio_v1: Path,
    audio_v2: Path,
    markers: Path,
    hf_token: Optional[str],
) -> None:
    marker = markers / f"tar_{name}.done"
    if marker.exists():
        return
    target = audio_v1 if name == "v1_wavs.tar" else audio_v2
    url = f"{CORPUS_BASE_URL}/{name}?download=true"
    headers = {"User-Agent": "hsvc-v4.2-trainer/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    for attempt in range(1, 4):
        try:
            log(f"Streaming {name} -> {target} (attempt {attempt}/3)...")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                with tarfile.open(fileobj=resp, mode="r|") as tar:
                    _tar_extractall(tar, target)
            marker.touch()
            log(f"Extracted {name}")
            return
        except Exception as exc:
            log(f"Retry {attempt}/3 failed for {name}: {type(exc).__name__}: {exc}")
            if attempt == 3:
                raise
            time.sleep(5 * attempt)


def restore_corpus_and_features(
    work_dir: Path,
    hf_token: Optional[str],
    download_workers: int,
    skip_disk_check: bool = False,
) -> Tuple[Path, Path]:
    import zstandard
    from huggingface_hub import HfApi, hf_hub_download
    from hsvc.vc.prepare_pretrain import feat_path_for

    audio_v2 = work_dir / "logs" / "pretrain_v2" / "audio"
    audio_v1 = work_dir / "logs" / "pretrain"
    v3_dir = work_dir / "logs" / "pretrain_v3"
    feat_dir = v3_dir / "features"
    markers = work_dir / ".markers"
    manifest_path = v3_dir / "manifest.json"

    for d in (audio_v2, audio_v1, v3_dir, feat_dir, markers):
        d.mkdir(parents=True, exist_ok=True)

    free_gib = shutil.disk_usage(work_dir).free / float(1024**3)
    pending_archives = [a for a in ALL_ARCHIVES if not (markers / f"tar_{a}.done").exists()]
    if pending_archives and not skip_disk_check:
        needed_gib = 205.0 if len(pending_archives) == len(ALL_ARCHIVES) else 60.0
        if free_gib < needed_gib:
            raise RuntimeError(
                f"Insufficient free disk space at {work_dir}: {free_gib:.1f} GiB free, "
                f"need >= {needed_gib:.0f} GiB.\n"
                "Pass `--work-dir /path/to/larger/ssd` (or `--skip-disk-check` to override)."
            )

    if pending_archives:
        log(
            f"Streaming {len(pending_archives)}/{len(ALL_ARCHIVES)} 48 kHz FLAC corpus archives "
            f"({download_workers} parallel streams; {free_gib:.1f} GiB free)..."
        )
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=download_workers) as pool:
            futs = [
                pool.submit(stream_extract_audio_archive, name, audio_v1, audio_v2, markers, hf_token)
                for name in pending_archives
            ]
            for fut in futs:
                fut.result()
        log(f"48 kHz FLAC corpus ready in {(time.time() - t0) / 60:.1f} min.")
    else:
        log("All 16 audio corpus archives already extracted.")

    if manifest_path.is_file():
        log(f"Prepared feature manifest already ready -> {manifest_path}")
        return manifest_path, feat_dir

    api = HfApi(token=hf_token)
    revision = api.dataset_info(FEATURES_REPO).sha
    index_file = hf_hub_download(
        FEATURES_REPO, "index.json", repo_type="dataset", revision=revision, token=hf_token
    )
    index = json.loads(Path(index_file).read_text(encoding="utf-8"))

    staging = work_dir / "feature_stage"
    staging.mkdir(exist_ok=True)

    def fetch_verified(entry: dict) -> Path:
        name = entry["name"]
        archive = Path(
            hf_hub_download(
                FEATURES_REPO,
                name,
                repo_type="dataset",
                revision=revision,
                token=hf_token,
                local_dir=str(staging),
            )
        )
        h = hashlib.sha256()
        with archive.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        if archive.stat().st_size != entry["size"] or h.hexdigest() != entry["sha256"]:
            archive.unlink(missing_ok=True)
            raise RuntimeError(f"Feature shard {name} failed SHA-256 verification.")
        return archive

    def extract_shard(entry: dict) -> None:
        name = entry["name"]
        marker = markers / f"cache_{entry['sha256']}"
        if marker.is_file() and all((feat_dir / b).is_dir() for b in entry["buckets"]):
            return
        for attempt in range(1, 4):
            try:
                archive = fetch_verified(entry)
                with archive.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as raw:
                    with tarfile.open(fileobj=raw, mode="r|") as shard:
                        _tar_extractall(shard, feat_dir)
                archive.unlink(missing_ok=True)
                marker.touch()
                log(f"Restored {name}")
                return
            except Exception as exc:
                log(f"Feature shard {name} attempt {attempt}/3 failed ({type(exc).__name__}: {exc})")
                if attempt == 3:
                    raise
                time.sleep(5 * attempt)

    log(
        f"Restoring {index['clips']:,} pre-extracted clips from {len(index['shards'])} shards "
        f"({download_workers} parallel streams)..."
    )
    t_ft = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=download_workers) as pool:
        futs = [pool.submit(extract_shard, entry) for entry in index["shards"]]
        for fut in futs:
            fut.result()

    man_archive = fetch_verified(index["manifest"])
    with man_archive.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as raw:
        manifest = json.load(raw)
    man_archive.unlink(missing_ok=True)
    shutil.rmtree(staging, ignore_errors=True)

    for items in manifest.values():
        if not isinstance(items, list):
            continue
        for item in items:
            rel = Path(item["path"])
            item["path"] = str((work_dir / rel).resolve())

    missing = sum(
        not Path(it["path"]).is_file() or not Path(feat_path_for(str(feat_dir), it["id"])).is_file()
        for it in manifest["train"]
    )
    if missing:
        raise RuntimeError(f"Audio or .npz features missing for {missing:,} training clips.")

    tmp_path = manifest_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(manifest), encoding="utf-8")
    tmp_path.replace(manifest_path)
    log(f"Validated {len(manifest['train']):,} clips across {manifest['num_speakers']} speakers in {(time.time() - t_ft) / 60:.1f} min.")
    return manifest_path, feat_dir


def upload_milestones_to_hf(
    repo_id: str,
    out_dir: Path,
    export_prefix: str,
    hf_token: Optional[str],
    uploaded_cache: Dict[str, Tuple[int, int]],
    step_label: str,
) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=hf_token)
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)

    candidates = []
    latest = out_dir / "latest_ckpt.pt"
    if latest.is_file():
        candidates.append((latest, "latest_ckpt.pt"))
    for fp in sorted(out_dir.glob(f"{export_prefix}*.pth")):
        candidates.append((fp, fp.name))
    for tb in sorted(out_dir.glob("events.out.tfevents.*")):
        candidates.append((tb, tb.name))

    ops = []
    sigs = {}
    for src_f, repo_name in candidates:
        st = src_f.stat()
        sig = (st.st_size, int(st.st_mtime))
        if uploaded_cache.get(repo_name) != sig:
            ops.append(CommitOperationAdd(path_in_repo=repo_name, path_or_fileobj=str(src_f)))
            sigs[repo_name] = sig

    if not ops:
        return
    for attempt in range(1, 4):
        try:
            api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=ops,
                commit_message=f"HSVC-v4.2 from-scratch sync ({step_label})",
            )
            uploaded_cache.update(sigs)
            log(f"Backed up {len(ops)} file(s) to HF {repo_id} ({step_label}).")
            return
        except Exception as exc:
            log(f"HF backup attempt {attempt}/3 failed ({type(exc).__name__}: {exc})")
            time.sleep(10 * attempt)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="One-click from-scratch pretraining for HSVC-Base-48k v4.2 (48000_v4_2_spin)."
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "v4_2_from_scratch",
        help="SSD directory for corpus audio, extracted features, and checkpoints (~210 GiB required).",
    )
    p.add_argument("--config", type=str, default="48000_v4_2_spin", help="Bundled config name or JSON path (default: 48000_v4_2_spin).")
    p.add_argument("--embedder", type=str, default="spin-v2", help="Content embedder to pretrain with (default: spin-v2).")
    p.add_argument("--steps", type=int, default=150000, help="Total training steps from scratch (default: 150,000).")
    p.add_argument("--batch-size", type=int, default=0, help="Override auto-selected batch size (0 = auto; 12 on 8 GB / 16 on 12 GB).")
    p.add_argument("--num-workers", type=int, default=-1, help="Override DataLoader workers (-1 = auto).")
    p.add_argument("--lr-g", type=float, default=0.0, help="Override generator peak LR (0 = auto).")
    p.add_argument("--lr-d", type=float, default=0.0, help="Override discriminator peak LR (0 = auto).")
    p.add_argument("--warmup-steps", type=int, default=2000, help="Linear LR warmup steps (default: 2,000).")
    p.add_argument("--adv-warmup", type=int, default=4000, help="Steps before 12-head SAN adversarial ramp (default: 4,000).")
    p.add_argument("--swap-start", type=int, default=12000, help="Steps before cross-speaker swaps start (default: 12,000).")
    p.add_argument("--swap-every", type=int, default=3, help="Cross-speaker swap cadence in steps (default: 3).")
    p.add_argument("--save-every", type=int, default=10000, help="Milestone export + resume checkpoint interval (default: 10,000).")
    p.add_argument("--export-prefix", type=str, default="hsvc_base_48k_v4_2_spin", help="Exported .pth filename prefix.")
    p.add_argument("--download-workers", type=int, default=4, help="Parallel streams for dataset download/extraction.")
    p.add_argument("--hf-token", type=str, default="", help="Hugging Face token (or set HF_TOKEN / `hf auth login`).")
    p.add_argument("--hf-token-file", type=str, default="", help="Path to a file containing a Hugging Face token.")
    p.add_argument("--hf-upload-repo", type=str, default="", help="Optional private HF model repo to back up every milestone.")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile on the discriminator even when Triton is available.")
    p.add_argument("--no-auto-install", action="store_true", help="Do not pip/uv-install missing helper packages automatically.")
    p.add_argument("--skip-disk-check", action="store_true", help="Skip the 205 GiB free-space safety check.")
    p.add_argument("--dry-run", action="store_true", help="Print detected GPU profile and exact training command, then exit.")
    return p.parse_args()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    args = parse_args()
    ensure_dependencies(auto_install=not args.no_auto_install, dry_run=args.dry_run)

    gpu_name, vram_gib, auto_bs, auto_lr_g, auto_lr_d, auto_workers = detect_gpu_profile()
    batch_size = args.batch_size if args.batch_size > 0 else auto_bs
    lr_g = args.lr_g if args.lr_g > 0.0 else auto_lr_g
    lr_d = args.lr_d if args.lr_d > 0.0 else auto_lr_d
    num_workers = args.num_workers if args.num_workers >= 0 else auto_workers

    work_dir = args.work_dir.expanduser().resolve()
    if platform.system() == "Windows" and len(str(work_dir)) > 140:
        log(
            f"WARNING: --work-dir path is long ({len(str(work_dir))} chars) on Windows. "
            r"Consider using a shorter path such as `--work-dir C:\hsvc_v4_2` to avoid MAX_PATH issues."
        )
    out_dir = work_dir / "checkpoints" / args.export_prefix
    manifest_preview = work_dir / "logs" / "pretrain_v3" / "manifest.json"
    feat_preview = work_dir / "logs" / "pretrain_v3" / "features"

    total_crops = args.steps * batch_size
    epochs_equiv = total_crops / 566463.0
    anchor_hinge = 0.84 if args.embedder.strip().lower() == "spin-v2" else 0.88
    use_compile = (not args.no_compile) and (importlib.util.find_spec("triton") is not None)

    log("=" * 72)
    log(f"HSVC-Base-48k v4.2 ({args.config}, embedder={args.embedder}) — FROM-SCRATCH PRETRAINING")
    log(f"  GPU          : {gpu_name} ({vram_gib:.1f} GiB)")
    log(f"  Mode         : 100% FROM SCRATCH (no pretrained G or D weights)")
    log(f"  Config       : {args.config} (causal Spec2D + soft_headroom_limit + 12-head SAN + {args.embedder})")
    log(f"  Schedule     : {args.steps:,} steps @ bs={batch_size} ({total_crops/1e6:.2f}M crops ≈ {epochs_equiv:.2f} epochs)")
    log(f"  LR / Warmups : lr_g={lr_g:.1e}, lr_d={lr_d:.1e}, warmup={args.warmup_steps:,}, adv={args.adv_warmup:,}, swap={args.swap_start:,} (every {args.swap_every})")
    log(f"  Speedups     : zero-grad real D + fake-only swap D + disc_frames=48 + torch.compile={'on' if use_compile else 'off (no Triton)'}")
    log(f"  Work Dir     : {work_dir}")
    log(f"  Checkpoints  : {out_dir} (every {args.save_every:,} steps, auto-resume enabled)")
    log("=" * 72)

    def build_train_cmd(manifest_p: Path, feat_p: Path) -> List[str]:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "hsvc.vc.pretrain",
            "--manifest", str(manifest_p),
            "--feat-dir", str(feat_p),
            "--out-dir", str(out_dir),
            "--export-prefix", args.export_prefix,
            "--config", args.config,
            "--embedder", args.embedder,
            "--steps", str(args.steps),
            "--batch-size", str(batch_size),
            "--num-workers", str(num_workers),
            "--lr-g", f"{lr_g:.6g}",
            "--lr-d", f"{lr_d:.6g}",
            "--warmup-steps", str(args.warmup_steps),
            "--adv-warmup", str(args.adv_warmup),
            "--swap-start", str(args.swap_start),
            "--swap-every", str(args.swap_every),
            "--swap-disc-weight", "0.30",
            "--content-anchor-weight", "12.0",
            "--content-anchor-hinge", f"{anchor_hinge:.2f}",
            "--highpass-hz", "45.0",
            "--sub-f0-weight", "1.5",
            "--sampling-alpha", "0.5",
            "--singing-ratio", "0.25",
            "--log-every", "250",
            "--save-every", str(args.save_every),
            "--tb-log-every", "100",
            "--tb-media-every", "5000",
            "--resume",
        ]
        if use_compile:
            cmd.append("--compile")
        return cmd

    if args.dry_run:
        cmd = build_train_cmd(manifest_preview, feat_preview)
        if args.embedder.strip().lower() != "contentvec":
            log(f"[dry-run] Would first convert .npz features in-place -> {args.embedder} via `python -m hsvc.vc.reextract_embedder`")
        log("Dry run command:")
        print("  " + " ".join(cmd))
        return

    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_token = resolve_hf_token(args.hf_token, args.hf_token_file, FEATURES_REPO)
    manifest_path, feat_dir = restore_corpus_and_features(
        work_dir=work_dir,
        hf_token=hf_token,
        download_workers=args.download_workers,
        skip_disk_check=args.skip_disk_check,
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if platform.system() == "Linux":
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if args.embedder.strip().lower() != "contentvec":
        log(f"Ensuring cached .npz features use '{args.embedder}' (subprocess, 0 extra disk, 16 resumable shards)...")
        reextract_cmd = [
            sys.executable,
            "-u",
            "-m",
            "hsvc.vc.reextract_embedder",
            "--manifest", str(manifest_path),
            "--feat-dir", str(feat_dir),
            "--embedder", args.embedder,
            "--markers-dir", str(work_dir / ".markers"),
            "--readers", str(max(2, min(6, num_workers))),
            "--writers", str(max(2, min(6, num_workers))),
        ]
        subprocess.run(reextract_cmd, cwd=str(REPO_ROOT), env=env, check=True)

    cmd = build_train_cmd(manifest_path, feat_dir)
    log("Launching HSVC-v4.2 from-scratch training...")
    log("$ " + " ".join(cmd))

    train_log_path = out_dir / "train.log"
    uploaded_cache: Dict[str, Tuple[int, int]] = {}
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        with train_log_path.open("a", encoding="utf-8") as log_fp:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log_fp.write(line)
                log_fp.flush()
                if args.hf_upload_repo and "[Saved milestone @ step" in line:
                    step = line.split("[Saved milestone @ step ", 1)[1].split("]", 1)[0].strip()
                    upload_milestones_to_hf(
                        args.hf_upload_repo, out_dir, args.export_prefix, hf_token, uploaded_cache, f"step_{step}"
                    )
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Training exited with non-zero code {rc}. See {train_log_path}")
    except KeyboardInterrupt:
        log("Interrupted by user — terminating trainer cleanly. Re-run this script anytime to resume.")
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise SystemExit(130)

    if args.hf_upload_repo:
        upload_milestones_to_hf(args.hf_upload_repo, out_dir, args.export_prefix, hf_token, uploaded_cache, "final")
    log(f"ALL DONE! Final checkpoints saved in: {out_dir}")


if __name__ == "__main__":
    main()
