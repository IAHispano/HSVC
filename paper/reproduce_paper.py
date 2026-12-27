"""One-command reproducibility and integrity verifier for HSVC_Paper.pdf.

Verifies:
  1. SHA-256 integrity of every archived dataset in paper/data/ against SHA256SUMS.txt.
  2. Key headline statistics in the paper directly from raw archived JSON files.
  3. Zero personal filesystem paths leaked in paper scripts or archived data.
  4. Optional full figure regeneration (--regenerate-figures).

Usage:
    python paper/reproduce_paper.py --verify-only
    python paper/reproduce_paper.py --regenerate-figures
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
DATA_DIR = PAPER_DIR / "data"
REPO_ROOT = PAPER_DIR.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums() -> int:
    sums_path = DATA_DIR / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing checksum manifest: {sums_path}")
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split(None, 1)
        target = DATA_DIR / rel.strip()
        if not target.is_file():
            raise FileNotFoundError(f"Missing archived data file: {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
        checked += 1
    print(f"[OK] Verified SHA-256 checksums for {checked} files in paper/data/")
    return checked


def verify_headline_numbers() -> None:
    corpus = json.loads((DATA_DIR / "corpus_summary.json").read_text(encoding="utf-8"))
    assert corpus["training_unique_speaker_ids"] == 597
    assert corpus["training_heldout_clip_overlap"] == 0
    assert corpus["training_heldout_speaker_overlap"] == 0
    train_h = sum(v["train"]["hours"] for v in corpus["sources"].values() if "train" in v)
    assert abs(train_h - 729.80) < 0.05, f"Unexpected train hours: {train_h}"

    rvc = json.loads((DATA_DIR / "p225_hsvc_v411_vs_rvc.json").read_text(encoding="utf-8"))
    assert abs(rvc["screen_128"]["rvc_200e_rmvpe"]["en_52"]["wer"] - 7.85) < 0.02
    assert abs(rvc["screen_128"]["rvc_200e_rmvpe"]["es_40"]["wer"] - 20.89) < 0.02

    abl = json.loads((DATA_DIR / "v5_component_ablation.json").read_text(encoding="utf-8"))
    by_k = {r["key"]: r for r in abl["component_ablations"]}
    assert by_k["full_v5"]["silence_dbfs"] == -240.0
    assert by_k["no_sil_gate"]["silence_dbfs"] > -85.0
    assert by_k["full_v5"]["hop_image_sideband_db"] < by_k["no_half_hop"]["hop_image_sideband_db"] - 5.0
    assert by_k["full_v5"]["causality_leak_50ms"] == 0.0

    upg = json.loads((DATA_DIR / "v5_sota_upgrades.json").read_text(encoding="utf-8"))
    assert upg["stateful_streaming"]["chunk_ms_40_cpu_4t_ra"]["stateful_rtf95"] < 0.5
    assert upg["broadband_pink_noise_guard"]["pink_noise_3spk_voicing_pct"]["causal_sm5_mean"] < 1.5
    assert upg["broadband_pink_noise_guard"]["real_audio_safety_audit"]["synthetic_formant_whisper"]["max_bb_prob"] == 0.0

    emb = json.loads((DATA_DIR / "embedded_index_bench.json").read_text(encoding="utf-8"))
    assert emb["source_vectors"]["k4096_int8_mb"] < 3.5
    assert emb["retrieval_latency_10s_ms"]["k4096_int8_gpu"] < 2.0
    assert (
        emb["synthesis_p225_unseen_48clips"]["K4096_INT8 (ir=0.75)"]["EN"]["wavlm"]
        > emb["synthesis_p225_unseen_48clips"]["FAISS (ir=0.75)"]["EN"]["wavlm"]
    )

    shiro_v3 = json.loads((DATA_DIR / "p225_shiro_v3_screen.json").read_text(encoding="utf-8"))
    assert abs(shiro_v3["metrics"]["shiro_v3_ft_8step_ir75"]["en"]["wer"] - 8.43) < 0.02
    assert abs(shiro_v3["metrics"]["shiro_v3_ft_8step_ir0"]["es"]["wer"] - 13.40) < 0.02
    assert shiro_v3["cepstral_comb_5ms_audit"]["shiro_v3_ft_8step_ir0"]["en_cepstral_mean_db"] < 0.0

    v52 = json.loads((DATA_DIR / "p225_hsvc_v52_ablation.json").read_text(encoding="utf-8"))
    assert abs(v52["phaseA_zero_retrain_inference"]["metrics"]["v5_tta2x_ir0"]["en"]["wer"] - 6.98) < 0.02
    assert v52["phaseB2_strong_deleak_ft"]["metrics"]["v52_deleak_ir0"]["singers"]["we"] > 0.50
    assert v52["phaseB2_strong_deleak_ft"]["metrics"]["v52_deleak_raw_ir75"]["singers"]["we"] > 0.57
    print("[OK] Verified paper headline statistics against archived JSON data")


def verify_no_personal_paths() -> None:
    import re

    pat = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+")
    bad = []
    for p in list(DATA_DIR.glob("*.json")) + list(PAPER_DIR.glob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if pat.search(txt):
            bad.append(str(p.relative_to(REPO_ROOT)))
    if bad:
        raise AssertionError(f"Personal filesystem paths found in: {bad}")
    print("[OK] Verified zero personal filesystem paths in paper scripts & data")


def regenerate_figures() -> None:
    for script in ("generate_diagrams.py", "generate_v4_figure.py", "generate_v5_figures.py"):
        print(f"[RUN] python paper/{script}")
        subprocess.run([sys.executable, str(PAPER_DIR / script)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & reproduce HSVC paper artifacts.")
    ap.add_argument("--verify-only", action="store_true", help="Only verify checksums, numbers, and hygiene.")
    ap.add_argument("--regenerate-figures", action="store_true", help="Also regenerate paper vector figures.")
    args = ap.parse_args()

    verify_checksums()
    verify_headline_numbers()
    verify_no_personal_paths()
    if args.regenerate_figures and not args.verify_only:
        regenerate_figures()
    print("[DONE] All HSVC paper reproducibility checks passed.")


if __name__ == "__main__":
    main()
