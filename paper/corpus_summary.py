"""Summarize final HSVC v2 manifest splits, source groups, and sampling weights."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess


PREFIX_NAMES = {
    "ar": "Arabic speech corpora", "ears": "EARS", "es": "OpenSLR Latin American Spanish",
    "exp": "Expresso Read", "expc": "Expresso Conversational", "gtv2": "GTSinger",
    "hi": "IndicTTS Hindi", "hifi": "HiFi-TTS", "m4": "M4Singer / Opencpop",
    "ptbr": "TTS-Portuguese-Corpus", "rav": "RAVDESS", "ru": "RUSLAN",
    "ta": "IndicTTS Tamil", "tr": "Turkish TTS Data", "uk": "OpenSLR UK and Ireland",
    "vctk": "VCTK", "vi": "Vietnamese Adam TTS", "vs": "VocalSet",
}
GT_LANG = dict(english="en", spanish="es", chinese="zh", japanese="ja", korean="ko",
               french="fr", german="de", italian="it", russian="ru")


def language(row, prefix):
    if row.get("lang"):
        return row["lang"].lower()
    if prefix == "gtv2":
        return GT_LANG[row["style"].lower().split("_")[0]]
    if prefix in ("ar", "es", "hi", "ru", "ta", "tr", "vi"):
        return prefix
    return {"m4": "zh", "ptbr": "pt"}.get(prefix, "en")


def audit_uncached_audio(row):
    import soundfile as sf

    path = Path(row["path"])
    if not path.is_file():
        return "missing", None
    try:
        sf.read(path, dtype="float32")
        loader_failed = False
    except (ValueError, RuntimeError):
        loader_failed = True
    integrity = subprocess.run(["flac", "-t", "--silent", str(path)], capture_output=True)
    if integrity.returncode:
        return "flac_integrity_failure", loader_failed
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "48000", "-"],
        capture_output=True, check=True,
    )
    duration = len(decoded.stdout) / (4 * 48000)
    # The published manifest stores durations to millisecond precision.
    return ("shorter_than_manifest" if duration < row["duration"] - 0.001 else "duration_not_short"), loader_failed


def manifest_summary(path, features=None, fallback_features=None, *, audit_audio=False):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    stats = defaultdict(lambda: {"seconds": 0.0, "clips": 0, "speakers": set()})
    hours = defaultdict(lambda: {"speech": 0.0, "singing": 0.0})
    training_ids = set()
    training_speakers = set()
    heldout_ids = set()
    heldout_speakers = set()
    for split, rows in manifest.items():
        if not isinstance(rows, list):
            continue
        category = "heldout" if split.startswith("unseen_") else split
        for row in rows:
            prefix = row["id"].split("_")[0]
            bucket = stats[PREFIX_NAMES[prefix], category]
            bucket["seconds"] += row["duration"]
            bucket["clips"] += 1
            bucket["speakers"].add(row["speaker"])
            if category == "train":
                mode = "singing" if row["domain"].startswith("singing") else "speech"
                hours[language(row, prefix)][mode] += row["duration"] / 3600
                training_ids.add(row["id"])
                training_speakers.add(row["speaker"])
            elif category == "heldout":
                heldout_ids.add(row["id"])
                heldout_speakers.add(row["speaker"])

    for alpha in (1, 0.5):
        for mode, mass in (("speech", 0.75), ("singing", 0.25)):
            denom = sum(item[mode]**alpha for item in hours.values())
            for item in hours.values():
                field = f"share_alpha_{alpha}"
                item[field] = item.get(field, 0.0) + mass * item[mode]**alpha / denom

    sources = defaultdict(dict)
    speaker_memberships = Counter()
    for (source, split), bucket in sorted(stats.items()):
        sources[source][split] = dict(hours=bucket["seconds"] / 3600, clips=bucket["clips"],
                                     speaker_ids=len(bucket["speakers"]))
        if split == "train":
            speaker_memberships.update(bucket["speakers"])
    if len(training_speakers) != manifest["num_speakers"] or training_speakers != set(manifest["speaker_to_id"]):
        raise ValueError("Training speaker IDs disagree with the manifest inventory")
    if len(training_ids) != len(manifest["train"]):
        raise ValueError("Duplicate training clip IDs")

    overlapping_groups = Counter(
        tuple(sorted(source for (source, split), bucket in stats.items()
                     if split == "train" and speaker in bucket["speakers"]))
        for speaker, memberships in speaker_memberships.items() if memberships > 1
    )
    result = dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                  training_unique_speaker_ids=len(training_speakers),
                  training_speaker_group_memberships=sum(speaker_memberships.values()),
                  training_speaker_group_overlaps=[
                      {"groups": groups, "shared_speaker_ids": count}
                      for groups, count in sorted(overlapping_groups.items())
                  ],
                  training_heldout_clip_overlap=len(training_ids & heldout_ids),
                  training_heldout_speaker_overlap=len(training_speakers & heldout_speakers),
                  sources=sources,
                  language_hours_and_shares=dict(sorted(hours.items())))
    if features is not None:
        # Match the historical loader's two current-cache paths and legacy fallback.
        missing_groups = Counter()
        missing_audio = 0
        uncached_audio = defaultdict(Counter)
        for row in manifest["train"]:
            clip = row["id"]
            shard = hashlib.md5(clip.encode()).hexdigest()[:2]
            paths = [features / shard / f"{clip}.npz", features / f"{clip}.npz"]
            if fallback_features is not None:
                paths.append(fallback_features / f"{clip}.npz")
            if not any(path.exists() for path in paths):
                group = PREFIX_NAMES[clip.split("_")[0]]
                missing_groups[group] += 1
                missing_audio += not Path(row["path"]).is_file()
                if audit_audio:
                    disposition, loader_failed = audit_uncached_audio(row)
                    uncached_audio[group][disposition] += 1
                    uncached_audio[group]["original_read_failures"] += int(bool(loader_failed))
        missing = sum(missing_groups.values())
        result["local_feature_cache"] = {
            "cached_training_clips": len(training_ids) - missing,
            "missing_training_clips": missing,
            "missing_by_source_group": dict(sorted(missing_groups.items())),
            "missing_audio_files_among_uncached_clips": missing_audio,
        }
        if audit_audio:
            result["local_feature_cache"]["uncached_audio_read_audit"] = dict(uncached_audio)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--fallback-features", type=Path)
    parser.add_argument("--audit-uncached-audio", action="store_true", help="Check uncached media with SoundFile, FLAC and FFmpeg.")
    args = parser.parse_args()
    for path in (args.features, args.fallback_features):
        if path is not None and not path.is_dir():
            parser.error(f"Feature directory does not exist: {path}")
    if args.fallback_features and not args.features:
        parser.error("--fallback-features requires --features")
    if args.audit_uncached_audio and not args.features:
        parser.error("--audit-uncached-audio requires --features")
    print(json.dumps(manifest_summary(args.manifest, args.features, args.fallback_features,
                                      audit_audio=args.audit_uncached_audio), indent=2))
