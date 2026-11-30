"""Summarize final HSVC v2 manifest splits, source groups, and sampling weights."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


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


def manifest_summary(path):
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
    for (source, split), bucket in sorted(stats.items()):
        sources[source][split] = dict(hours=bucket["seconds"] / 3600, clips=bucket["clips"],
                                     speaker_ids=len(bucket["speakers"]))
    return dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                training_heldout_clip_overlap=len(training_ids & heldout_ids),
                training_heldout_speaker_overlap=len(training_speakers & heldout_speakers),
                sources=sources,
                language_hours_and_shares=dict(sorted(hours.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(manifest_summary(args.manifest), indent=2))
