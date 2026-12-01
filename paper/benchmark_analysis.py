"""Audit saved Applio scores and summarize paired source-speaker differences."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import unittest

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
MODELS = ("v1", "v2", "stream")
COMPONENTS = {
    "contentvec_sim": (0.65, 0.35, 0.35),
    "pitch_f1_50c": (0.0, 1.0, 0.25),
    "rms_corr": (0.50, 0.50, 0.15),
    "sv_target": (0.55, 0.40, 0.25),
}
METRICS = (*COMPONENTS, "f0_cents_med", "sv_source", "sv_shift", "comb_200hz_db", "vc_score")


def score(row, weights=None, *, clip=True):
    """Replicate composite_vc_score in Applio ce22254, with null standing for NaN."""
    numerator = denominator = 0.0
    for metric, (offset, scale, weight) in COMPONENTS.items():
        if weights is not None:
            weight = weights[metric]
        value = row.get(metric)
        if value is not None and not np.isnan(value):
            normalized = (value - offset) / scale
            numerator += weight * (np.clip(normalized, 0.0, 1.0) if clip else normalized)
            denominator += weight
    return 100 * numerator / denominator if denominator else np.nan


def load_rows():
    with gzip.open(DATA / "known_target_rows.jsonl.gz", "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def key(row):
    return row["clip_id"], row["target_speaker"], row["condition"]


def paired_samples(reference, candidate, metric):
    by_speaker = defaultdict(list)
    for row_key in sorted(reference):
        old, new = reference[row_key], candidate[row_key]
        if old[metric] is not None and new[metric] is not None:
            by_speaker[old["source_speaker"]].append(new[metric] - old[metric])
    return np.array([np.mean(by_speaker[speaker]) for speaker in sorted(by_speaker)])


def interval(means):
    rng = np.random.default_rng(42)
    draws = rng.choice(means, size=(10_000, len(means)), replace=True)
    lo, hi = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    return {"mean": float(means.mean()), "lo": float(lo), "hi": float(hi), "speakers": len(means)}


def analyze(rows):
    by_model = {model: {} for model in MODELS}
    max_score_error = 0.0
    for row in rows:
        model_rows = by_model[row["model"]]
        row_key = key(row)
        if row_key in model_rows:
            raise ValueError(f"Duplicate row for {row['model']}: {row_key}")
        model_rows[row_key] = row
        max_score_error = max(max_score_error, abs(score(row) - row["vc_score"]))

    if max_score_error > 0.001:
        raise ValueError(f"Stored scores disagree beyond rounding: {max_score_error}")
    v1, v2, stream = by_model.values()
    if not (v1.keys() == v2.keys() == stream.keys()):
        raise ValueError("Each system must have the same clip, target and condition keys.")
    for row_key in v1:
        for field in ("source_speaker", "corpus"):
            if len({model[row_key][field] for model in by_model.values()}) != 1:
                raise ValueError(f"Inconsistent {field} for {row_key}")

    def mean(rows, metric):
        return float(np.mean([row[metric] for row in rows if row[metric] is not None]))

    def grouped_score(field):
        return {
            group: {
                model: mean([row for row in records.values() if row[field] == group], "vc_score")
                for model, records in by_model.items()
            }
            for group in sorted({row[field] for row in v1.values()})
        }

    def rescored(records, weights=None, *, clip=True):
        return {k: dict(row, vc_score=score(row, weights, clip=clip)) for k, row in records.items()}

    equal_weights = dict.fromkeys(COMPONENTS, 1.0)
    alternatives = {
        "equal_component_weights": (equal_weights, True),
        "original_weights_without_clipping": (None, False),
        "without_contentvec": ({metric: (0.0 if metric == "contentvec_sim" else spec[2])
                                for metric, spec in COMPONENTS.items()}, True),
    }

    def condition_records(records, condition):
        return {k[:2]: row for k, row in records.items() if row["condition"] == condition}

    clean = condition_records(v2, "clean")
    reverb = condition_records(v2, "reverb_room")
    if clean.keys() != reverb.keys():
        raise ValueError("Reverberation and clean rows must use the same clip and target pairs.")

    score_deltas = paired_samples(v1, v2, "vc_score")
    target_deltas = {}
    for target in sorted({row["target_speaker"] for row in v1.values()}):
        baseline = {k: row for k, row in v1.items() if row["target_speaker"] == target}
        target_deltas[target] = {
            metric: interval(paired_samples(baseline, v2, metric)) for metric in ("vc_score", "sv_shift")
        }

    return {
        "max_saved_score_error": max_score_error,
        "rows_per_model": {model: len(records) for model, records in by_model.items()},
        "missing_values": {
            model: dict(Counter(metric for row in records.values() for metric in METRICS if row[metric] is None))
            for model, records in by_model.items()
        },
        "row_means": {
            model: {metric: mean(records.values(), metric) for metric in METRICS}
            for model, records in by_model.items()
        },
        "paired": {
            name: {metric: interval(paired_samples(old, new, metric)) for metric in METRICS}
            for name, old, new in (("v2_minus_v1", v1, v2), ("stream_minus_v2", v2, stream))
        },
        "by_target": grouped_score("target_speaker"),
        "v2_minus_v1_paired_by_target": target_deltas,
        "v2_minus_v1_source_speaker_score_distribution": {
            "quartiles": np.percentile(score_deltas, [25, 50, 75]).tolist(),
            "increased": int((score_deltas > 0).sum()),
            "decreased": int((score_deltas < 0).sum()),
        },
        "by_condition": grouped_score("condition"),
        "v2_paired_reverb_minus_clean": {
            metric: interval(paired_samples(clean, reverb, metric))
            for metric in (*COMPONENTS, "sv_shift", "vc_score")
        },
        "v2_minus_v1_composite_sensitivity": {
            name: interval(paired_samples(rescored(v1, weights, clip=clip),
                                          rescored(v2, weights, clip=clip), "vc_score"))
            for name, (weights, clip) in alternatives.items()
        },
        "by_subset": grouped_score("corpus"),
    }


class ScoreTest(unittest.TestCase):
    def test_hand_calculated_rows(self):
        row = dict(contentvec_sim=0.825, pitch_f1_50c=0.8, rms_corr=0.75, sv_target=0.75)
        # 100 * (0.35 * 0.5 + 0.25 * 0.8 + 0.15 * 0.5 + 0.25 * 0.5)
        self.assertAlmostEqual(score(row), 57.5)
        self.assertAlmostEqual(score(dict(row, sv_target=None)), 60.0)
        self.assertAlmostEqual(score(dict(row, contentvec_sim=0.1, sv_target=0.99)), 52.5)
        self.assertTrue(np.isnan(score({})))

    def test_saved_rows(self):
        report = analyze(load_rows())
        self.assertEqual(list(report["rows_per_model"].values()), [810] * 3)
        self.assertEqual(report["paired"]["v2_minus_v1"]["vc_score"]["speakers"], 22)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Run the score and saved-row tests.")
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=[__file__])
    else:
        print(json.dumps(analyze(load_rows()), indent=2))
