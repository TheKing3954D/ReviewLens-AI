"""Analyse genuine, counterbalanced study responses after authorised collection."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .phase5 import SEED, read, require, sha256_file, write
from .study import STUDY

CONDITIONS = ("control", "shap", "lime")
CONTRASTS = (("shap", "control"), ("lime", "control"), ("shap", "lime"))
PRIMARY = ("triage_accuracy", "understanding_accuracy")


def checked(path, root):
    manifest = root / "manifest.json"
    metadata = read(manifest)
    require(
        all(sha256_file(root / name) == expected for name, expected in metadata["files"].items()),
        "Study source fingerprint differs",
    )
    evidence = read(path)
    require(
        evidence.get("source") == "genuine" and evidence["study_sha256"] == sha256_file(manifest),
        "Analysis requires the matching genuine-only export",
    )
    hidden = read(root / "ground-truth.json")
    blocks = read(root / "blocks.json")
    require(set(hidden) == {r for group in blocks for r in group}, "Invalid study ground truth")
    people = defaultdict(list)
    for row in evidence["rows"]:
        require(row.get("source") == "genuine", "Mixed response provenance")
        require(
            row["review_id"] in hidden
            and row["condition"] in CONDITIONS
            and type(row["index"]) is int
            and 0 <= row["index"] < 30
            and type(row["triage"]) is int
            and row["triage"] in (0, 1)
            and type(row["understanding"]) is int
            and 1 <= row["understanding"] <= 5
            and type(row["confidence"]) is int
            and 0 <= row["confidence"] <= 100
            and np.isfinite(row["seconds"])
            and row["seconds"] >= 0,
            "Bad response value",
        )
        people[row["code"]].append(row)
    full = []
    for code, records in people.items():
        ordered = sorted(records, key=lambda r: r["index"])
        require(
            [r["index"] for r in ordered] == list(range(len(ordered)))
            and len(set(r["review_id"] for r in ordered)) == len(ordered),
            "Repeated or missing trial",
        )
        if len(ordered) != 30:
            continue
        require({r["review_id"] for r in ordered} == set(hidden), "Different complete review set")
        order = []
        for block in range(3):
            part = ordered[10 * block : 10 * (block + 1)]
            order.append(part[0]["condition"])
            require(
                all(r["condition"] == order[-1] for r in part)
                and any({r["review_id"] for r in part} == set(block) for block in blocks),
                "Assignment protocol mismatch",
            )
        require(len(set(order)) == 3, "Repeated block condition")
        full.extend({**r, **hidden[r["review_id"]]} for r in ordered)
    return full, len(people) - len({r["code"] for r in full})


def scores(rows, threshold=2):
    def ratio(a, b):
        return a / b if b else None

    actual = np.asarray([r["error"] >= threshold for r in rows], bool)
    decision = np.asarray([r["triage"] for r in rows], bool)
    conf = np.asarray([r["confidence"] for r in rows], float) / 100
    truth = decision == actual
    positive = np.where(decision, conf, 1 - conf)
    tp, fp, fn, tn = [
        int(x.sum())
        for x in (actual & decision, ~actual & decision, actual & ~decision, ~actual & ~decision)
    ]
    useful = [r["usefulness"] for r in rows if r["usefulness"] is not None]
    durations = [r["seconds"] for r in rows]
    reliability = []
    for i in range(5):
        mask = (conf >= i / 5) & ((conf < (i + 1) / 5) if i < 4 else (conf <= 1))
        if mask.any():
            reliability.append(
                {
                    "n": int(mask.sum()),
                    "mean_confidence": float(conf[mask].mean()),
                    "observed_correct": float(truth[mask].mean()),
                }
            )
    return {
        "decisions": len(rows),
        "triage_accuracy": float(truth.mean()),
        "understanding_accuracy": float(
            np.mean([r["understanding"] == r["understanding_rating"] for r in rows])
        ),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
        "false_negative_rate": ratio(fn, tp + fn),
        "severe_error_detection": ratio(tp, tp + fn) if threshold == 2 else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "median_seconds": float(np.median(durations)),
        "mean_seconds": float(np.mean(durations)),
        "mean_confidence": float(conf.mean() * 100),
        "usefulness": float(np.mean(useful)) if useful else None,
        "triage_brier": float(np.square(positive - actual).mean()),
        "reliability": reliability,
    }


def analyse(rows, incomplete, reps=4000):
    require(rows, "No completed genuine participants")
    participants = sorted({r["code"] for r in rows})
    reviews = sorted({r["review_id"] for r in rows})
    pi = {x: i for i, x in enumerate(participants)}
    ri = {x: i for i, x in enumerate(reviews)}
    p = np.asarray([pi[r["code"]] for r in rows])
    q = np.asarray([ri[r["review_id"]] for r in rows])
    outcomes = np.array(
        [
            [r["triage"] == (r["error"] >= 2) for r in rows],
            [r["understanding"] == r["understanding_rating"] for r in rows],
        ],
        float,
    )
    conditions = np.asarray([CONDITIONS.index(r["condition"]) for r in rows])
    summary = {c: scores([r for r in rows if r["condition"] == c]) for c in CONDITIONS}
    secondary = {
        str(t): {c: scores([r for r in rows if r["condition"] == c], t) for c in CONDITIONS}
        for t in (1, 3)
    }
    slots = {
        tuple(
            next(r["condition"] for r in rows if r["code"] == person and r["index"] == i)
            for i in (0, 10, 20)
        )
        for person in participants
    }
    infer = len(participants) >= 36 and len(slots) == 6
    diffs = []
    if infer:
        rng = np.random.default_rng(SEED)
        separate = []
        for _ in range(reps):
            pw = rng.multinomial(len(participants), np.ones(len(participants)) / len(participants))
            qw = rng.multinomial(len(reviews), np.ones(len(reviews)) / len(reviews))
            weights = pw[p] * qw[q]
            means = []
            for i in range(3):
                m = conditions == i
                if not weights[m].sum():
                    break
                means.append(np.average(outcomes[:, m], axis=1, weights=weights[m]))
            if len(means) == 3:
                separate.append(np.asarray(means))
        distribution = np.asarray(separate)
    for j, key in enumerate(PRIMARY):
        for a, b in CONTRASTS:
            av, bv = summary[a][key], summary[b][key]
            ci = None
            if infer:
                delta = (
                    distribution[:, CONDITIONS.index(a), j]
                    - distribution[:, CONDITIONS.index(b), j]
                )
                ci = np.quantile(delta, [0.05 / 12, 1 - 0.05 / 12]).tolist()
            diffs.append(
                {
                    "outcome": key,
                    "contrast": a + "-" + b,
                    "absolute_difference": av - bv,
                    "relative_difference": (av - bv) / bv if bv else None,
                    "simultaneous_interval": ci,
                }
            )
    additional = []
    for metric in (
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "false_negative_rate",
        "median_seconds",
        "mean_confidence",
        "triage_brier",
        "usefulness",
    ):
        for a, b in CONTRASTS:
            x, y = summary[a][metric], summary[b][metric]
            if x is not None and y is not None:
                additional.append(
                    {
                        "metric": metric,
                        "contrast": a + "-" + b,
                        "absolute_difference": x - y,
                        "relative_difference": (x - y) / y if y else None,
                    }
                )
    return {
        "source": "genuine",
        "participants_complete": len(participants),
        "participants_incomplete": incomplete,
        "reviews": len(reviews),
        "condition": summary,
        "secondary_thresholds": secondary,
        "primary_contrasts": diffs,
        "other_descriptive_contrasts": additional,
        "inferential_intervals": infer,
        "method": "Crossed participant × review bootstrap; Bonferroni simultaneous 95% family for six primary contrasts",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Preserve previous analysis")
    items, incomplete = checked(args.input, STUDY)
    write(args.output, analyse(items, incomplete))


if __name__ == "__main__":
    main()
