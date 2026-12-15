"""Score explicit half-open spans on completed human annotations."""

from collections import Counter
from fractions import Fraction


def scores(tp, fp, fn):
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def partial_matches(predicted, gold):
    if not predicted or not gold:
        return set()
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    weights = np.zeros((len(predicted), len(gold)), dtype=np.float64)
    bonus = min(weights.shape) + 1
    for i, (a, b) in enumerate(predicted):
        for j, (c, d) in enumerate(gold):
            overlap = max(0, min(b, d) - max(a, c))
            union = b - a + d - c - overlap
            if union and Fraction(overlap, union) >= Fraction(1, 2):
                weights[i, j] = bonus + overlap / union
    left, right = linear_sum_assignment(weights, maximize=True)
    return {(int(i), int(j)) for i, j in zip(left, right, strict=True) if weights[i, j]}


def span_scores(items, elapsed_seconds=None):
    """Score an iterator of (review ID, gold offsets, predicted offsets, invalid kinds)."""
    totals = Counter()
    invalid = Counter()
    details = []
    macro = 0.0
    for review, gold, predicted, kinds in items:
        gold, predicted, kinds = sorted(set(gold)), sorted(predicted), list(kinds)
        unique = sorted(set(predicted))
        duplicates = len(predicted) - len(unique)
        invalid.update(kinds)
        invalid["duplicate_span"] += duplicates
        penalty = duplicates + len(kinds)
        gold_set, found_set = set(gold), set(unique)
        exact = len(gold_set & found_set)
        partial = len(partial_matches(unique, gold))
        fp, fn = len(unique) - exact + penalty, len(gold) - exact
        macro += scores(exact, fp, fn)["f1"] if exact + fp + fn else 1.0
        totals.update(
            {
                "reviews": 1,
                "gold_positive_reviews": bool(gold),
                "with_aligned_prediction": bool(unique),
                "gold_positive_with_prediction": bool(unique and gold),
                "exact_tp": exact,
                "exact_fp": fp,
                "exact_fn": fn,
                "partial_tp": partial,
                "partial_fp": len(unique) - partial + penalty,
                "partial_fn": len(gold) - partial,
            }
        )
        if fp or fn:
            details.append(
                {
                    "review_id": review,
                    "false_positive_spans": sorted(found_set - gold_set),
                    "false_negative_spans": sorted(gold_set - found_set),
                    "invalid_predictions": dict(Counter(kinds)),
                    "duplicate_spans": duplicates,
                }
            )
    n = totals["reviews"]
    return {
        "counts": dict(totals),
        "exact": scores(*(totals[f"exact_{key}"] for key in ("tp", "fp", "fn"))),
        "partial": scores(*(totals[f"partial_{key}"] for key in ("tp", "fp", "fn"))),
        "review_macro_f1": macro / n if n else None,
        "coverage": totals["with_aligned_prediction"] / n if n else None,
        "gold_positive_coverage": (
            totals["gold_positive_with_prediction"] / totals["gold_positive_reviews"]
            if totals["gold_positive_reviews"]
            else None
        ),
        "invalid": {key: count for key, count in invalid.items() if count},
        "reviews_per_second": n / elapsed_seconds
        if elapsed_seconds and elapsed_seconds > 0
        else None,
        "error_details": details,
    }


def evaluate(
    cohort, manifest, subset, annotations, predictions, *, freeze=None, freeze_sha256=None
):
    """Join complete human and prediction bundles against the immutable subset.

    Input bundles contain subset, manifest_sha256 and records. Prediction bundles
    also contain a config_sha256. Independent evaluation requires a preregistration
    document pinned by the caller before reading either evaluation bundle.
    """
    import json

    from .annotation import validate
    from .cohort import open_subset, require, sha256_file

    require(subset in {"calibration", "development", "evaluation"}, "Unknown annotation subset")
    if subset == "evaluation":
        require(
            freeze is not None and freeze_sha256 and sha256_file(freeze) == freeze_sha256,
            "Independent evaluation requires a pinned freeze record",
        )
        frozen = json.loads(freeze.read_text())
        require(frozen["annotation_manifest_sha256"] == manifest, "Freeze binds another cohort")

    file, count = open_subset(cohort, subset, manifest)
    bundles = [json.loads(path.read_text()) for path in (annotations, predictions)]
    for bundle in bundles:
        require(
            (bundle["manifest_sha256"], bundle["subset"]) == (manifest, subset),
            "Bundle belongs to another subset",
        )
    human, model = bundles
    if subset == "evaluation":
        require(
            model["config_sha256"] in frozen["config_sha256s"], "Extractor configuration not frozen"
        )
    hmap, pmap = ({row["review_id"]: row for row in bundle["records"]} for bundle in bundles)
    require(
        count == len(hmap) == len(pmap) == len(human["records"]) == len(model["records"]),
        "Each review requires one annotation and one prediction",
    )

    def items():
        for batch in file.iter_batches(columns=["review_id", "text", "text_sha256"]):
            for row in batch.to_pylist():
                identity, digest, text = (row[key] for key in ("review_id", "text_sha256", "text"))
                human_row, pred_row = hmap[identity], pmap[identity]
                require(
                    digest == human_row["text_sha256"] == pred_row["text_sha256"],
                    "Text identity changed",
                )
                require(
                    human_row["state"] in {"complete", "none"}, "Human annotation is incomplete"
                )
                gold = validate(text, human_row["spans"], human_row["state"], human_row["note"])
                predicted = [(span["start"], span["end"]) for span in pred_row["spans"]]
                require(
                    all(
                        0 <= a < b <= len(text) and text[a:b] == span["aspect"]
                        for (a, b), span in zip(predicted, pred_row["spans"], strict=True)
                    ),
                    "Prediction span does not match source",
                )
                yield identity, gold, predicted, [event["kind"] for event in pred_row["events"]]

    return span_scores(items(), model.get("inference_seconds"))


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "annotations", "predictions", "output", "freeze"):
        parser.add_argument(f"--{name}", type=Path, required=name != "freeze")
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--subset", choices=["calibration", "development", "evaluation"], required=True
    )
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    result = evaluate(
        args.cohort,
        args.manifest,
        args.subset,
        args.annotations,
        args.predictions,
        freeze=args.freeze,
        freeze_sha256=args.freeze_sha256,
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
