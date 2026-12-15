"""Summarise completed baseline runs without exposing private validation text."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from reviewlens.evaluation.rating_metrics import scores
from reviewlens.supervised.development import read_json

CUE_PATTERNS = {
    "food": r"\b(?:food|meal|dish|pizza|burger|fries|chicken|sandwich)\b",
    "service": r"\b(?:server|servers|staff|waiter|waitress|service|manager)\b",
    "waiting": r"\b(?:wait|waited|waiting|minutes|slow)\b",
    "price": r"\b(?:price|prices|overpriced|expensive|cheap|value)\b",
    "negation": r"\b(?:no|not|never)\b|n['’]t\b",
}


def combine_volume(bands):
    result = {label: bands[label] for label in ("1–19", "20–49", "50–99")}
    upper = [bands[key] for key in ("100–199", "200+")]
    matrix = sum(np.array(band["confusion_matrix_true_rows_predicted_columns"]) for band in upper)
    result["100+"] = {**scores(matrix), "businesses": sum(band["businesses"] for band in upper)}
    return result


def sample_patterns(examples):
    result = {}
    for category, rows in examples.items():
        counts = {
            name: sum(bool(re.search(pattern, row["text"], re.I)) for row in rows)
            for name, pattern in CUE_PATTERNS.items()
        }
        result[category] = {
            "cases": len(rows),
            "cue_presence": counts,
            "adjacent_errors": sum(abs(row["true"] - row["predicted"]) == 1 for row in rows),
            "food_and_service_cues": sum(
                all(
                    re.search(CUE_PATTERNS[name], row["text"], re.I) for name in ("food", "service")
                )
                for row in rows
            ),
        }
    return result


def compare(root):
    completed = [
        (path, read_json(path / "metrics.json"))
        for path in root.iterdir()
        if path.is_dir() and (path / "metrics.json").is_file()
    ]
    if not completed:
        raise ValueError("No completed runs found.")
    completed.sort(key=lambda item: item[1]["training_rows"])
    first = completed[0][1]
    entries = []
    previous = None
    for path, run in completed:
        if any(
            run[key] != first[key]
            for key in ("configuration_sha256", "gate_sha256", "split_lock_sha256")
        ):
            raise ValueError("Cohorts do not share configuration and data provenance.")
        validation = run["validation"]
        if validation["truth_distribution"] != first["validation"]["truth_distribution"]:
            raise ValueError("Validation populations differ.")
        macro_f1 = validation["macro_f1"]
        entries.append(
            {
                **{
                    key: run[key]
                    for key in (
                        "training_rows",
                        "training_ratings",
                        "vocabulary_size",
                        "solver_iterations",
                        "runtime",
                        "warnings",
                    )
                },
                "macro_f1_change_from_previous": None if previous is None else macro_f1 - previous,
                "validation": {
                    **validation,
                    "business_volume_bands": combine_volume(validation["business_volume_bands"]),
                },
                "model_directory": path.name,
            }
        )
        previous = macro_f1
    best_path, best = max(completed, key=lambda item: item[1]["validation"]["macro_f1"])
    return {
        "selection_metric": "validation_macro_f1",
        "selected_training_rows": best["training_rows"],
        "cohorts": entries,
        "split_lock_sha256": first["split_lock_sha256"],
        "gate_sha256": first["gate_sha256"],
        "configuration_sha256": first["configuration_sha256"],
        "selector_sha256": first["selector_sha256"],
        "environment": first["environment"],
        "best_error_sample_descriptive_cues": sample_patterns(
            read_json(best_path / "private_error_examples.json")
        ),
        "volume_reporting": "Combined the two upper diagnostic bands because the 200+ band has insufficient businesses.",
        "test_accessed": False,
        "scope": "development-stage validation selection",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = compare(args.runs)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
