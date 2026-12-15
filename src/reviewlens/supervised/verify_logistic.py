"""Reconcile and compare the frozen 200k logistic baseline and convergence reruns."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from reviewlens.evaluation.rating_metrics import scores
from reviewlens.supervised.development import read_json, require


def verify_run(path):
    run = read_json(path / "metrics.json")
    with (path / "confusion.csv").open(newline="", encoding="utf-8") as source:
        lines = list(csv.reader(source))
    require(
        lines[0] == ["true/predicted", "1", "2", "3", "4", "5"]
        and [line[0] for line in lines[1:]] == list("12345"),
        "Unexpected confusion matrix label order.",
    )
    matrix = np.array([[int(cell) for cell in line[1:]] for line in lines[1:]])
    require(matrix.shape == (5, 5) and np.all(matrix >= 0), "Confusion matrix has invalid values.")
    calculated = scores(matrix)
    stored = run["validation"]
    for key in (
        "reviews",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "ordinal_mae",
        "adjacent_errors",
        "larger_errors",
        "truth_distribution",
        "confusion_matrix_true_rows_predicted_columns",
    ):
        require(calculated[key] == stored[key], f"Baseline metric mismatch: {key}")
    return run, calculated


def gate(original, reruns, development, output):
    original_run, _ = verify_run(original)
    gate_record = read_json(development / "gate.json")
    results = []
    for path in (original, *reruns):
        run, validation = verify_run(path)
        require(
            run["training_rows"] == original_run["training_rows"] == 200_000
            and validation["reviews"] == gate_record["counts"]["validation_rows"]
            and validation["truth_distribution"] == gate_record["ratings"]["validation"],
            "Training or validation population mismatch.",
        )
        for key in ("split_lock_sha256", "selector_sha256", "gate_sha256", "training_ratings"):
            require(run[key] == original_run[key], f"Baseline provenance mismatch: {key}")
        require(
            {k: v for k, v in run["configuration"].items() if k != "max_iter"}
            == {k: v for k, v in original_run["configuration"].items() if k != "max_iter"},
            "Baseline settings changed beyond max_iter.",
        )
        results.append(
            {
                "path": str(path),
                "max_iter": run["configuration"]["max_iter"],
                "iterations": run["solver_iterations"],
                "warnings": run["warnings"],
                "converged": not any(
                    w["category"] == "ConvergenceWarning" for w in run["warnings"]
                ),
                "validation": validation,
                "runtime": run["runtime"],
            }
        )
    require(any(result["max_iter"] == 500 for result in results), "Missing 500-iteration rerun.")
    require(
        any(result["max_iter"] >= 500 and result["converged"] for result in results),
        "No convergence rerun converged.",
    )
    record = {
        "status": "passed",
        "runs": results,
        "strongest_by_validation_macro_f1": max(results, key=lambda r: r["validation"]["macro_f1"])[
            "path"
        ],
    }
    with output.open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2)
        out.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("runs/phase3a/200000"))
    parser.add_argument("--reruns", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--development", type=Path, default=Path("data/interim/phase3a-development")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gate(args.original, args.reruns, args.development, args.output)


if __name__ == "__main__":
    main()
