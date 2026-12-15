"""Run the frozen authored demonstration and preserve every outcome."""

import argparse
import collections
import csv
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq

from reviewlens.explain.explorer import Explorer
from reviewlens.explain.phase5 import DATA, read, require, sha256_file, verify_models, write

OUT = Path("reports/results/task13b")
WORK = Path("artifacts/task13b")


def table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        out.writeheader()
        out.writerows(rows)


def run(device):
    started = perf_counter()
    path = OUT / "unseen-review-cohort.json"
    pin = sha256_file(path)
    require(pin == path.with_suffix(".sha256").read_text().split()[0], "Cohort changed")
    cohort = read(path)
    rows = cohort["reviews"]
    require(
        len(rows) == 30
        and set(collections.Counter(r["scenario"] for r in rows).values()) == {5}
        and len({r["id"] for r in rows}) == 30,
        "Invalid authored cohort",
    )
    models = verify_models()
    texts = {r["text"] for r in rows} | {r["modified"] for r in cohort["edits"]}
    overlap = set()
    count = 0
    for batch in pq.ParquetFile(DATA / "train.parquet").iter_batches(columns=["text"]):
        count += batch.num_rows
        overlap.update(texts.intersection(batch["text"].to_pylist()))
    require(count == 200000 and not overlap, "Authored text matched a training input")
    engine = Explorer(device)
    out = []
    predictions = []
    edits = []
    deletion = []
    for row in rows:
        for model in ("lr", "bert"):
            target = WORK / f"{row['id']}-{model}.json"
            key = {
                "cohort": pin,
                "device": device,
                "model": model,
                "service_sha256": sha256_file(Path("src/reviewlens/explain/explorer.py")),
            }
            if target.exists():
                checkpoint = read(target)
                require(checkpoint["key"] == key, "Case checkpoint provenance differs")
                result = checkpoint["result"]
            else:
                try:
                    result = engine.analyse(row["text"], model, diagnostics=True)
                except (ValueError, RuntimeError) as exc:
                    result = {"model": model, "error": str(exc), "methods": {}}
                write(target, {"key": key, "result": result})
            out.append({"id": row["id"], "scenario": row["scenario"], **result})
            if "error" in result:
                predictions.append(
                    {
                        "id": row["id"],
                        "scenario": row["scenario"],
                        "model": model,
                        "status": result["error"],
                    }
                )
                continue
            predictions.append(
                {
                    "id": row["id"],
                    "scenario": row["scenario"],
                    "model": model,
                    "status": "ok",
                    "rating": result["rating"],
                    "probability": result["predicted_probability"],
                    "inference_seconds": result["inference_seconds"],
                    **{f"p{i}": p for i, p in enumerate(result["probabilities"], 1)},
                }
            )
            for method, detail in result["methods"].items():
                f = detail["faithfulness"][1]
                deletion.append(
                    {
                        "id": row["id"],
                        "scenario": row["scenario"],
                        "model": model,
                        "method": method,
                        "comparison": "deletion",
                        **f,
                        "targeted_minus_random": f["deletion"] - f["random_deletion"],
                    }
                )
    for edit in cohort["edits"]:
        for as_saved in out:
            if as_saved["id"] != edit["id"] or "error" in as_saved:
                continue
            name = as_saved["model"]
            q = engine.analyse(edit["modified"], name, methods=())
            difference = q["rating"] - as_saved["rating"]
            diff_expected = sum(
                i * (b - a)
                for i, (a, b) in enumerate(
                    zip(as_saved["probabilities"], q["probabilities"], strict=True), 1
                )
            )
            edits.append(
                {
                    "id": edit["id"],
                    "model": name,
                    "type": edit["type"],
                    "comparison": "semantic_edit",
                    "expected_direction": edit["direction"],
                    "original_rating": as_saved["rating"],
                    "modified_rating": q["rating"],
                    "rating_change": difference,
                    "direction_met": difference * edit["direction"] > 0,
                    "expected_rating_change": diff_expected,
                    "original_class_probability_change": q["probabilities"][as_saved["rating"] - 1]
                    - as_saved["predicted_probability"],
                    **{f"original_p{i}": p for i, p in enumerate(as_saved["probabilities"], 1)},
                    **{f"modified_p{i}": p for i, p in enumerate(q["probabilities"], 1)},
                }
            )
    episodes = sum(len(r["methods"]) for r in out)
    write(OUT / "unseen-review-explanations.json", out)
    table("unseen-review-predictions.csv", predictions)
    table("behavioural-validation.csv", deletion + edits)
    write(
        OUT / "run-summary.json",
        {
            "device": device,
            "cohort_sha256": pin,
            "frozen_sha256": models,
            "training_exact_rows_checked": count,
            "training_exact_matches": len(overlap),
            "predictions": sum(r["status"] == "ok" for r in predictions),
            "explanations": episodes,
            "semantic_edits": len(edits),
            "seconds": perf_counter() - started,
        },
    )
    require(episodes == 120 and len(edits) == 12, "One or more case explanations failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    run(p.parse_args().device)
