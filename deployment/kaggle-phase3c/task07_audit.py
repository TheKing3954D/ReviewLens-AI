"""Reconcile frozen validation predictions and compare development models."""

import csv
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from kaggle_runner import parquet_batches, training_complete, verified_predictions
from rating_metrics import confusion, scores
from recovery import atomic_json, require, sha
from reviewlens.supervised.distilbert_evaluate import paired_intervals
from reviewlens.supervised.distilbert_pilot import data
from task07_restore import PAYLOAD
from verify_download import metrics_match
from reviewlens.supervised.verify_logistic import verify_run

REPORT = Path("reports/results/task07")
RESTORED = Path("artifacts/phase3c/restored")
DATA = Path("data/interim/phase3c-kaggle-private")
N = 708_045


def read(path):
    return json.loads(path.read_text())


def full_metrics(matrix):
    result = scores(matrix)
    distances = np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
    counts = [int(matrix[distances == d].sum()) for d in range(5)]
    normal = np.divide(
        matrix,
        matrix.sum(axis=1, keepdims=True),
        out=np.zeros((5, 5)),
        where=matrix.sum(axis=1, keepdims=True) != 0,
    )
    return {
        **result,
        "macro_precision": float(
            np.mean([row["precision"] for row in result["per_class"].values()])
        ),
        "macro_recall": float(np.mean([row["recall"] for row in result["per_class"].values()])),
        "exact_match_accuracy": counts[0] / sum(counts),
        "within_one_star_accuracy": sum(counts[:2]) / sum(counts),
        "rating_error_distance_counts": counts,
        "row_normalised_confusion": normal.tolist(),
    }


def observe_ids(keys, seen, digest):
    for key in keys:
        require(
            isinstance(key, str) and key and key not in seen,
            "Invalid or duplicate validation review ID.",
        )
        seen.add(key)
        digest.update(key.encode() + b"\0")


def require_coverage(seen, expected_count, observed_digest, expected_digest):
    require(
        len(seen) == expected_count and observed_digest == expected_digest,
        "Missing, unexpected or misordered validation IDs.",
    )


def restored_batches():
    payload = read(DATA / "manifest.json")
    record = read(RESTORED / "comparison.json")
    identifier = read(RESTORED / "identity.json")
    expected_identity = {
        "training_sha256": sha(RESTORED / "training.json"),
        "validation_sha256": payload["files"]["validation.parquet"]["sha256"],
    }
    folder = RESTORED / "predictions"
    require(
        sha(DATA / "manifest.json") == PAYLOAD
        and identifier["manifest_sha256"] == PAYLOAD
        and record["identity"] == identifier
        and record["test_accessed"] is False
        and record["validation_identity"] == read(folder / "identity.json") == expected_identity,
        "Restored predictions have inconsistent provenance.",
    )
    best = read(Path("models/distilbert-200k/best.json"))
    require(
        best == training_complete(RESTORED / "training.json", identifier)["selected"],
        "Best checkpoint provenance drift.",
    )
    names = {"identity.json"}
    for i, batch in enumerate(parquet_batches(DATA / "validation.parquet")):
        shard = folder / f"{i:05d}.parquet"
        proof = shard.with_suffix(".json")
        names.update((shard.name, proof.name))
        yield batch, verified_predictions(shard, proof, batch)
    require({p.name for p in folder.iterdir()} == names, "Unexpected prediction files.")


def audit():
    require(not (REPORT / "validation-metrics.json").exists(), "Preserve prior audit.")
    require(
        read(REPORT / "inventory.json")["gate_b"] == "passed"
        and read(REPORT / "inference-cpu.json")["status"] == "passed",
        "Restoration and CPU inference gates required.",
    )
    start = time.perf_counter()
    record = read(RESTORED / "comparison.json")
    payload = read(DATA / "manifest.json")
    main = np.zeros((5, 5), dtype=np.int64)
    ref = main.copy()
    seen = set()
    digest = hashlib.sha256()
    for _, pred in restored_batches():
        observe_ids(pred["review_id"], seen, digest)
        main += confusion(pred["stars"], pred["distilbert"])
        ref += confusion(pred["stars"], pred["logistic"])
    require_coverage(seen, N, digest.hexdigest(), payload["validation_ids_sha256"])
    require(
        digest.hexdigest() == record["review_ids_sha256"]
        and record["reviews"] == N
        and metrics_match(scores(main), record["distilbert"])
        and metrics_match(scores(ref), record["logistic"])
        and metrics_match(scores(ref), payload["logistic"])
        and round(scores(main)["macro_f1"], 5) == 0.66131,
        "Saved metrics do not corroborate predictions.",
    )
    with (RESTORED / "confusion.csv").open() as f:
        table = list(csv.reader(f))
    require(
        table[0] == ["true/predicted", "1", "2", "3", "4", "5"]
        and [x[0] for x in table[1:]] == list("12345")
        and [list(map(int, x[1:])) for x in table[1:]] == main.tolist(),
        "CSV does not reconcile.",
    )
    print(
        "Gate D passed: all validation IDs, labels, reference predictions and aggregate metrics reconcile.",
        flush=True,
    )
    del seen
    compare(start, main, ref)


def compare(start, main, ref):
    dev = data()
    baselines = {}
    for size in (10000, 25000, 50000, 100000, 200000):
        baselines[f"Logistic Regression {size // 1000}k"] = verify_run(
            Path(f"runs/phase3a/{size}")
        )[0]
    baselines["Logistic Regression 200k converged"] = verify_run(
        Path("runs/phase3b/logistic-200000-500")
    )[0]
    for record in baselines.values():
        require(
            record["selector_sha256"]["validation"] == dev.gate["selector_sha256"]["validation"]
            and record["split_lock_sha256"] == dev.gate["split_lock_sha256"],
            "Historical baseline lock mismatch.",
        )
    prior = read(Path("runs/phase3b/validation/comparison.json"))
    require(
        prior["validation_rows"] == N
        and prior["split_lock_sha256"] == dev.gate["split_lock_sha256"]
        and prior["first_to_last_review_ids_sha256"]
        == read(DATA / "manifest.json")["validation_ids_sha256"],
        "Historical 10k transformer provenance mismatch.",
    )
    order = [
        "DistilBERT 200k",
        "Logistic Regression 200k",
        "Logistic Regression 200k converged",
        "Logistic Regression 10k",
    ]
    volumes = dev.validation_volumes()
    business = {b: i for i, b in enumerate(sorted(volumes))}
    by_business = np.zeros((len(business), 4, 5, 5), dtype=np.int64)
    models = []
    for path, label in [
        (Path("runs/phase3b/logistic-200000-500"), order[2]),
        (Path("runs/phase3a/10000"), order[3]),
    ]:
        file = path / "pipeline.joblib"
        require(sha(file) == baselines[label]["pipeline_sha256"], "Reference weights changed.")
        models.append(joblib.load(file))
    print(
        "Replaying only the two saved logistic comparators for paired business analysis.",
        flush=True,
    )
    with threadpool_limits(limits=2):
        for (batch, pred), (keys, cache) in zip(
            restored_batches(), dev.aligned_validation(2048), strict=True
        ):
            rating, text, ids = (cache.column(i).to_pylist() for i in (1, 0, 2))
            require(
                keys == pred["review_id"] and rating == pred["stars"] and text == batch["text"],
                "Comparison business-metadata join drift.",
            )
            business_index = [business[k] for k in ids]
            truth = np.asarray(rating) - 1
            outputs = [pred["distilbert"], pred["logistic"], *(fit.predict(text) for fit in models)]
            for i, values in enumerate(outputs):
                np.add.at(by_business, (business_index, i, truth, np.asarray(values) - 1), 1)
    totals = by_business.sum(axis=0)
    require(
        np.array_equal(totals[0], main) and np.array_equal(totals[1], ref), "Paired matrix drift."
    )
    for i, name in enumerate(order[1:], 1):
        require(
            totals[i].tolist()
            == baselines[name]["validation"]["confusion_matrix_true_rows_predicted_columns"],
            "Logistic paired replay diverges from saved metrics.",
        )
    bootstrap = dict(zip(order[1:], paired_intervals(by_business, 742, 300), strict=True))
    bootstrap["DistilBERT 10k"] = {
        "status": "unavailable",
        "reason": "Saved 10k transformer comparison contains aggregates only. No 10k per-review predictions or paired business matrices are available.",
    }
    tables = {
        name: full_metrics(
            np.array(r["validation"]["confusion_matrix_true_rows_predicted_columns"])
        )
        for name, r in baselines.items()
    }
    tables["DistilBERT 10k"] = full_metrics(
        np.array(prior["distilbert"]["confusion_matrix_true_rows_predicted_columns"])
    )
    tables[order[0]] = full_metrics(main)
    for name, r in baselines.items():
        require(
            metrics_match(tables[name]["macro_f1"], r["validation"]["macro_f1"]),
            "Historical metric reconciliation failed.",
        )
    require(
        metrics_match(tables["DistilBERT 10k"]["macro_f1"], prior["distilbert"]["macro_f1"]),
        "10k transformer macro-F1 mismatch.",
    )
    atomic_json(REPORT / "bootstrap.json", bootstrap)
    summary = []
    for name, m in tables.items():
        delta = tables[order[0]]["macro_f1"] - m["macro_f1"]
        summary.append(
            {
                "model": name,
                **{
                    k: m[k]
                    for k in (
                        "accuracy",
                        "macro_f1",
                        "weighted_f1",
                        "ordinal_mae",
                        "within_one_star_accuracy",
                    )
                },
                "distilbert_200k_macro_f1_gain_pp": 100 * delta,
                "relative_macro_f1_gain_percent": 100 * delta / m["macro_f1"],
            }
        )
    write_csv("comparison.csv", summary)
    write_csv(
        "per-class.csv",
        [
            {"model": key, "stars": star, **m}
            for key, r in tables.items()
            for star, m in r["per_class"].items()
        ],
    )
    write_csv(
        "error-distance.csv",
        [
            {"model": k, "absolute_error_stars": i, "reviews": n}
            for k, v in tables.items()
            for i, n in enumerate(v["rating_error_distance_counts"])
        ],
    )
    for name, field in [
        ("confusion-raw.csv", "confusion_matrix_true_rows_predicted_columns"),
        ("confusion-row-normalised.csv", "row_normalised_confusion"),
    ]:
        write_csv(
            name,
            [
                {"true_stars": i, **dict(zip(map(str, range(1, 6)), row, strict=True))}
                for i, row in enumerate(tables[order[0]][field], 1)
            ],
        )
    atomic_json(
        REPORT / "validation-metrics.json",
        {
            "gate_d": "passed",
            "gate_e": "passed_with_optional_10k_pair_unavailable",
            "payload_sha256": PAYLOAD,
            "validation_ids_sha256": prior["first_to_last_review_ids_sha256"],
            "businesses": len(business),
            "models": tables,
            "comparison": summary,
            "audit_seconds": time.perf_counter() - start,
        },
    )
    print("Gate E matched comparisons and bootstrap verified.")


def write_csv(name, records):
    with (REPORT / name).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    audit()
