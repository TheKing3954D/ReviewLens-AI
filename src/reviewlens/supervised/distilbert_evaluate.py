"""Score the selected checkpoint and aligned logistic models on locked validation."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from reviewlens.data.prepare_archive import sha256_file
from reviewlens.evaluation.rating_metrics import LENGTH_LABELS, confusion, scores
from reviewlens.supervised.baseline import CONTRAST, NEGATIVE, POSITIVE, Examples
from reviewlens.supervised.development import read_json, require
from reviewlens.supervised.distilbert_pilot import ROOT, checked_memory, data, encode, initialise
from reviewlens.supervised.distilbert_train import predict, verify_gates, write_json

VOLUME = ("1–19", "20–49", "50–99", "100+")


class Slices:
    def __init__(self):
        self.tables = defaultdict(lambda: np.zeros((5, 5), dtype=np.int64))

    def add(self, actual, predicted, index, name, labels):
        for i, label in enumerate(labels):
            subset = index == i
            self.tables[(name, label)] += confusion(actual[subset], predicted[subset])

    def report(self, expected):
        result = defaultdict(dict)
        for (name, label), matrix in self.tables.items():
            result[name][label] = scores(matrix)
        for parts in result.values():
            require(
                np.array_equal(
                    sum(
                        np.array(x["confusion_matrix_true_rows_predicted_columns"])
                        for x in parts.values()
                    ),
                    expected,
                ),
                "Slice count mismatch.",
            )
        return dict(result)


def paired_intervals(business_confusions, seed, replicates=300):
    rng = np.random.default_rng(seed)
    reference = business_confusions[:, 0].sum(axis=0)
    values = np.empty((replicates, business_confusions.shape[1] - 1))
    for i in range(replicates):
        multiplicities = np.bincount(
            rng.integers(0, len(business_confusions), len(business_confusions)),
            minlength=len(business_confusions),
        )
        aggregate = np.einsum("i,imjk->mjk", multiplicities, business_confusions, optimize=False)
        neural = scores(aggregate[0])["macro_f1"]
        values[i] = [neural - scores(x)["macro_f1"] for x in aggregate[1:]]
    return [
        {
            "point_difference": scores(reference)["macro_f1"]
            - scores(model.sum(axis=0))["macro_f1"],
            "percentile_95": np.percentile(values[:, i], [2.5, 97.5]).tolist(),
            "replicates": replicates,
            "unit": "business",
            "seed": seed,
        }
        for i, model in enumerate(business_confusions[:, 1:].transpose(1, 0, 2, 3))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.training, args.output)


def evaluate(training_root, output):
    gates = verify_gates()
    run = read_json(training_root / "training.json")
    require(run["scope"] == "training", "The smoke checkpoint is not a final development model.")
    for letter, digest in run["gate_sha256"].items():
        require(
            sha256_file(ROOT / f"gate-{letter}.json") == digest, "Training gate evidence changed."
        )
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    cfg = run["configuration"]
    initialise(cfg["seed"])
    dev = data()
    require(
        run["split_lock_sha256"] == dev.gate["split_lock_sha256"]
        and run["selector_sha256"] == dev.gate["selector_sha256"],
        "Training and validation provenance differs.",
    )
    checkpoint = training_root / f"epoch-{run['selected_epoch']}"
    require(
        sha256_file(checkpoint / "model.safetensors") == run["checkpoint_sha256"],
        "Selected checkpoint changed.",
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            checkpoint, attn_implementation="sdpa", local_files_only=True
        )
        .half()
        .to("mps")
    )
    references = {
        "best_observed": Path(gates["a"]["strongest_by_validation_macro_f1"]),
        "matched_data": Path(f"runs/phase3a/{run['training_rows']}"),
    }
    logistic = {}
    for name, path in references.items():
        record = read_json(path / "metrics.json")
        require(
            record["split_lock_sha256"] == run["split_lock_sha256"]
            and record["selector_sha256"] == run["selector_sha256"]
            and sha256_file(path / "pipeline.joblib") == record["pipeline_sha256"],
            "Reference model provenance does not match.",
        )
        if name == "matched_data":
            require(
                record["training_ratings"] == run["training_ratings"],
                "Matched cohort ratings differ.",
            )
        logistic[name] = (joblib.load(path / "pipeline.joblib"), record)
    volumes = dev.validation_volumes()
    distinct = {key: i for i, key in enumerate(sorted(volumes))}
    aligned = hashlib.sha256()
    by_business = np.zeros((len(distinct), 3, 5, 5), dtype=np.int64)
    slices = [Slices() for _ in range(3)]
    errors = Examples(cfg["seed"], 12)
    seen = 0
    memory = []
    worker_tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    source = iter(dev.aligned_validation(2048))

    def prepare_next():
        item = next(source, None)
        if item is None:
            return None
        identities, batch = item
        texts, ratings, businesses, words = (column.to_pylist() for column in batch.columns)
        return (
            identities,
            texts,
            ratings,
            businesses,
            words,
            encode(worker_tokenizer, texts),
            [fit.predict(texts) for fit, _ in logistic.values()],
        )

    with threadpool_limits(limits=2), ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(prepare_next)
        while (prepared := pending.result()) is not None:
            pending = worker.submit(prepare_next)
            ids, texts, ratings, businesses, words, tokens, reference_predictions = prepared
            neural = predict(
                model, tokenizer, tokens, run["maximum_tokens"], run["inference_batch"]
            )
            predictions = [neural, *reference_predictions]
            actual = np.array(ratings, dtype=int)
            length_idx = np.searchsorted((10, 50, 100, 200), words, side="right")
            volume_idx = np.searchsorted(
                (20, 50, 100), [volumes[key] for key in businesses], side="right"
            )
            trunc_idx = np.array([len(item) > run["maximum_tokens"] for item in tokens], dtype=int)
            mixed_idx = np.array(
                [
                    bool(CONTRAST.search(text) and POSITIVE.search(text) and NEGATIVE.search(text))
                    for text in texts
                ],
                dtype=int,
            )
            business_idx = [distinct[key] for key in businesses]
            for i, pred in enumerate(predictions):
                np.add.at(by_business, (business_idx, i, actual - 1, pred - 1), 1)
                slices[i].add(actual, pred, length_idx, "length", LENGTH_LABELS)
                slices[i].add(actual, pred, volume_idx, "volume", VOLUME)
                slices[i].add(actual, pred, trunc_idx, "truncation", ("not_truncated", "truncated"))
                slices[i].add(
                    actual, pred, mixed_idx, "sentiment_cues", ("other", "contrast_with_both_cues")
                )
            for review_id, text, star, prediction, count in zip(
                ids, texts, ratings, neural, words, strict=True
            ):
                aligned.update(review_id.encode("utf-8") + b"\0")
                if star != prediction:
                    errors.add(text, star, prediction, count)
            seen += len(ids)
            memory.append(checked_memory(cfg))
            if seen % 16384 == 0:
                elapsed = time.perf_counter() - start
                print(
                    f"Validated {seen:,}/{dev.identity_count:,} at {seen / elapsed:.1f} reviews/sec",
                    flush=True,
                )
                torch.mps.empty_cache()
    require(seen == dev.identity_count, "Full locked validation was incomplete.")
    totals = by_business.sum(axis=0)
    metrics = [scores(matrix) for matrix in totals]
    require(
        metrics[0]["truth_distribution"] == dev.gate["ratings"]["validation"],
        "Validation class counts changed.",
    )
    for group, (_, original), measured in zip(
        references, logistic.values(), metrics[1:], strict=True
    ):
        require(
            measured["confusion_matrix_true_rows_predicted_columns"]
            == original["validation"]["confusion_matrix_true_rows_predicted_columns"],
            f"{group} logistic predictions do not reproduce the locked confusion matrix.",
        )
    for metric, sliced, matrix in zip(metrics, slices, totals, strict=True):
        metric["slices"] = sliced.report(matrix)
    volume_businesses = np.bincount(
        np.searchsorted((20, 50, 100), list(volumes.values()), side="right"), minlength=4
    )
    for metric in metrics:
        for band, count in zip(VOLUME, volume_businesses, strict=True):
            metric["slices"]["volume"][band]["businesses"] = int(count)
    confidence = paired_intervals(by_business, cfg["seed"] + 700)
    result = {
        "scope": "full_locked_validation_development_selection",
        "validation_rows": seen,
        "first_to_last_review_ids_sha256": aligned.hexdigest(),
        "test_accessed": False,
        "checkpoint_sha256": run["checkpoint_sha256"],
        "split_lock_sha256": run["split_lock_sha256"],
        "training_report_sha256": sha256_file(training_root / "training.json"),
        "validation_dtype": "float16",
        "distilbert": metrics[0],
        "comparisons": {
            name: {
                "logistic_path": str(path),
                "logistic_training_rows": logistic[name][1]["training_rows"],
                "logistic": metric,
                "paired_macro_f1_delta": boot,
            }
            for (name, path), metric, boot in zip(
                references.items(), metrics[1:], confidence, strict=True
            )
        },
        "error_example_candidate_counts": dict(errors.counts),
        "total_seconds": time.perf_counter() - start,
        "peak_sampled_memory": {key: max(item[key] for item in memory) for key in memory[0]},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".phase3b-validation-", dir=output.parent) as directory:
        stage = Path(directory) / "comparison"
        stage.mkdir(mode=0o700)
        write_json(stage / "comparison.json", result)
        write_json(stage / "private_error_examples.json", errors.examples)
        with (stage / "confusion.csv").open("w", newline="") as file:
            csv.writer(file).writerows(
                [
                    ["true/predicted", *range(1, 6)],
                    *([i + 1, *row] for i, row in enumerate(totals[0].tolist())),
                ]
            )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return result


if __name__ == "__main__":
    main()
