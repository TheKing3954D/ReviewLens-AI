"""Fit one natural-distribution TF-IDF multinomial logistic regression cohort."""

import argparse
from collections import Counter, defaultdict
import csv
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import re
import tempfile
import time
import warnings

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from reviewlens.data.prepare_archive import sha256_file
from reviewlens.data.profile_archive import peak_bytes
from reviewlens.evaluation.rating_metrics import (
    CLASSES,
    LENGTH_LABELS,
    VOLUME_LABELS,
    confusion,
    scores,
)
from reviewlens.supervised.development import DevelopmentData, read_json

CONTRAST = re.compile(r"\b(?:but|however|although|yet)\b", re.I)
POSITIVE = re.compile(r"\b(?:good|great|excellent|love|delicious|friendly|best|amazing)\b", re.I)
NEGATIVE = re.compile(r"\b(?:bad|terrible|slow|rude|cold|worst|awful|disappoint\w*)\b", re.I)


def make_pipeline(config):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=tuple(config["ngram_range"]),
                    token_pattern=config["token_pattern"],
                    lowercase=config["lowercase"],
                    min_df=config["min_df"],
                    max_df=config["max_df"],
                    max_features=config["max_features"],
                    sublinear_tf=config["sublinear_tf"],
                    norm=config["norm"],
                    stop_words=None,
                    dtype=np.float64,
                ),
            ),
            (
                "rating",
                LogisticRegression(
                    solver=config["solver"],
                    C=config["C"],
                    max_iter=config["max_iter"],
                    tol=config["tol"],
                    random_state=config["seed"],
                    class_weight=None,
                ),
            ),
        ]
    )


def guard(config, started):
    if peak_bytes() > config["memory_limit_bytes"]:
        raise RuntimeError("Cohort exceeded its process RSS budget.")
    if time.perf_counter() - started > config["cohort_timeout_seconds"]:
        raise RuntimeError("Cohort exceeded its elapsed-time budget.")


def sparse_preflight(texts, config):
    # Upper bound for CSR entries from unigram and bigram occurrences before pruning.
    words = sum(len(text.split()) for text in texts)
    estimate = 2 * words * 12 + (len(texts) + 1) * 4
    if estimate > config["memory_limit_bytes"] // 2:
        raise RuntimeError("Estimated pre-pruning CSR storage exceeds half the process budget.")
    return estimate


class Examples:
    def __init__(self, seed, maximum):
        self.rng = random.Random(seed)
        self.maximum = maximum
        self.counts = Counter()
        self.examples = defaultdict(list)

    def add(self, text, true, predicted, words):
        categories = []
        if words < 10:
            categories.append("short_under_10_words")
        if words >= 200:
            categories.append("long_at_least_200_words")
        if CONTRAST.search(text) and POSITIVE.search(text) and NEGATIVE.search(text):
            categories.append("contrast_with_positive_and_negative_cues")
        for category in categories:
            self.counts[category] += 1
            sample = self.examples[category]
            index = (
                len(sample)
                if len(sample) < self.maximum
                else self.rng.randrange(self.counts[category])
            )
            if index < self.maximum:
                record = {
                    "true": int(true),
                    "predicted": int(predicted),
                    "words": int(words),
                    "text": text,
                }
                if index == len(sample):
                    sample.append(record)
                else:
                    sample[index] = record


def evaluate(model, batches, volumes, config, started, *, limit=None, capture=False):
    matrix = np.zeros((5, 5), dtype=np.int64)
    by_length = np.zeros((5, 5, 5), dtype=np.int64)
    by_volume = np.zeros((5, 5, 5), dtype=np.int64)
    volume_businesses = defaultdict(set)
    examples = Examples(config["seed"], config["error_examples_per_category"])
    seen = 0
    for batch in batches:
        if limit is not None:
            batch = batch.slice(0, limit - seen)
        texts, stars, business, words = (column.to_pylist() for column in batch.columns)
        predicted = model.predict(texts)
        matrix += confusion(stars, predicted)
        if capture:
            volume_counts = [volumes[key] for key in business]
            length_indices = np.searchsorted((10, 50, 100, 200), words, side="right")
            volume_indices = np.searchsorted((20, 50, 100, 200), volume_counts, side="right")
            np.add.at(by_length, (length_indices, np.asarray(stars) - 1, predicted - 1), 1)
            np.add.at(by_volume, (volume_indices, np.asarray(stars) - 1, predicted - 1), 1)
            for i, key in enumerate(business):
                volume_businesses[volume_indices[i]].add(key)
                if stars[i] != predicted[i]:
                    examples.add(texts[i], stars[i], predicted[i], words[i])
        seen += len(texts)
        guard(config, started)
        if seen == limit:
            break
    overall = scores(matrix)
    if capture:
        overall["length_bands"] = {
            label: scores(by_length[i]) for i, label in enumerate(LENGTH_LABELS)
        }
        overall["business_volume_bands"] = {
            label: {**scores(by_volume[i]), "businesses": len(volume_businesses[i])}
            for i, label in enumerate(VOLUME_LABELS)
        }
        overall["error_example_candidate_counts"] = dict(examples.counts)
        if not np.array_equal(by_length.sum(axis=0), matrix) or not np.array_equal(
            by_volume.sum(axis=0), matrix
        ):
            raise ValueError("Slice confusion matrices do not reconcile.")
    return overall, dict(examples.examples)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run(cache, trust, config_path, output, size):
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError(output)
    config = read_json(config_path)
    data = DevelopmentData(cache, trust)
    texts, labels = data.training(size)
    rating_counts = Counter(labels)
    if set(rating_counts) != set(CLASSES):
        raise ValueError("All five star classes are required in training.")
    estimated = sparse_preflight(texts, config)
    guard(config, started)
    model = make_pipeline(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".phase3a-model-", dir=output.parent) as temp:
        stage = Path(temp) / "cohort"
        stage.mkdir(mode=0o700)
        model_path = stage / "pipeline.joblib"
        with threadpool_limits(limits=config["threads"]):
            print(f"Fitting sparse TF-IDF and logistic regression on {size:,} reviews.", flush=True)
            fit_start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(texts, labels)
            fit_seconds = time.perf_counter() - fit_start
            guard(config, started)
            if tuple(model.named_steps["rating"].classes_) != CLASSES:
                raise ValueError("Classifier classes differ from the declared label order.")
            sample = texts[:32]
            expected = model.predict(sample)
            joblib.dump(model, model_path, compress=3)
            del texts, labels, model
            model = joblib.load(model_path)
            if not np.array_equal(expected, model.predict(sample)):
                raise ValueError("Reloaded pipeline changed smoke predictions.")
            smoke = None
            if size == min(data.gate["q1_sizes"]):
                smoke, _ = evaluate(
                    model,
                    data.validation(config["validation_batch_size"]),
                    {},
                    config,
                    started,
                    limit=config["smoke_rows"],
                )
                if smoke["reviews"] != config["smoke_rows"]:
                    raise ValueError("Bounded smoke validation is incomplete.")
                print(
                    f"Saved/reloaded pipeline and scored {smoke['reviews']:,} smoke rows.",
                    flush=True,
                )
            print(f"Scoring full locked validation for {size:,}.", flush=True)
            validation_started = time.perf_counter()
            metrics, examples = evaluate(
                model,
                data.validation(config["validation_batch_size"]),
                data.validation_volumes(),
                config,
                started,
                capture=True,
            )
            validation_seconds = time.perf_counter() - validation_started
        if (
            metrics["reviews"] != data.gate["counts"]["validation_rows"]
            or metrics["truth_distribution"] != data.gate["ratings"]["validation"]
        ):
            raise ValueError("Validation coverage differs from the gate.")
        with (stage / "confusion.csv").open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows(
                [
                    ["true/predicted", *CLASSES],
                    *(
                        [star, *row]
                        for star, row in zip(
                            CLASSES,
                            metrics["confusion_matrix_true_rows_predicted_columns"],
                            strict=True,
                        )
                    ),
                ]
            )
        write_json(stage / "private_error_examples.json", examples)
        summary = {
            "training_rows": size,
            "training_ratings": dict(sorted(rating_counts.items())),
            "vocabulary_size": len(model.named_steps["tfidf"].vocabulary_),
            "solver_iterations": model.named_steps["rating"].n_iter_.tolist(),
            "warnings": [
                {"category": item.category.__name__, "message": str(item.message)}
                for item in caught
            ],
            "configuration": config,
            "configuration_sha256": sha256_file(config_path),
            "gate_sha256": sha256_file(cache / "gate.json"),
            "split_lock_sha256": data.gate["split_lock_sha256"],
            "selector_sha256": data.gate["selector_sha256"],
            "pipeline_sha256": sha256_file(model_path),
            "environment": {
                "python": platform.python_version(),
                **{
                    name: importlib.metadata.version(name)
                    for name in (
                        "scikit-learn",
                        "numpy",
                        "scipy",
                        "joblib",
                        "threadpoolctl",
                        "pyarrow",
                    )
                },
            },
            "runtime": {
                "fit_seconds": fit_seconds,
                "validation_seconds": validation_seconds,
                "total_seconds": time.perf_counter() - started,
                "peak_rss_bytes": peak_bytes(),
                "estimated_prepruning_csr_bytes": estimated,
            },
            "smoke": smoke,
            "validation": metrics,
            "reload_predictions_match": True,
            "test_accessed": False,
            "optional_rebalancing": "not run",
        }
        write_json(stage / "metrics.json", summary)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/interim/phase3a-development"))
    parser.add_argument("--trust", type=Path, default=Path("configs/phase3a-gate.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/phase3a-baseline.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    args = parser.parse_args()
    result = run(args.cache, args.trust, args.config, args.output, args.size)
    print(
        json.dumps(
            {
                "training_rows": result["training_rows"],
                "runtime": result["runtime"],
                "macro_f1": result["validation"]["macro_f1"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
