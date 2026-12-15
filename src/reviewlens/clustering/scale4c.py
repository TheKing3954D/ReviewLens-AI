"""Measure fixed K-Means scalability beyond the common six-way cohort."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from .compare4c import estimator, freeze, metrics, read_shards, stable, write_json
from .cohort import require
from .pilot import peak_bytes
from .themes4c import themes


def run(args):
    control = json.loads(args.control.read_text())
    require(
        control["condition"] == args.condition and control["results"]["kmeans"]["status"] == "ok",
        "Requires a successful same-condition controlled K-Means result",
    )
    params = control["results"]["kmeans"]["params"]
    args.aspects = args.max_aspects
    cohorts, fingerprint, _ = freeze(args)
    rows, matrix = cohorts["final"]
    reviews = (
        pq.read_table(
            args.input / "reviews.parquet", columns=["review_id", "business_id", "text_sha256"]
        )
        .slice(0, args.prefix)
        .to_pylist()
    )
    encoded = [
        row
        for table, _ in read_shards(args.embedding, args.prefix)
        for row in table.to_pylist()
        if row["mode"] == "review"
    ]
    require(
        [(row["review_id"], row["text_sha256"]) for row in reviews]
        == [(row["review_id"], row["text_sha256"]) for row in encoded],
        "Review vectors out of order",
    )
    rv = np.asarray([row["embedding"] for row in encoded], dtype=np.float32)
    require(
        rv.shape == (len(reviews), 384)
        and np.isfinite(rv).all()
        and np.allclose(np.linalg.norm(rv, axis=1), 1, atol=1e-5),
        "Invalid review embedding matrix",
    )
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    result = {
        "condition": args.condition,
        "prefix": args.prefix,
        "config": params,
        "aspect_input": fingerprint,
        "controlled_prefix": control["prefix"],
        "metric_sampling": "up to 3000 seeded ordered identities",
    }
    for name, data, members in (("context_aspect", matrix, rows), ("review", rv, reviews)):
        started = perf_counter()
        labels = estimator("kmeans", params, 42).fit_predict(data)
        elapsed = perf_counter() - started
        sample = sorted(range(len(data)), key=lambda i: stable(42, members[i]["review_id"], i))[
            :3000
        ]
        from collections import Counter

        result[name] = {
            "observations": len(data),
            "source_businesses": len({r["business_id"] for r in members}),
            "fit_seconds": elapsed,
            "peak_rss_bytes": peak_bytes(),
            "all_cluster_sizes": dict(Counter(str(label) for label in labels)),
            "metric_observations": len(sample),
            "sample_metrics": metrics(data[sample], labels[sample]),
        }
        if name == "context_aspect":
            write_json(args.output / "themes-private.json", themes(rows, matrix, labels))
    write_json(args.output / "scale.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in (
        "input",
        "extraction",
        "embedding",
        "annotation-manifest",
        "protocol",
        "output",
        "control",
    ):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--prefix", type=int, choices=(3000, 5000, 10000), required=True)
    parser.add_argument("--max-aspects", type=int, choices=(5000, 10000), default=10000)
    parser.add_argument("--condition", choices=("spacy", "instruct"), required=True)
    run(parser.parse_args())
