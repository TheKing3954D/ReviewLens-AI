"""Bounded clustering resource checks with fixed, untuned configurations."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from sklearn.cluster import AgglomerativeClustering, SpectralClustering

from .cohort import require, sha256_file
from .pilot import peak_bytes

ALGORITHMS = ("kmeans", "agglomerative", "dbscan", "hdbscan", "gmm", "spectral")


def measure(path, method, size):
    require(16 <= size <= 256, "Feasibility check is bounded to 256 aspects")
    vectors, ids = [], []
    manifest = []
    for batch in sorted(path.glob("*/rows.parquet")):
        check = json.loads(batch.with_name("receipt.json").read_text())["sha256"]
        require(sha256_file(batch) == check, "Embedding shard corrupted")
        manifest.append(check)
        for row in pq.read_table(batch).to_pylist():
            if row["mode"] == "context" and len(vectors) < size:
                vectors.append(row["embedding"])
                ids.append((row["review_id"], row["start"], row["end"]))
        if len(vectors) == size:
            break
    require(
        len(vectors) == size and len(set(ids)) == size,
        "Insufficient unique bounded context vectors",
    )
    matrix = np.asarray(vectors, dtype=np.float32)
    require(matrix.shape == (size, 384) and np.isfinite(matrix).all(), "Invalid input matrix")
    if method == "agglomerative":
        estimator = AgglomerativeClustering(n_clusters=8, linkage="ward")
    else:
        estimator = SpectralClustering(
            n_clusters=8,
            affinity="nearest_neighbors",
            n_neighbors=10,
            eigen_solver="arpack",
            random_state=42,
            n_jobs=1,
        )
    before = peak_bytes()
    start = perf_counter()
    labels = estimator.fit_predict(matrix)
    return {
        "algorithm": method,
        "aspects": size,
        "source_reviews": len({row[0] for row in ids}),
        "fit_seconds": perf_counter() - start,
        "initial_peak_rss_bytes": before,
        "peak_rss_bytes": peak_bytes(),
        "cluster_sizes": dict(Counter(map(int, labels))),
        "source_shard_sha256": manifest,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["agglomerative", "spectral"])
    parser.add_argument("embedding", type=Path)
    parser.add_argument("--aspects", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(measure(args.embedding, args.method, args.aspects), indent=2))
