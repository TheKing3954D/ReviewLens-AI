"""Run the preregistered six-way comparison on a single, frozen aspect matrix."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import tempfile
import time
import warnings

import numpy as np
import pyarrow.parquet as pq

from .cohort import require, sha256_file
from .pilot import peak_bytes

ALGORITHMS = ("kmeans", "ward", "dbscan", "hdbscan", "gmm", "spectral")
TIME_LIMIT = 180
RSS_LIMIT = 6 * 1024**3
ANNOTATION_PIN = "b5ebc7a005ed106c3132f9e1290fe2b2d24ca5d0f9f6b98c23167eb9a2be0053"


def stable(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        json.dump(value, temp, indent=2, sort_keys=True, allow_nan=False)
        temp.write("\n")
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)


def read_shards(root, count):
    remaining = count
    for index in range((count + 9) // 10):
        shard = root / f"{index:07}" / "rows.parquet"
        receipt = json.loads(shard.with_name("receipt.json").read_text())
        require(receipt["sha256"] == sha256_file(shard), "Corrupt Parquet checkpoint")
        yield pq.read_table(shard), receipt["sha256"]
        remaining -= 10
    require(remaining <= 0, "Incomplete input")


def freeze(args):
    protocol = sha256_file(args.protocol)
    require(protocol == args.protocol.with_suffix(".sha256").read_text().split()[0],
            "Prospective protocol differs")
    require(sha256_file(args.annotation_manifest) == ANNOTATION_PIN, "Annotation exclusion manifest differs")
    annotation = json.loads(args.annotation_manifest.read_text())["subsets"]
    excluded = {x["business_id"] for name in ("calibration", "development", "evaluation")
                for x in annotation[name]["members"]}
    root = args.input
    lock = json.loads((root / "manifest.json").read_text())
    require(sha256_file(root / "reviews.parquet") == lock["reviews_sha256"], "Input source differs")
    reviews = pq.ParquetFile(root / "reviews.parquet")
    reviews = [row for batch in reviews.iter_batches(batch_size=10, columns=["review_id", "business_id", "text_sha256"])
               for row in batch.to_pylist()][:args.prefix]
    items = {"discovery": [], "final": []}
    receipts = []
    for block, ((extraction, ex_hash), (embedding, em_hash)) in enumerate(zip(
            read_shards(args.extraction, args.prefix), read_shards(args.embedding, args.prefix), strict=True)):
        receipts.append([ex_hash, em_hash])
        expected = reviews[block * 10:(block + 1) * 10]
        extracted = extraction.to_pylist()
        require([(r["review_id"], r["business_id"], r["text_sha256"]) for r in expected] ==
                [(r["review_id"], r["business_id"], r["text_sha256"]) for r in extracted],
                "Extraction identities differ from locked rows")
        encoded = {(r["review_id"], r["start"], r["end"]): r for r in embedding.to_pylist() if r["mode"] == "context"}
        require(embedding.num_rows == len(extracted) + 2 * sum(len(r["spans"]) for r in extracted),
                "Embedding counts differ from source spans")
        for row in extracted:
            review, business = row["review_id"], row["business_id"]
            if business in excluded:
                continue
            group = "discovery" if int(stable(42, business)[:8], 16) % 5 < 2 else "final"
            ranked = sorted(row["spans"], key=lambda s: stable(42, review, s["start"], s["end"]))[:3]
            for span in ranked:
                a, b = span["start"], span["end"]
                record = encoded[(review, a, b)]
                require(record["text_sha256"] == row["text_sha256"]
                        and row["text"][a:b] == span["aspect"]
                        and row["text"][span["context_start"]:span["context_end"]] == span["context"],
                        "Aspect or context differs from source")
                key = stable(42, review, a, b)
                items[group].append((key, record["embedding"], {"id": key, "review_id": review,
                                     "business_id": business, "start": a, "end": b,
                                     "aspect": span["aspect"], "context": span["context"]}))
    cohorts = {}
    for name, records in items.items():
        rows = sorted(records, key=lambda item: item[0])[:args.aspects if name == "final" else min(1500, args.aspects)]
        matrix = np.asarray([item[1] for item in rows], dtype=np.float32)
        require(len(rows) >= 100 and matrix.shape[1] == 384 and np.isfinite(matrix).all()
                and np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5),
                "Invalid common embedding matrix")
        cohorts[name] = ([item[2] for item in rows], matrix)
    key = stable(protocol, args.prefix, args.aspects, lock["reviews_sha256"], receipts,
                 sha256_file(Path(__file__)), ANNOTATION_PIN)
    return cohorts, key, receipts


def grids(x):
    from sklearn.neighbors import NearestNeighbors

    for name in ("kmeans", "ward", "gmm"):
        for k in (8, 16, 24):
            yield name, {"k": k}
    for samples in (5, 10):
        distances = NearestNeighbors(n_neighbors=samples).fit(x).kneighbors(x, return_distance=True)[0][:, -1]
        for q in (.65, .80, .95):
            yield "dbscan", {"min_samples": samples, "eps": float(np.quantile(distances, q)), "quantile": q}
    for size in (15, 30, 60):
        for samples in (5, 10):
            yield "hdbscan", {"min_cluster_size": size, "min_samples": samples}
    for k in (8, 16, 24):
        for neighbors in (10, 20):
            yield "spectral", {"k": k, "neighbors": neighbors}


def estimator(name, params, seed):
    from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN, KMeans, SpectralClustering
    from sklearn.mixture import GaussianMixture

    if name == "kmeans":
        return KMeans(n_clusters=params["k"], n_init=10, random_state=seed)
    if name == "ward":
        return AgglomerativeClustering(n_clusters=params["k"], linkage="ward")
    if name == "dbscan":
        return DBSCAN(eps=params["eps"], min_samples=params["min_samples"], n_jobs=1)
    if name == "hdbscan":
        return HDBSCAN(**params, n_jobs=1)
    if name == "gmm":
        return GaussianMixture(n_components=params["k"], covariance_type="diag",
                               reg_covar=1e-5, n_init=3, random_state=seed)
    return SpectralClustering(n_clusters=params["k"], affinity="nearest_neighbors",
                              n_neighbors=params["neighbors"], eigen_solver="arpack",
                              random_state=seed, n_jobs=1)


def metrics(x, labels, *, dbcv=False):
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

    counts = Counter(map(int, labels))
    noise = counts.pop(-1, 0)
    assigned = labels != -1
    coverage = float(assigned.mean())
    score = {"clusters": len(counts), "cluster_sizes": {str(k): v for k, v in counts.items()},
             "assigned": int(assigned.sum()), "noise": noise, "coverage": coverage,
             "noise_pct": 100 * noise / len(labels), "silhouette": None, "davies_bouldin": None,
             "calinski_harabasz": None, "dbcv": None,
             "adjusted_silhouette": -1.0 if not assigned.any() else None}
    if 2 <= len(counts) < assigned.sum():
        xx, yy = x[assigned], labels[assigned]
        for key, measure in (("silhouette", silhouette_score), ("davies_bouldin", davies_bouldin_score),
                             ("calinski_harabasz", calinski_harabasz_score)):
            score[key] = float(measure(xx, yy))
        score["adjusted_silhouette"] = score["silhouette"] * coverage - (1 - coverage)
        if dbcv:
            try:
                from hdbscan.validity import validity_index
                with np.errstate(all="ignore"):
                    val = float(validity_index(x.astype(np.float64), labels, metric="euclidean"))
                if np.isfinite(val):
                    score["dbcv"] = val
                else:
                    score["dbcv_error"] = "non-finite validity index"
            except (ValueError, FloatingPointError, ImportError) as exc:
                score["dbcv_error"] = type(exc).__name__
    return score


def worker(pipe, x, name, params, seed, phase):
    try:
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            model = estimator(name, params, seed)
            labels = np.asarray(model.fit_predict(x), dtype=np.int64)
            fit_seconds = time.perf_counter() - started
            result = metrics(x, labels, dbcv=phase == "final") if phase != "stability" else {}
        status = ("all_noise" if result.get("assigned") == 0 else
                  "degenerate" if "clusters" in result and result["silhouette"] is None else "ok")
        pipe.send({"status": status, "labels": labels.tolist(), "metrics": result,
                   "fit_seconds": fit_seconds, "worker_seconds": time.perf_counter() - started,
                   "peak_rss_bytes": peak_bytes(), "warnings": sorted({str(w.message) for w in captured})})
    except Exception as exc:
        pipe.send({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "peak_rss_bytes": peak_bytes()})
    finally:
        pipe.close()


def fit(folder, x, name, params, seed, phase, signature):
    path = folder / f"{stable(signature, name, params, seed, phase)}.json"
    if path.exists():
        envelope = json.loads(path.read_text())
        require(stable(envelope["attempt"]) == envelope["sha256"], "Attempt checkpoint corrupted")
        return envelope["attempt"]
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(writer, x, name, params, seed, phase))
    start = time.monotonic()
    process.start()
    writer.close()
    final = None
    observed = 0
    while not reader.poll(.25):
        if not process.is_alive():
            break
        sample = subprocess.run(["ps", "-o", "rss=", "-p", str(process.pid)],
                                capture_output=True, text=True).stdout.strip()
        observed = max(observed, int(sample) * 1024 if sample.isdigit() else 0)
        if observed > RSS_LIMIT or time.monotonic() - start > TIME_LIMIT:
            final = {"status": "resource_stop", "reason": "RSS" if observed > RSS_LIMIT else "deadline",
                     "peak_rss_bytes": observed}
            process.terminate()
            break
    if final is None:
        try:
            final = reader.recv() if reader.poll() else {"status": "failed", "error": "worker exited"}
        except EOFError:
            final = {"status": "failed", "error": "worker exited"}
    process.join()
    reader.close()
    if final.get("peak_rss_bytes", 0) > RSS_LIMIT:
        final["status"] = "resource_stop"
    final.update({"algorithm": name, "params": params, "seed": seed, "phase": phase,
                  "wall_seconds": time.monotonic() - start})
    write_json(path, {"attempt": final, "sha256": stable(final)})
    return final


def agreement(base, labels, indices):
    from sklearn.metrics import adjusted_rand_score

    a, b = base[indices], np.asarray(labels)
    keep = (a != -1) & (b != -1)
    union = (a == -1) | (b == -1)
    return {"shared": len(a), "joint_assigned": int(keep.sum()), "joint_coverage": float(keep.mean()),
            "assigned_ari": float(adjusted_rand_score(a[keep], b[keep]))
            if len(set(a[keep])) > 1 and len(set(b[keep])) > 1 else None,
            "full_label_ari": float(adjusted_rand_score(a, b)),
            "noise_jaccard": float(((a == -1) & (b == -1)).sum() / union.sum()) if union.any() else None}


def run(args):
    from .themes4c import themes

    cohorts, signature, receipts = freeze(args)
    (discovery_rows, x), (rows, final_x) = cohorts["discovery"], cohorts["final"]
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    attempt_dir = args.output / "attempts"
    attempt_dir.mkdir(exist_ok=True)
    write_json(args.output / "inputs.json", {"fingerprint": signature, "shard_sha256": receipts,
               "discovery_ids": [r["id"] for r in discovery_rows], "final_ids": [r["id"] for r in rows],
               "discovery_businesses": len({r["business_id"] for r in discovery_rows}),
               "final_businesses": len({r["business_id"] for r in rows}),
               "discovery_matrix_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
               "final_matrix_sha256": hashlib.sha256(final_x.tobytes()).hexdigest()})
    all_attempts, results, selected_labels, all_labels = [], {}, {}, {}
    preflight = {name: fit(attempt_dir, x[:500], name, params, 42, "preflight", signature)
                 for name, params in (("ward", {"k": 8}), ("spectral", {"k": 8, "neighbors": 10}))}
    options = list(grids(x))
    businesses = sorted({row["business_id"] for row in rows})
    for name in ALGORITHMS:
        accepted, diagnostics = [], []
        if name in preflight and preflight[name]["status"] != "ok":
            results[name] = {"preflight": preflight[name]["status"]}
            continue
        for algorithm, params in options:
            if algorithm != name:
                continue
            result = fit(attempt_dir, x, name, params, 42, "discovery", signature)
            all_attempts.append({key: value for key, value in result.items() if key != "labels"})
            if result["status"] == "ok":
                accepted.append(result)
            elif result["status"] in {"all_noise", "degenerate"}:
                diagnostics.append(result)
        eligible = [r for r in accepted if r["metrics"]["coverage"] >= .8]
        if accepted:
            best = max(eligible or accepted, key=lambda r: (r["metrics"]["adjusted_silhouette"],
                                                            r["metrics"]["coverage"]))
        elif diagnostics:
            # Fixed grid order is a diagnostic fallback when no valid tuning score exists.
            best = diagnostics[0]
        else:
            results[name] = {"status": "no_successful_discovery_fit"}
            continue
        params = best["params"]
        final = fit(attempt_dir, final_x, name, params, 42, "final", signature)
        record = {k: v for k, v in final.items() if k != "labels"}
        record.update({"discovery_met_coverage_gate": bool(eligible), "diagnostic_fallback": not accepted,
                       "stability": []})
        results[name] = record
        if "labels" not in final:
            continue
        base = all_labels[name] = np.asarray(final["labels"])
        if final["status"] == "ok":
            selected_labels[name] = base
        cases = [("seed", seed, np.arange(len(rows))) for seed in (43, 44)]
        for seed in (42, 43, 44):
            chosen = set(sorted(businesses, key=lambda b: stable(seed, b))[:int(.8 * len(businesses))])
            cases.append(("business", seed, np.flatnonzero([r["business_id"] in chosen for r in rows])))
        for kind, seed, indices in cases:
            rep = fit(attempt_dir, final_x[indices], name, params, seed, "stability",
                      stable(signature, kind, indices.tolist()))
            item = {"kind": kind, "seed": seed, "status": rep["status"]}
            if rep["status"] == "ok":
                item.update(agreement(base, rep["labels"], indices))
            record["stability"].append(item)
        write_json(args.output / "progress.json", results)
    masks = [labels != -1 for labels in all_labels.values()]
    intersection = np.logical_and.reduce(masks) if len(masks) == len(ALGORITHMS) else np.zeros(len(rows), dtype=bool)
    for name, labels in all_labels.items():
        results[name]["shared_intersection"] = (metrics(final_x[intersection], labels[intersection])
                                                 if intersection.any() else None)
    write_json(args.output / "comparison.json", {"condition": args.condition, "prefix": args.prefix,
               "discovery_aspects": len(x), "final_aspects": len(rows), "intersection": int(intersection.sum()),
               "preflight": {n: {k: v for k, v in r.items() if k != "labels"} for n, r in preflight.items()},
               "search": all_attempts, "results": results})
    write_json(args.output / "themes-private.json", {name: themes(rows, final_x, labels)
                                                      for name, labels in selected_labels.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "extraction", "embedding", "annotation-manifest", "protocol", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prefix", type=int, choices=(3000, 5000, 10000), required=True)
    parser.add_argument("--aspects", type=int, default=3000, choices=(500, 1500, 3000))
    parser.add_argument("--condition", choices=("instruct", "spacy"), required=True)
    run(parser.parse_args())
