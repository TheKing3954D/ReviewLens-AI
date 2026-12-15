"""Verify and visualise saved Q2 assignments. Never fits an extractor or clusterer."""

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_samples

from reviewlens.clustering.compare4c import ALGORITHMS, freeze, read_shards
from reviewlens.clustering.cohort import require, sha256_file

ROOT = Path("artifacts/task10")
PREV = Path("reports/results/task10")
OUT = Path("reports/results/task11")
FIG = Path("reports/figures/task11")
CONDITIONS = {"instruct": "InstructABSA", "spacy": "spaCy"}
NAMES = dict(zip(ALGORITHMS, ("K-Means", "Ward", "DBSCAN", "HDBSCAN", "Diagonal GMM", "Spectral")))
COL = dict(zip(ALGORITHMS, ("#207482", "#99524F", "#5268A0", "#996B26", "#684E87", "#488359")))
NOISE = "#b9c1c7"
PREFIXES = (3000, 5000, 10000)
METRICS = {
    "silhouette": "Silhouette",
    "adjusted_silhouette": "Noise-adjusted silhouette",
    "davies_bouldin": "Davies–Bouldin ↓",
    "calinski_harabasz": "Calinski–Harabasz ↑",
    "dbcv": "DBCV",
}
INDEX = []
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
    }
)


def load(path):
    return json.loads(path.read_text())


def dump_table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()
                }
            )


def save(fig, stem, rows, caption, method, source):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    dump_table(FIG / f"{stem}.csv", rows)
    INDEX.append((stem, caption, method, source))


def read_condition(condition):
    path = ROOT / f"compare-{condition}-3000"
    base = load(path / "inputs.json")
    result = load(path / "comparison.json")
    args = SimpleNamespace(
        protocol=PREV / "protocol.md",
        annotation_manifest=Path("artifacts/task09/cohort-v2/manifest.json"),
        input=ROOT / "input",
        extraction=ROOT / condition,
        embedding=ROOT / f"{condition}-embeddings",
        prefix=3000,
        aspects=3000,
    )
    cohorts, _, receipts = freeze(args)  # materialises and hashes saved inputs only
    rows, x = cohorts["final"]
    disc, dx = cohorts["discovery"]
    require(
        [r["id"] for r in rows] == base["final_ids"]
        and receipts == base["shard_sha256"]
        and [r["id"] for r in disc] == base["discovery_ids"]
        and hashlib.sha256(x.tobytes()).hexdigest() == base["final_matrix_sha256"]
        and hashlib.sha256(dx.tobytes()).hexdigest() == base["discovery_matrix_sha256"],
        "Saved comparison matrices did not reproduce",
    )
    manifest = load(ROOT / "artifact-manifest.json")["files"]
    attempts = []
    for file in sorted((path / "attempts").glob("*.json")):
        envelope = load(file)
        require(
            sha256_file(file) == manifest[str(file.relative_to(ROOT))],
            "Attempt file checksum differs",
        )
        attempts.append(envelope["attempt"])
    labels, scores = {}, {}
    for name in ALGORITHMS:
        saved = result["results"][name]
        match = [
            a
            for a in attempts
            if a["phase"] == "final"
            and a["algorithm"] == name
            and a["params"] == saved["params"]
            and a["seed"] == saved["seed"]
        ]
        require(
            len(match) == 1 and match[0]["metrics"] == saved["metrics"], "Final attempt differs"
        )
        y = labels[name] = np.asarray(match[0]["labels"])
        mask = y != -1
        ids, counts = np.unique(y[mask], return_counts=True)
        m = saved["metrics"]
        require(
            len(y) == len(rows)
            and dict(zip(map(str, ids), map(int, counts))) == m["cluster_sizes"]
            and int(mask.sum()) == m["assigned"]
            and np.isclose(mask.mean(), m["coverage"]),
            "Cluster labels differ from reported counts",
        )
        samples = np.full(len(rows), np.nan)
        if 2 <= len(ids) < mask.sum():
            samples[mask] = silhouette_samples(x[mask], y[mask], metric="euclidean")
            require(
                np.isclose(samples[mask].mean(), m["silhouette"], atol=1e-6)
                and np.isclose(
                    np.where(mask, samples, -1).mean(), m["adjusted_silhouette"], atol=1e-6
                ),
                "Silhouette did not reproduce",
            )
        else:
            require(
                m["silhouette"] is None
                and m["adjusted_silhouette"] == (-1.0 if not mask.any() else None),
                "Undefined silhouette differs",
            )
        scores[name] = samples
    return result, rows, x, labels, scores, load(path / "themes-private.json")


def metric_rows(cases):
    data = []
    for condition, (d, rows, _, labels, _, _) in cases.items():
        common = int(np.logical_and.reduce([y >= 0 for y in labels.values()]).sum())
        for name, result in d["results"].items():
            s = result["metrics"]
            flags = {}
            for metric in METRICS:
                if s.get(metric) is not None:
                    flags[metric] = "defined"
                elif result["status"] in {"degenerate", "all_noise"}:
                    flags[metric] = "undefined_partition"
                elif s.get("dbcv_error") and metric == "dbcv":
                    flags[metric] = "invalid_" + s["dbcv_error"]
                else:
                    flags[metric] = "unavailable"
            data.append(
                {
                    "condition": condition,
                    "algorithm": name,
                    "status": result["status"],
                    "reviews_in_prefix": 3000,
                    "observations": len(rows),
                    "all_six_assigned": common,
                    "parameters": result["params"],
                    "discovery_coverage_gate": result["discovery_met_coverage_gate"],
                    "diagnostic_fallback": result.get("diagnostic_fallback"),
                    **s,
                    "metric_status": flags,
                    "fit_seconds": result["fit_seconds"],
                    "worker_seconds": result["worker_seconds"],
                    "wall_seconds": result["wall_seconds"],
                    "peak_rss_bytes": result["peak_rss_bytes"],
                    "warnings": result["warnings"],
                    "stability": result["stability"],
                    "saved_intersection_metrics": result.get("shared_intersection"),
                }
            )
    return data


def title(fig, label):
    fig.suptitle(label, fontsize=14, weight="bold")


def main_panels(cases, data):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), constrained_layout=True)
    title(fig, "Internal metrics on each condition’s common aspect cohort")
    for ax, (metric, label) in zip(axes.flat, METRICS.items()):
        for j, condition in enumerate(CONDITIONS):
            order = {r["algorithm"]: r for r in data if r["condition"] == condition}
            for i, name in enumerate(ALGORITHMS):
                v = order[name].get(metric)
                if v is not None:
                    ax.bar(
                        i + 0.30 * (j - 0.5),
                        v,
                        0.29,
                        color=COL[name],
                        alpha=(1, 0.48)[j],
                        hatch=("", "//")[j],
                    )
                else:
                    ax.text(
                        i + 0.30 * (j - 0.5),
                        0.04,
                        "—",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        color="#515b63",
                    )
        ax.set_title(label)
        ax.axhline(0, color="#889199", linewidth=0.65)
        if metric in {"silhouette", "adjusted_silhouette", "dbcv"}:
            ax.set_ylim(-1.08, 1.04)
        ticks(ax)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.04,
        0.65,
        "Solid · InstructABSA\nHatched · spaCy\n— · undefined or unavailable",
        transform=axes.flat[-1].transAxes,
        linespacing=1.7,
    )
    save(
        fig,
        "01-metric-comparison",
        data,
        "Five internal metrics on 3,000 shared observations within each extraction condition. Panels use separate units. "
        "Silhouette, adjusted silhouette and DBCV are centred on zero. Algorithm colours repeat throughout. "
        "The extractors produce different observations, so cross-condition bars are descriptive.",
        "Rousseeuw silhouette and Moulavi et al. DBCV, as implemented in Task 10",
        "comparison.json",
    )

    for what in ("coverage", "stability", "sizes", "silhouette"):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
        gathered = []
        for ax, (condition, (_, rows, _, labels, scores, _)) in zip(
            axes, cases.items(), strict=True
        ):
            ax.set_title(CONDITIONS[condition])
            for i, name in enumerate(ALGORITHMS):
                r = next(r for r in data if (r["condition"], r["algorithm"]) == (condition, name))
                if what == "coverage":
                    ax.bar(i, r["coverage"], color=COL[name])
                    ax.bar(i, r["noise_pct"] / 100, bottom=r["coverage"], color=NOISE)
                    gathered.append(
                        {
                            k: r[k]
                            for k in ("condition", "algorithm", "coverage", "noise_pct", "assigned")
                        }
                    )
                elif what == "stability":
                    kept = []
                    for j, rep in enumerate(r["stability"]):
                        gathered.append({"condition": condition, "algorithm": name, **rep})
                        if rep.get("assigned_ari") is not None:
                            kept.append(rep)
                            ax.scatter(
                                i + (j - 2) * 0.055,
                                rep["assigned_ari"],
                                s=22 + 42 * rep["joint_coverage"],
                                marker="o" if rep["kind"] == "business" else "x",
                                color=COL[name],
                                alpha=0.80,
                            )
                    if not kept:
                        ax.text(i, 0.08, "—", transform=ax.get_xaxis_transform(), ha="center")
                elif what == "sizes":
                    for rank, (idx, count) in enumerate(
                        sorted(r["cluster_sizes"].items(), key=lambda pair: -pair[1]), 1
                    ):
                        ax.scatter(
                            i + ((rank % 5) - 2) * 0.047, count, s=19, color=COL[name], alpha=0.7
                        )
                        gathered.append(
                            {
                                "condition": condition,
                                "algorithm": name,
                                "cluster": idx,
                                "size": count,
                            }
                        )
                    if r["noise"]:
                        ax.scatter(i, r["noise"], s=53, marker="x", color="#3f4850")
                    gathered.append(
                        {
                            "condition": condition,
                            "algorithm": name,
                            "cluster": -1,
                            "size": r["noise"],
                        }
                    )
                else:
                    samples = scores[name]
                    finite = samples[np.isfinite(samples)]
                    if len(finite):
                        box = ax.boxplot(
                            finite, positions=[i], widths=0.52, showfliers=False, patch_artist=True
                        )
                        box["boxes"][0].set_facecolor(COL[name])
                        box["boxes"][0].set_alpha(0.6)
                    else:
                        ax.text(i, 0, "—", ha="center")
                    gathered.extend(
                        {
                            "condition": condition,
                            "algorithm": name,
                            "aspect_id": row["id"],
                            "cluster": int(y),
                            "silhouette": float(s) if np.isfinite(s) else None,
                        }
                        for row, y, s in zip(rows, labels[name], samples, strict=True)
                    )
            labels_y = {
                "coverage": "Fraction of all observations",
                "stability": "ARI on jointly assigned rows",
                "sizes": "Aspect observations per cluster",
                "silhouette": "Per-observation silhouette",
            }
            ax.set_ylabel(labels_y[what])
            ticks(ax)
            if what == "coverage":
                ax.axhline(0.8, color="#53626d", linestyle="--", linewidth=0.8)
                ax.set_ylim(0, 1.03)
            elif what in ("silhouette", "stability"):
                ax.axhline(0, color="#889199", linewidth=0.6)
                ax.set_ylim(-1.03, 1.03)
            else:
                ax.set_yscale("log")
                ax.set_ylim(1, 3600)
        captions = {
            "coverage": "Assigned fraction in colour and noise in grey. Dashed line marks the discovery coverage threshold for orientation on these final fits.",
            "stability": "Circles show three business-level resamples and crosses show seed refits. Marker size increases with joint assignment coverage. Blank methods lack saved comparable replicates. Compare ARI jointly with the coverage supplied in the CSV.",
            "sizes": "Each dot represents one fitted cluster. Crosses mark noise and the vertical scale is logarithmic. Cluster IDs do not align across methods.",
            "silhouette": "Per-observation silhouette values recalculated on assigned points using the verified saved labels and Euclidean distances. Boxes use quartiles and 1.5 IQR whiskers, with fliers hidden. Noise and single-cluster outcomes have no ordinary silhouette.",
        }
        save(
            fig,
            {
                "coverage": "02-coverage-noise",
                "stability": "03-stability",
                "sizes": "04-cluster-sizes",
                "silhouette": "05-silhouette-distributions",
            }[what],
            gathered,
            captions[what],
            "Task 08 assessment design and Task 10 frozen protocol",
            "comparison.json and verified final attempt envelopes",
        )


def ticks(ax):
    ax.set_xticks(range(6), [NAMES[a] for a in ALGORITHMS], rotation=28, ha="right")
    ax.grid(axis="y", color="#edf0f2")
    ax.set_axisbelow(True)


def pca(x):
    a = x.astype(np.float64) - x.mean(axis=0, dtype=np.float64)
    values, vectors = np.linalg.eigh(a.T @ a)
    basis = vectors[:, -2:][:, ::-1]
    for v in basis.T:
        if v[np.argmax(np.abs(v))] < 0:
            v *= -1
    return a @ basis, values[-2:][::-1] / values.sum()


def topic_data(matrix, y, rows):
    ids = sorted(set(y) - {-1})
    if len(ids) < 2:
        return ids, None, None, None, []
    centers = np.array([matrix[y == i].mean(axis=0) for i in ids], dtype=np.float64)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    sim = np.clip(centers @ centers.T, -1, 1)
    dist2 = np.maximum(0, 2 - 2 * sim)
    h = np.eye(len(ids)) - 1 / len(ids)
    val, vec = np.linalg.eigh(-0.5 * h @ dist2 @ h)
    points = vec[:, -2:][:, ::-1] * np.sqrt(np.maximum(val[-2:][::-1], 0))
    vecs = CountVectorizer(stop_words="english", ngram_range=(1, 2))
    docs = [
        " ".join(row["context"] for row, label in zip(rows, y, strict=True) if label == i)
        for i in ids
    ]
    counts = vecs.fit_transform(docs)
    words = vecs.get_feature_names_out()
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    idf = np.log1p(lengths.mean() / np.asarray(counts.sum(axis=0)).ravel())
    keywords = []
    for i, cluster in enumerate(ids):
        term = counts[i].tocoo()
        weights = term.data / max(lengths[i], 1) * idf[term.col]
        for rank, (idx, w) in enumerate(
            sorted(zip(term.col, weights), key=lambda p: (-p[1], words[p[0]]))[:8], 1
        ):
            keywords.append(
                {"cluster": int(cluster), "rank": rank, "term": str(words[idx]), "weight": float(w)}
            )
    return ids, sim, dist2, points, keywords


def semantic(cases):
    for condition, (_, rows, x, labels, _, themes) in cases.items():
        coords, ratio = pca(x)
        fig, axes = plt.subplots(
            2, 3, sharex=True, sharey=True, figsize=(11.4, 7.5), constrained_layout=True
        )
        title(fig, CONDITIONS[condition] + " · Shared semantic projection")
        plotted = []
        palette = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("Dark2").colors)
        for ax, name in zip(axes.flat, ALGORITHMS, strict=True):
            y = labels[name]
            ax.set_title(NAMES[name])
            for k in sorted(set(y)):
                select = y == k
                ax.scatter(
                    *coords[select].T,
                    s=6,
                    color=NOISE if k == -1 else palette[k % len(palette)],
                    alpha=0.37 if k == -1 else 0.68,
                    linewidths=0,
                )
            ax.set_xlabel(f"PC1 ({ratio[0]:.1%})")
            ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")
            plotted.extend(
                {
                    "algorithm": name,
                    "aspect_id": row["id"],
                    "pc1": float(a),
                    "pc2": float(b),
                    "cluster": int(k),
                }
                for row, (a, b), k in zip(rows, coords, y, strict=True)
            )
        save(
            fig,
            f"06-semantic-scatter-{condition}",
            plotted,
            "One PCA transform per condition, computed only from the saved contextual vectors. All six panels use "
            "identical coordinates and axis scales within the condition. Grey denotes noise. Colours identify "
            "clusters within a panel and cannot be matched across algorithms. PCA is only for display.",
            "Task 08 visualisation-only reduction and Task 10 saved labels",
            "inputs.json, contextual Parquet, final attempts",
        )

        f1, a1 = plt.subplots(2, 3, figsize=(11.5, 7.6), constrained_layout=True)
        f2, a2 = plt.subplots(2, 3, figsize=(11.5, 7.6), constrained_layout=True)
        f3, a3 = plt.subplots(2, 3, figsize=(12, 7.8), constrained_layout=True)
        title(f1, CONDITIONS[condition] + " · Inter-topic distance")
        title(f2, CONDITIONS[condition] + " · Topic centroid similarity")
        title(f3, CONDITIONS[condition] + " · Keyword weights for largest valid group")
        maps, heat, words = [], [], []
        topics = {name: topic_data(x, labels[name], rows) for name in ALGORITHMS}
        spread = (
            max((np.abs(t[3]).max() for t in topics.values() if t[3] is not None), default=1) * 1.16
        )
        keyword_ceiling = (
            max(entry["weight"] for topic in topics.values() for entry in topic[4]) * 1.08
        )
        image = None
        for ax1, ax2, ax3, name in zip(a1.flat, a2.flat, a3.flat, ALGORITHMS, strict=True):
            for ax in (ax1, ax2, ax3):
                ax.set_title(NAMES[name])
            ids, sim, dist2, points, terms = topics[name]
            if points is None:
                for ax in (ax1, ax2, ax3):
                    ax.text(
                        0.5,
                        0.5,
                        "Fewer than two clusters",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                    )
                    ax.set_axis_off()
                continue
            counts = [int((labels[name] == k).sum()) for k in ids]
            for entry in themes[name]:
                expected = [r["term"] for r in terms if r["cluster"] == entry["cluster"]]
                require(
                    expected == entry["keywords"], "Class-based keywords differ from saved results"
                )
            ax1.scatter(
                *points.T, s=20 + 230 * np.asarray(counts) / len(rows), color=COL[name], alpha=0.67
            )
            for idx, (k, v) in enumerate(zip(ids, points, strict=True)):
                if len(ids) <= 8 or counts[idx] >= sorted(counts, reverse=True)[4]:
                    ax1.annotate(str(k), v, fontsize=7, xytext=(3, 3), textcoords="offset points")
                maps.append(
                    {
                        "algorithm": name,
                        "cluster": int(k),
                        "size": counts[idx],
                        "axis1": float(v[0]),
                        "axis2": float(v[1]),
                    }
                )
            ax1.set(xlim=(-spread, spread), ylim=(-spread, spread), aspect="equal")
            edges = np.arange(len(ids) + 1) - 0.5
            image = ax2.pcolormesh(edges, edges, sim, vmin=-1, vmax=1, cmap="RdBu_r")
            ax2.set_aspect("equal")
            ax2.invert_yaxis()
            steps = max(1, len(ids) // 8)
            ax2.set_xticks(range(0, len(ids), steps), ids[::steps], fontsize=7)
            ax2.set_yticks(range(0, len(ids), steps), ids[::steps], fontsize=7)
            heat.extend(
                {
                    "algorithm": name,
                    "topic_a": int(k),
                    "topic_b": int(j),
                    "cosine_similarity": float(sim[a, b]),
                    "centroid_distance": float(np.sqrt(dist2[a, b])),
                }
                for a, k in enumerate(ids)
                for b, j in enumerate(ids)
            )
            largest = ids[np.argmax(counts)]
            leading = [entry for entry in terms if entry["cluster"] == largest][:6][::-1]
            ax3.barh(
                [entry["term"] for entry in leading],
                [entry["weight"] for entry in leading],
                color=COL[name],
            )
            ax3.set_xlabel(f"Class-based TF-IDF · group {largest}")
            ax3.set_xlim(0, keyword_ceiling)
            words.extend({"algorithm": name, **entry} for entry in terms)
        if image is not None:
            cb = f2.colorbar(image, ax=a2.ravel().tolist(), shrink=0.78, label="Cosine similarity")
            cb.solids.set_rasterized(False)
        book = "Task 10 themes-private.json, verified assignments, contextual Parquet"
        save(
            f1,
            f"07-inter-topic-distance-{condition}",
            maps,
            "Classical metric scaling of Euclidean distances between L2-normalised contextual centroids. Dot area increases with cluster size. "
            "Orientations are independent across fits. Noise and invalid partitions are omitted.",
            "BERTopic topic map inspiration and centroid classical MDS for display only",
            book,
        )
        save(
            f2,
            f"08-topic-similarity-{condition}",
            heat,
            "Cosine similarity between normalised centroids, with one colour scale from −1 to 1. Similarity between means does not establish theme equivalence.",
            "BERTopic topic-similarity inspiration and contextual representation",
            book,
        )
        save(
            f3,
            f"09-keyword-importance-{condition}",
            words,
            "Top six weighted terms in the largest valid group per algorithm. Sparse class-based TF-IDF weights are rebuilt from the exact saved assignments "
            "using Task 10 stop words and unigram/bigram settings. CSV includes the top eight terms for every valid group.",
            "Grootendorst (2022), class-based TF-IDF",
            book,
        )

        head = [
            {"algorithm": name, **entry}
            for name, entries in themes.items()
            for entry in sorted(entries, key=lambda e: (-e["aspects"], e["cluster"]))[:2]
        ]
        fig, ax = plt.subplots(
            figsize=(9, max(3, len(head) * 0.32 + 1.25)), constrained_layout=True
        )
        title(fig, CONDITIONS[condition] + " · Leading candidate themes")
        ax.barh(
            range(len(head)),
            [100 * e["prevalence"] for e in head],
            color=[COL[e["algorithm"]] for e in head],
        )
        ax.set_yticks(
            range(len(head)),
            [f"{NAMES[e['algorithm']]} {e['cluster']} · {e['automatic_label']}" for e in head],
        )
        ax.invert_yaxis()
        ax.set_xlabel("Prevalence (% of all 3,000 observations)")
        ax.set_xlim(0, 100)
        safe = [{k: v for k, v in e.items() if k != "representatives"} for e in head]
        save(
            fig,
            f"10-representative-themes-{condition}",
            safe,
            "The two largest valid groups per algorithm, labelled using frequent saved aspect terms. Prevalence includes noise in the denominator. "
            "Labels are automatic and still require brief human inspection.",
            "Grootendorst (2022) post hoc theme representation",
            "themes-private.json",
        )


def inventories():
    rows = []
    for condition in CONDITIONS:
        counts = {}
        for index, (table, _) in enumerate(read_shards(ROOT / condition, 10000), 1):
            for rec in table.to_pylist():
                counts["aspects"] = counts.get("aspects", 0) + len(rec["spans"])
                counts["zero_aspect_reviews"] = counts.get("zero_aspect_reviews", 0) + (
                    not rec["spans"]
                )
                for key in ("windows", "split_sentences"):
                    counts[key] = counts.get(key, 0) + rec[key]
                for event in rec["events"]:
                    key = event["kind"]
                    counts[key] = counts.get(key, 0) + 1
            n = index * 10
            if n in PREFIXES:
                rows.append(
                    {
                        "condition": condition,
                        "reviews": n,
                        "aspects_per_review": counts["aspects"] / n,
                        **{
                            key: counts.get(key, 0)
                            for key in (
                                "aspects",
                                "zero_aspect_reviews",
                                "windows",
                                "split_sentences",
                                "absent",
                                "ambiguous",
                                "duplicate_prediction",
                                "malformed",
                                "generation_cap",
                            )
                        },
                    }
                )
    return rows


def scale_and_resource(cases, data):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    title(fig, "Extraction across nested review prefixes")
    for ax, k, name in zip(
        axes,
        ("aspects", "aspects_per_review", "zero_aspect_reviews"),
        ("Recorded spans", "Spans per review", "Reviews with no spans"),
        strict=True,
    ):
        for c, label in CONDITIONS.items():
            rows = [r for r in data if r["condition"] == c]
            ax.plot([r["reviews"] for r in rows], [r[k] for r in rows], marker="o", label=label)
        ax.set_title(name)
        ax.set_xlabel("Source reviews")
        ax.set_xticks(PREFIXES)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    save(
        fig,
        "11-extraction-prefixes",
        data,
        "Aligned InstructABSA aspects and spaCy candidate spans are separate extraction conditions. Counts and yield are not accuracy. Prefixes nest.",
        "Scaria et al. (2024) for the pretrained extractor and Tulkens and van Cranenburgh (2020) for linguistic baseline motivation",
        "Verified extraction shards and Task 10 source-alignment.json",
    )

    scale = []
    for c, (d, _, _, _, _, _) in cases.items():
        run = d["results"]["kmeans"]
        scale.append(
            {
                "condition": c,
                "prefix": 3000,
                "mode": "context_aspect",
                "design": "controlled",
                "observations": d["final_aspects"],
                "fit_seconds": run["fit_seconds"],
                "peak_rss_bytes": run["peak_rss_bytes"],
                **{m: run["metrics"].get(m) for m in METRICS},
                "cluster_sizes": run["metrics"]["cluster_sizes"],
            }
        )
        for prefix in (5000, 10000):
            bundle = load(ROOT / f"scale-{c}-{prefix}/scale.json")
            for mode in ("context_aspect", "review"):
                r = bundle[mode]
                scale.append(
                    {
                        "condition": c,
                        "prefix": prefix,
                        "mode": mode,
                        "design": "fixed_kmeans_sample_diagnostics",
                        "observations": r["observations"],
                        "fit_seconds": r["fit_seconds"],
                        "peak_rss_bytes": r["peak_rss_bytes"],
                        "metric_observations": r["metric_observations"],
                        "source_businesses": r["source_businesses"],
                        "cluster_sizes": r["all_cluster_sizes"],
                        **{m: r["sample_metrics"].get(m) for m in METRICS},
                    }
                )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    title(fig, "Fixed K-Means scale measurements")
    for ax, k, label in zip(
        axes,
        ("observations", "fit_seconds", "peak_rss_bytes"),
        ("Fitted observations", "Fit seconds", "Peak process RSS (MiB)"),
        strict=True,
    ):
        for c, condition in CONDITIONS.items():
            for mode, style in (("context_aspect", "-"), ("review", "--")):
                points = [r for r in scale if (r["condition"], r["mode"]) == (c, mode)]
                ax.plot(
                    [r["prefix"] for r in points],
                    [r[k] / (1024**2 if k == "peak_rss_bytes" else 1) for r in points],
                    linestyle=style,
                    marker="o",
                    color={"instruct": "#207482", "spacy": "#a65c45"}[c],
                    label=condition + " · " + ("context" if mode == "context_aspect" else "review"),
                )
        ax.set_xticks(PREFIXES)
        ax.set_xlabel("Source review prefix")
        ax.set_title(label)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=7)
    save(
        fig,
        "12-scalability",
        scale,
        "The 3,000-review contextual point is the controlled run and later points are fixed-configuration fits. Review-level fits have no 3,000-review point. RSS includes process and sampling differences. Throughput is not extrapolated.",
        "Task 10 fixed-configuration scale convention",
        "comparison.json and scale-*/scale.json",
    )

    rep = [r for r in scale if r["prefix"] != 3000]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, constrained_layout=True)
    title(fig, "Saved contextual and review-level K-Means diagnostics")
    for ax, (c, label) in zip(axes, CONDITIONS.items(), strict=True):
        for mode in ("context_aspect", "review"):
            values = [r for r in rep if (r["condition"], r["mode"]) == (c, mode)]
            ax.plot(
                [r["prefix"] for r in values],
                [r["silhouette"] for r in values],
                marker="o",
                label=mode.replace("_", " "),
            )
        ax.set_xticks([5000, 10000])
        ax.set_xlabel("Source review prefix")
        ax.set_title(label)
        ax.axhline(0, color="#6d7680", linewidth=0.7)
        ax.set_ylim(-0.05, 0.20)
    axes[0].set_ylabel("Sample silhouette")
    axes[0].legend(frameon=False)
    save(
        fig,
        "13-representation-diagnostics",
        rep,
        "Saved sample diagnostics for context-aspect and review-level partitions. These differ in observation unit and sampled rows. No saved aspect-only clustering or controlled representation ablation exists.",
        "Task 08 embedding design and Task 10 scale diagnostics",
        "scale-*/scale.json",
    )

    resource = []
    for c in CONDITIONS:
        ext = load(PREV / f"{c}.json")
        resource.append(
            {
                "condition": c,
                "stage": "extraction",
                "device": ext["device"],
                "new_reviews": 10000,
                "inference_seconds": ext["inference_seconds"],
                "job_seconds": ext["job_seconds"],
                "peak_rss_bytes": ext["peak_rss_bytes"],
                "mps_driver_bytes": ext["mps_max_sampled_driver_bytes"],
            }
        )
        runs = (
            [load(p) for p in sorted(PREV.glob("instruct-embeddings-*.json"))]
            if c == "instruct"
            else [load(PREV / "spacy-embeddings.json")]
        )
        n = sum(x["counts"]["computed_reviews"] for x in runs)
        require(n == 10000, "Embedding invocations double-count or omit computation")
        resource.append(
            {
                "condition": c,
                "stage": "embedding",
                "device": "cpu",
                "new_reviews": n,
                "inference_seconds": sum(x["inference_seconds"] for x in runs),
                "job_seconds": sum(x["job_seconds"] for x in runs),
                "peak_rss_bytes": max(x["peak_rss_bytes"] for x in runs),
                "mps_driver_bytes": 0,
            }
        )
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), constrained_layout=True)
    title(fig, "Measured extraction and embedding resources · 10,000 reviews")
    for ax, field, label in zip(
        axes,
        ("inference_seconds", "rate", "peak_rss_bytes"),
        ("Inference minutes", "New reviews per inference second", "Peak RSS (MiB)"),
        strict=True,
    ):
        for j, c in enumerate(CONDITIONS):
            rows = [r for r in resource if r["condition"] == c]
            for r in rows:
                r["rate"] = r["new_reviews"] / r["inference_seconds"]
            ax.bar(
                np.arange(2) + (j - 0.5) * 0.36,
                [
                    r[field] / ({"inference_seconds": 60, "peak_rss_bytes": 1024**2}.get(field, 1))
                    for r in rows
                ],
                width=0.34,
                label=CONDITIONS[c],
                color={"instruct": "#207482", "spacy": "#a65c45"}[c],
            )
        ax.set_xticks([0, 1], ["Extraction", "Embedding"])
        ax.set_title(label)
    axes[0].legend(frameon=False)
    save(
        fig,
        "14-runtime-throughput-memory",
        resource,
        "Actual inference times and throughput per newly computed review. InstructABSA extraction used MPS. Other stages used CPU. "
        "Embedding invocations are summed by new-review work. Peak RSS is a process maximum; sampled MPS driver bytes are supplied separately in CSV.",
        "Task 10 local resource telemetry and Task 09 hardware design",
        "Task 10 extraction and embedding invocation JSON",
    )
    rows = [
        {
            "condition": c,
            "algorithm": a,
            "fit_seconds": r["fit_seconds"],
            "peak_rss_bytes": r["peak_rss_bytes"],
        }
        for c, (d, *_) in cases.items()
        for a, r in d["results"].items()
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
    title(fig, "Controlled comparison · Fit runtime and worker RSS")
    for ax, k, lab in zip(
        axes, ("fit_seconds", "peak_rss_bytes"), ("Fit seconds", "Peak RSS (MiB)"), strict=True
    ):
        for j, c in enumerate(CONDITIONS):
            lookup = {r["algorithm"]: r for r in rows if r["condition"] == c}
            ax.bar(
                np.arange(6) + (j - 0.5) * 0.33,
                [lookup[a][k] / (1024**2 if k == "peak_rss_bytes" else 1) for a in ALGORITHMS],
                0.31,
                color=[COL[a] for a in ALGORITHMS],
                alpha=(1, 0.48)[j],
                hatch=("", "//")[j],
                label=CONDITIONS[c],
            )
        ticks(ax)
        ax.set_ylabel(lab)
    axes[0].legend(frameon=False)
    save(
        fig,
        "15-clustering-resources",
        rows,
        "Saved final fit durations and worker peak RSS on 3,000 observations per condition. Degenerate outcomes still incurred cost.",
        "Task 10 isolated worker resource measurements",
        "comparison.json",
    )
    return scale


def docs(cases, data, extraction, scale):
    dump_table(OUT / "q2-final-metrics.csv", data)
    dump_table(OUT / "q2-extraction-inventory.csv", extraction)
    dump_table(OUT / "q2-scale-metrics.csv", scale)
    dump_table(
        OUT / "q2-search-attempts.csv",
        [{"condition": c, **a} for c, (d, *_) in cases.items() for a in d["search"]],
    )
    index = [
        "# Task 11 figure index",
        "",
        "All plots were built from verified Task 10 artifacts. Derived diagnostics use existing vectors and labels. "
        "No figure changes a clustering assignment.",
        "",
    ]
    notes = {
        "01": "The coverage penalty reverses the apparent advantage of the principal density fits from ordinary silhouette.",
        "02": "HDBSCAN discards most principal observations and all spaCy observations. Full-coverage approaches offer more predictable browsing.",
        "03": "Conditional stability should be read with shared coverage, especially for density methods. No spaCy density stability replicates were recorded.",
        "04": "The principal DBSCAN solution is strongly imbalanced. Ward and Spectral also include broad groups alongside smaller ones.",
        "05": "The full-coverage solutions have weak central separation and a mix of negative and positive individual silhouettes.",
        "06": "The low-dimensional view exposes overlap. Apparent gaps or overlap in the projection cannot substitute for 384-dimensional metrics.",
        "07": "Use large bubbles to identify broad groups for inspection. A two-topic fit yields only one meaningful distance.",
        "08": "Use high-similarity pairs as candidates for reviewing overlapping themes. Centroid averages hide within-group variation.",
        "09": "Read high-weight contextual tokens beside aspect phrases. Opinion adjectives can explain lexical prominence without defining a service issue.",
        "10": "Broad food and service wording recurs across otherwise different partitions. The eight-aspect parking candidate is deliberately shown at its actual scale.",
        "11": "spaCy emits substantially more spans with fewer empty records. The figure describes yield, with accuracy still unmeasured.",
        "12": "Both fixed configurations reached 10,000 context observations. Timing differences across runs reflect observed machine load as well as fit work.",
        "13": "Scores are small for both representations and the InstructABSA ordering changes with prefix size. The units and scored rows differ.",
        "14": "spaCy extraction costs less per review on the measured machine. The extra candidates increased the total subsequent encoding workload.",
        "15": "Fit cost varies with algorithm and outcome. A degenerate fit still incurs measurable runtime and memory.",
    }
    for n, (stem, caption, method, source) in enumerate(INDEX, 1):
        interpretation = notes[stem[:2]]
        if stem == "10-representative-themes-spacy":
            interpretation = "Food, flavour, place and related broad terms dominate. The degenerate density partitions contribute no candidate group to this figure."
        index += [
            f"## Figure {n}. {stem[3:].replace('-', ' ').capitalize()}",
            "",
            caption,
            "",
            interpretation,
            "",
            f"Methodological basis — {method}. [Research references](../../results/task11/q2-research-references.md)",
            "",
            f"Source artifacts — {source}. See [source map](../../results/task11/q2-methodology.md).",
            "",
            " · ".join(f"[{ext.upper()}]({stem}.{ext})" for ext in ("pdf", "svg", "png", "csv")),
            "",
        ]
    index += [
        "## Unavailable figures",
        "",
        "Ward merge children, merge ordering and linkage heights were not retained in Task 10. A dendrogram "
        "would require reconstructing a hierarchy, so no dendrogram was generated.",
        "",
        "Aspect-only vectors were saved without corresponding clustering results. The representation-diagnostics figure covers the two "
        "recorded representations and makes no statement about controlled representation superiority.",
    ]
    (FIG / "figure-index.md").write_text("\n".join(index) + "\n")
    print(f"Rendered {len(INDEX)} figure sets and verified 12 saved partitions")


def main():
    cases = {c: read_condition(c) for c in CONDITIONS}
    data = metric_rows(cases)
    extraction = inventories()
    main_panels(cases, data)
    semantic(cases)
    scale = scale_and_resource(cases, extraction)
    docs(cases, data, extraction, scale)


if __name__ == "__main__":
    main()
