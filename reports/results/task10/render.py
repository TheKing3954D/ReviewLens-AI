"""Render verified Task 10 aggregates without including raw review text."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

import numpy as np

from reviewlens.clustering.compare4c import ALGORITHMS, read_shards
from reviewlens.clustering.cohort import require
from reviewlens.clustering.pilot import peak_bytes


NAMES = dict(
    zip(
        ALGORITHMS,
        ("K-Means", "Ward", "DBSCAN", "HDBSCAN", "Diagonal GMM", "Spectral"),
        strict=True,
    )
)


def inventory(root, condition, prefix):
    counts = Counter()
    for extraction, _ in read_shards(root / condition, prefix):
        for row in extraction.to_pylist():
            counts.update(
                reviews=1,
                spans=len(row["spans"]),
                no_spans=not row["spans"],
                windows=row["windows"],
                split_sentences=row["split_sentences"],
            )
            counts.update(event["kind"] for event in row["events"])
    if (root / f"{condition}-embeddings" / f"{prefix // 10 - 1:07}" / "receipt.json").exists():
        for (extraction, _), (embedding, _) in zip(
            read_shards(root / condition, prefix),
            read_shards(root / f"{condition}-embeddings", prefix),
            strict=True,
        ):
            reviews = extraction.to_pylist()
            expected = []
            for row in reviews:
                key = (row["review_id"], row["text_sha256"])
                expected.append((*key, "review", None, None))
                for span in row["spans"]:
                    for mode in ("aspect", "context"):
                        expected.append((*key, mode, span["start"], span["end"]))
            observed = embedding.select(
                ["review_id", "text_sha256", "mode", "start", "end"]
            ).to_pylist()
            require(
                expected == [tuple(record.values()) for record in observed],
                "Embedding identities/order differ from the source",
            )
            array = embedding["embedding"].combine_chunks().values.to_numpy().reshape((-1, 384))
            require(
                np.isfinite(array).all()
                and np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5),
                "Non-finite or unnormalised embedding",
            )
            counts.update("embedding_" + record["mode"] for record in observed)
    return dict(counts)


def plots(comparison, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    values = comparison["results"]
    positions = np.arange(len(ALGORITHMS))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.4), constrained_layout=True)
    label = {"instruct": "InstructABSA", "spacy": "spaCy"}[comparison["condition"]]
    fig.suptitle(
        f"{label} condition · {comparison['final_aspects']:,} shared aspect observations",
        fontsize=12,
        weight="bold",
    )
    fields = (
        ("silhouette", "Assigned-only", "#497990"),
        ("adjusted_silhouette", "Noise adjusted", "#c7764a"),
    )
    for i, (metric, label, color) in enumerate(fields):
        y = [values[name].get("metrics", {}).get(metric) for name in ALGORITHMS]
        left.bar(
            positions + (i - 0.5) * 0.36,
            [np.nan if a is None else a for a in y],
            width=0.34,
            label=label,
            color=color,
        )
    left.axhline(0, color="#667078", linewidth=0.65)
    left.set_ylabel("Euclidean silhouette")
    left.legend(frameon=False, loc="best")
    right.bar(
        positions,
        [values[name].get("metrics", {}).get("coverage", np.nan) for name in ALGORITHMS],
        color="#40866e",
        width=0.56,
    )
    right.axhline(
        0.8, color="#637482", linestyle="--", linewidth=0.8, label="Discovery coverage threshold"
    )
    right.legend(frameon=False, loc="lower left")
    right.set_ylim(0, 1.05)
    right.set_ylabel("Assigned fraction")
    for ax in (left, right):
        ax.set_xticks(positions, [NAMES[name] for name in ALGORITHMS], rotation=30, ha="right")
        ax.grid(axis="y", color="#eceff1", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.savefig(out / f"{comparison['condition']}-coverage-and-silhouette.pdf")
    fig.savefig(out / f"{comparison['condition']}-coverage-and-silhouette.png", dpi=300)
    plt.close(fig)


def table(comparison, out):
    rows = []
    for name in ALGORITHMS:
        snapshot = comparison["results"][name]
        data = snapshot.get("metrics", {})
        repeats = [
            r["assigned_ari"]
            for r in snapshot.get("stability", [])
            if r["kind"] == "business" and r.get("assigned_ari") is not None
        ]
        rows.append(
            {
                "algorithm": NAMES[name],
                "status": snapshot.get("status", snapshot.get("preflight")),
                **{
                    key: data.get(key)
                    for key in (
                        "clusters",
                        "coverage",
                        "silhouette",
                        "adjusted_silhouette",
                        "davies_bouldin",
                        "calinski_harabasz",
                        "dbcv",
                    )
                },
                "business_ari_median": statistics.median(repeats) if repeats else None,
                "fit_seconds": snapshot.get("fit_seconds"),
                "peak_rss_bytes": snapshot.get("peak_rss_bytes"),
            }
        )
    with (out / f"{comparison['condition']}-metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def inspection(comparison_root, out, condition):
    raw = json.loads((comparison_root / "themes-private.json").read_text())
    lines = [
        f"# Human theme inspection · {condition} condition",
        "",
        "These labels were proposed from observed cluster contents. Review wording, coherence, "
        "business diversity, overlap and sentiment dominance. Open the private JSON for source contexts.",
        "",
        "| Algorithm | Cluster | Aspects | Businesses | Automatic label |",
        "|---|---:|---:|---:|---|",
    ]
    for name, descriptions in raw.items():
        for entry in sorted(descriptions, key=lambda d: (-d["aspects"], d["cluster"]))[:2]:
            title = entry["automatic_label"].replace("|", "/").replace("\n", " ").replace("\r", " ")
            lines.append(
                f"| {NAMES[name]} | {entry['cluster']} | {entry['aspects']} | {entry['businesses']} | {title} |"
            )
    lines += [
        "",
        "For each of these clusters, skim the three representative contexts from distinct businesses. "
        "Mark coherent, mixed or ambiguous, propose clearer wording if useful, and note a possible split "
        "or overlap. This is a brief theme review rather than aspect-span annotation.",
        "",
        f"Private file: `{comparison_root / 'themes-private.json'}`",
        "",
    ]
    (out / f"{condition}-theme-inspection.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/task10"))
    parser.add_argument("--out", type=Path, default=Path("reports/results/task10"))
    args = parser.parse_args()
    summary = {}
    for condition in ("instruct", "spacy"):
        for prefix in (3000, 5000, 10000):
            path = args.root / condition / f"{prefix // 10 - 1:07}" / "receipt.json"
            if path.exists():
                summary[f"{condition}-{prefix}"] = inventory(args.root, condition, prefix)
        root = args.root / f"compare-{condition}-3000"
        compare = root / "comparison.json"
        if compare.exists() and (root / "themes-private.json").exists():
            comparison = json.loads(compare.read_text())
            plots(comparison, args.out)
            table(comparison, args.out)
            inspection(root, args.out, condition)
    print(json.dumps({"prefixes": summary, "inventory_peak_rss_bytes": peak_bytes()}, indent=2))
