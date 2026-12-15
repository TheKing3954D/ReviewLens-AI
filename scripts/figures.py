"""Rebuild the README panels from aggregate results without loading a model."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
BLUE, TEAL = "#244b78", "#008477"


def rows(name):
    with (ROOT / "metrics" / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def panel(titles):
    fig, axes = plt.subplots(1, len(titles), figsize=(4.5 * len(titles), 3.7), layout="constrained")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", weight="bold", pad=16, color="#18334f")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=9)
        ax.grid(axis="y", color="#e1e9ee")
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=180)
    plt.close(fig)


def main():
    fig, (trend, metrics, errors, classes) = panel(
        [
            "Macro-F1 by training size",
            "Matched 200k · %",
            "Absolute error · reviews (log)",
            "F1 by true rating",
        ]
    )
    for i, (name, color) in enumerate([("Logistic Regression", BLUE), ("DistilBERT", TEAL)]):
        series = [
            r
            for r in rows("comparison")
            if r["model"].startswith(name) and r["model"].endswith("k")
        ]
        trend.plot(
            [int(r["model"].split()[-1][:-1]) for r in series],
            [float(r["macro_f1"]) for r in series],
            "o-",
            label=name,
            color=color,
        )
        trend.set_xscale("log")
        trend.set_xticks([10, 25, 50, 100, 200], ["10k", "25k", "50k", "100k", "200k"])
        trend.legend(frameon=False, fontsize=9)
        vals = [
            100 * float(series[-1][k]) for k in ("macro_f1", "accuracy", "within_one_star_accuracy")
        ]
        metrics.bar(np.arange(3) + 0.36 * (i - 0.5), vals, width=0.36, color=color)
        metrics.set_xticks(range(3), ["Macro-F1", "Exact", "Within ±1"])
        for ax, file, field, offset in [
            (errors, "error-distance", "reviews", 0),
            (classes, "per-class", "f1", 1),
        ]:
            values = [float(r[field]) for r in rows(file) if r["model"] == name + " 200k"]
            ax.bar(np.arange(5) + offset + 0.36 * (i - 0.5), values, width=0.36, color=color)
            ax.set_xlabel("Stars")
    errors.set_yscale("log")
    save(fig, "ratings")
    for file, name, keys, titles in [
        (
            "clustering",
            "themes",
            ["coverage", "silhouette"],
            ["Assigned fraction", "Silhouette on assigned points"],
        ),
        (
            "q3-technical-summary",
            "explanations",
            ["baseline_adjusted_deletion_pp", "repeat_top5_jaccard", "mean_seconds"],
            [
                "Deletion above random · pp",
                "Repeat top-five Jaccard",
                "Mean seconds per explanation",
            ],
        ),
    ]:
        data = [r for r in rows(file) if r.get("condition", "instruct") == "instruct"]
        labels = [
            r.get("algorithm", r.get("combination")).replace("bert", "BERT").upper() for r in data
        ]
        fig, axes = panel(titles)
        for ax, k in zip(axes, keys, strict=True):
            bars = ax.bar(
                labels,
                [float(r[k]) for r in data],
                color=[TEAL if label == "KMEANS" or "LIME" in label else BLUE for label in labels],
            )
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=8)
            ax.tick_params(axis="x", labelrotation=30)
            ax.margins(y=0.18)
        save(fig, name)


if __name__ == "__main__":
    main()
