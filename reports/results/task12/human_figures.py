"""Generate Q3 human figures only from matching genuine completed responses."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reviewlens.explain.human_analysis import analyse, checked, CONDITIONS
from reviewlens.explain.study import STUDY
from technical import FIG, save


def render(source):
    rows, incomplete = checked(source, STUDY)
    result = analyse(rows, incomplete)
    assert result["source"] == "genuine" and result["participants_complete"]
    data = [
        {"condition": c, **{k: v for k, v in result["condition"][c].items() if k != "reliability"}}
        for c in CONDITIONS
    ]
    colors = ("#546371", "#237858", "#a34644")
    specs = [
        (
            "13-human-understanding",
            ("understanding_accuracy",),
            ("Model behaviour prediction accuracy",),
        ),
        (
            "14-human-triage",
            ("precision", "recall", "f1"),
            ("Triage precision", "Triage recall", "Triage F1"),
        ),
        (
            "15-human-time-confidence",
            ("median_seconds", "mean_confidence"),
            ("Median trial duration (s)", "Mean triage confidence (%)"),
        ),
    ]
    for stem, fields, labels in specs:
        fig, axes = plt.subplots(
            1, len(fields), figsize=(4.1 * len(fields), 3.6), constrained_layout=True, squeeze=False
        )
        for ax, key, label in zip(axes.flat, fields, labels, strict=True):
            for i, r in enumerate(data):
                if r[key] is not None:
                    ax.bar(i, r[key], color=colors[i])
                else:
                    ax.text(i, 0.1, "Undefined", ha="center", transform=ax.get_xaxis_transform())
            ax.set_xticks(range(3), ("Control", "SHAP", "LIME"))
            ax.set_ylabel(label)
            if key in {"understanding_accuracy", "precision", "recall", "f1"}:
                ax.set_ylim(0, 1)
            if key == "mean_confidence":
                ax.set_ylim(0, 100)
        save(
            fig,
            stem,
            data,
            "Observed values among complete genuine participants in three counterbalanced conditions. "
            "Check the analysis report for dependency-aware primary intervals and missingness.",
            "Hase & Bansal (2020); Poursabzi-Sangdeh et al. (2021)",
        )
    with (FIG / "human-figure-index.md").open("w") as f:
        f.write("# Genuine human evaluation figures\n\n")
        for stem, _, _ in specs:
            f.write(
                f"- {stem} · "
                + " · ".join(
                    f"[{ext.upper()}]({stem}.{ext})" for ext in ("pdf", "svg", "png", "csv")
                )
                + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("genuine_export", type=Path)
    render(parser.parse_args().genuine_export)
