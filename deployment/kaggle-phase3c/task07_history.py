"""Verify training-state metadata and render aggregate audit figures."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from recovery import atomic_json, require, sha
from task07_audit import REPORT, RESTORED, read


def history():
    training = read(RESTORED / "training.json")
    pointer = read(RESTORED / "latest.json")
    path = RESTORED / pointer["directory"] / "checkpoint.pt"
    require(sha(path) == pointer["sha256"], "Optimizer checkpoint checksum mismatch.")
    # The frozen artifact uses NumPy scalars for some metric values. Keep the
    # restricted PyTorch loader and permit only the required NumPy scalar types.
    require(
        set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
        <= {"numpy.dtype", "numpy._core.multiarray.scalar"},
        "Unexpected serialized types.",
    )
    with torch.serialization.safe_globals(
        [np.dtype, np._core.multiarray.scalar, np.dtypes.Float64DType, np.dtypes.Int64DType]
    ):
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    steps = {int(v["step"]) for v in state["optimizer"]["state"].values()}
    require(
        steps == {12500}
        and state["scheduler"]["last_epoch"] == 12500
        and state["progress"]["epoch"] == 2
        and state["progress"]["step"] == 0
        and state["progress"]["history"] == training["epochs"]
        and state["identity"] == training["identity"],
        "Recovery training history differs.",
    )
    evaluation = read(RESTORED / "comparison.json")
    payload = read(Path("data/interim/phase3c-kaggle-private/manifest.json"))
    result = {
        "training": training,
        "optimizer_updates": 12500,
        "scheduler_configuration": state["scheduler"],
        "optimizer_parameter_groups": [
            {k: v for k, v in group.items() if k != "params"}
            for group in state["optimizer"]["param_groups"]
        ],
        "configured_experiment": payload["configuration"],
        "summed_epoch_training_seconds": sum(row["training_seconds"] for row in training["epochs"]),
        "validation_session_seconds": evaluation["this_session_seconds"],
        "validation_peak_cuda_reserved_bytes": evaluation["peak_cuda_reserved_bytes"],
        "not_in_download": [
            "Kaggle benchmark JSON",
            "per-publication timings and version history",
            "validation truncation counts",
            "exact end-to-end wall time",
        ],
    }
    atomic_json(REPORT / "training-history.json", result)
    return result


def figures(training):
    folder = Path("reports/figures/task07")
    folder.mkdir(parents=True, exist_ok=False)
    with (REPORT / "comparison.csv").open() as f:
        table = list(csv.DictReader(f))
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 140,
        }
    ):
        fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
        for family, color, marker in [
            ("Logistic Regression", "#12647a", "o"),
            ("DistilBERT", "#944522", "s"),
        ]:
            series = [
                (int(r["model"].split()[-1][:-1]), float(r["macro_f1"]))
                for r in table
                if r["model"].startswith(family) and not r["model"].endswith("converged")
            ]
            series.sort()
            ax.plot(*zip(*series), label=family, c=color, marker=marker, lw=2)
        ax.set(
            title="Validation macro-F1 by training cohort",
            xlabel="Training reviews (thousands, log scale)",
            ylabel="Macro-F1",
            xscale="log",
        )
        ax.set_xticks([10, 25, 50, 100, 200], ["10", "25", "50", "100", "200"])
        ax.grid(axis="y", alpha=0.23)
        ax.legend(frameon=False)
        write(fig, folder / "learning-curve")
        epochs = training["training"]["epochs"]
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained")
        for ax, values, title, y, color in [
            (
                axes[0],
                [r["loss"] for r in epochs],
                "Training loss",
                "Mean cross-entropy",
                "#12647a",
            ),
            (
                axes[1],
                [r["selection"]["macro_f1"] for r in epochs],
                "Checkpoint selection",
                "Macro-F1 on 8,192 reviews",
                "#944522",
            ),
        ]:
            ax.plot([1, 2], values, marker="o", lw=2, c=color)
            ax.set(title=title, xlabel="Epoch", ylabel=y, xticks=[1, 2])
            ax.grid(axis="y", alpha=0.23)
        write(fig, folder / "training-history")
        m = read(REPORT / "validation-metrics.json")["models"]["DistilBERT 200k"]
        z = np.array(m["row_normalised_confusion"])
        fig, ax = plt.subplots(figsize=(5.8, 5), layout="constrained")
        image = ax.imshow(z, cmap="Blues", vmin=0, vmax=1)
        for row, col in np.ndindex(z.shape):
            ax.text(
                col,
                row,
                f"{z[row, col]:.1%}",
                ha="center",
                va="center",
                color="white" if z[row, col] > 0.55 else "#182433",
            )
        ax.set(
            title="DistilBERT 200k validation confusion matrix",
            xlabel="Predicted stars",
            ylabel="True stars",
            xticks=range(5),
            yticks=range(5),
            xticklabels=range(1, 6),
            yticklabels=range(1, 6),
        )
        fig.colorbar(image, ax=ax, label="Share of true class")
        write(fig, folder / "confusion")


def write(fig, path):
    for suffix in ("svg", "png"):
        fig.savefig(path.with_suffix("." + suffix), dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    require(not (REPORT / "training-history.json").exists(), "Preserve existing reports.")
    figures(history())
