"""Create vector figures from the frozen authored-demo outputs."""

import csv
from itertools import groupby
import json
from pathlib import Path
import statistics
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reviewlens.explain.phase5 import read, require

RESULT = Path("reports/results/task13b")
FIG = Path("reports/figures/task13b")
NAMES = {"lr": "Logistic Regression", "bert": "DistilBERT"}
PALETTE = {"lr": "#446e95", "bert": "#477c6a"}
INDEX = []
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def save(fig, name, rows, caption):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", format=ext, bbox_inches="tight", dpi=300)
    plt.close(fig)
    with (FIG / f"{name}.json").open("w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1, allow_nan=False)
    INDEX.append((name, caption))


def panel(title, items):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.7), constrained_layout=True)
    fig.suptitle(title, fontsize=13, weight="bold")
    for axrow, r in zip(axes, items, strict=True):
        ax = axrow[0]
        ax.bar(range(1, 6), r["probabilities"], color=PALETTE[r["model"]])
        ax.set(
            ylim=(0, 1),
            xticks=range(1, 6),
            xlabel="Stars",
            ylabel="Probability",
            title=f"{NAMES[r['model']]} · {r['rating']} stars",
        )
        for ax, (method, d) in zip(axrow[1:], r["methods"].items(), strict=True):
            chosen = sorted(d["support"][:2] + d["oppose"][:2], key=lambda v: v["attribution"])
            ax.barh(
                range(len(chosen)),
                [v["attribution"] for v in chosen],
                color=["#198459" if v["attribution"] > 0 else "#b34e46" for v in chosen],
            )
            ax.set_yticks(
                range(len(chosen)),
                [textwrap.shorten(v["phrase"], width=22, placeholder="…") for v in chosen],
            )
            ax.set(title=method.upper(), xlabel=d["output_space"])
            ax.axvline(0, color="#676d72", lw=0.65)
    return fig


def main():
    items = read(RESULT / "unseen-review-explanations.json")
    cohort = read(RESULT / "unseen-review-cohort.json")
    with (RESULT / "behavioural-validation.csv").open() as f:
        tests = list(csv.DictReader(f))
    edits = [r for r in tests if r["comparison"] == "semantic_edit"]
    deletion = [r for r in tests if r["comparison"] == "deletion"]
    groups = {r["id"]: [i for i in items if i["id"] == r["id"]] for r in cohort["reviews"]}
    require(
        len(items) == 60
        and all(len(g) == 2 and all(len(r["methods"]) == 2 for r in g) for g in groups.values()),
        "Case inventory incomplete",
    )
    case_ids = [
        g[0]["id"]
        for _, part in groupby(cohort["reviews"], key=lambda r: r["scenario"])
        if (g := list(part))
    ]
    for case, group in groups.items():
        save(
            panel(f"{case} · {group[0]['scenario'].replace('_', ' ')}", group),
            f"case-{case}",
            group,
            "Authored review probabilities and strongest available supporting and opposing source groups. "
            "Axes use method-specific units. Scenario labels are intentions, not reference ratings.",
        )
    # 1 and 3 use the six preregistered first-in-scenario cases.
    reps = [r for case in case_ids for r in groups[case]]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True, sharey=True)
    for ax, key in zip(axes.flat, case_ids, strict=True):
        for j, r in enumerate(groups[key]):
            ax.bar(
                np.arange(1, 6) + (j - 0.5) * 0.32,
                r["probabilities"],
                0.30,
                color=PALETTE[r["model"]],
                label=NAMES[r["model"]],
            )
        ax.set(
            title=f"{key} · {groups[key][0]['scenario'].replace('_', ' ')}",
            ylim=(0, 1),
            xticks=range(1, 6),
            xlabel="Stars",
            ylabel="Probability",
        )
    axes.flat[0].legend(fontsize=7)
    save(
        fig,
        "01-representative-predictions",
        reps,
        "First preselected review in each authored scenario. Companion case panels present both signed explanations. "
        "Differences do not estimate rating accuracy.",
    )
    save(
        panel("Preselected mixed review · comparison by method and model", groups["auth-16"]),
        "02-shap-lime-comparison",
        groups["auth-16"],
        "Same source review, with separate explanation scales and the predicted class specific to each model.",
    )
    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    for i, key in enumerate(case_ids):
        for j, r in enumerate(groups[key]):
            ax.scatter(
                i + (0.15 if j else -0.15),
                r["rating"],
                s=62,
                color=PALETTE[r["model"]],
                label=NAMES[r["model"]] if i == 0 else None,
            )
    ax.set(
        xticks=range(len(case_ids)),
        xticklabels=case_ids,
        ylabel="Predicted stars",
        ylim=(0.8, 5.3),
        yticks=range(1, 6),
    )
    ax.legend()
    save(
        fig,
        "03-model-comparison",
        reps,
        "Matched authored cases can receive different ratings. "
        "Signed explanations for each model are linked through the individual case panels.",
    )
    fig, axes = plt.subplots(3, 4, figsize=(12, 8), sharey=True, constrained_layout=True)
    for ax, row in zip(axes.flat, edits, strict=True):
        for j, prefix in enumerate(("original", "modified")):
            ax.bar(
                np.arange(1, 6) + (j - 0.5) * 0.33,
                [float(row[f"{prefix}_p{i}"]) for i in range(1, 6)],
                width=0.31,
                color=("#6586a0", "#b06b58")[j],
                label=prefix,
            )
        ax.set(
            ylim=(0, 1), xticks=range(1, 6), title=f"{row['id']} · {row['model']}", xlabel="Stars"
        )
    axes.flat[0].legend(fontsize=7)
    save(
        fig,
        "04-semantic-edits",
        edits,
        "Full frozen-model probability distributions for six preselected edits, each tested "
        "on both models. Direction is judged separately on the argmax rating.",
    )
    keys = [(m, e) for m in NAMES for e in ("shap", "lime")]
    stats = []
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for i, (m, e) in enumerate(keys):
        subset = [r for r in deletion if (r["model"], r["method"]) == (m, e)]
        for j, field in enumerate(("deletion", "random_deletion")):
            y = statistics.mean(float(r[field]) for r in subset)
            ax.bar(
                i + (j - 0.5) * 0.32,
                y,
                0.30,
                label=field.replace("_", " ") if i == 0 else None,
                color=("#3e7880", "#9ba8b0")[j],
            )
            stats.append({"model": m, "method": e, "metric": field, "mean": y})
    ax.set_xticks(range(4), [f"{NAMES[m]} · {e.upper()}" for m, e in keys], rotation=22, ha="right")
    ax.set_ylabel("Mean predicted-class probability drop")
    ax.legend()
    save(
        fig,
        "05-targeted-random",
        stats,
        "Task 12 deletion diagnostics reused on authored reviews at the nominal 20% "
        "source-group level. The three matched random draws use the same rounding.",
    )
    fig, ax = plt.subplots(figsize=(7.5, 3.4), constrained_layout=True)
    agreement = [{"id": r["id"], "model": r["model"], "jaccard": r["top5_jaccard"]} for r in items]
    ax.boxplot([[r["jaccard"] for r in agreement if r["model"] == m] for m in NAMES])
    ax.set(
        xticks=[1, 2],
        xticklabels=list(NAMES.values()),
        ylabel="SHAP–LIME top-group Jaccard",
        ylim=(0, 1.05),
    )
    save(
        fig,
        "06-explanation-agreement",
        agreement,
        "Absolute-rank top-five overlap within each frozen model. For short reviews all available groups may fit in both sets.",
    )
    runtime = [
        {"model": r["model"], "id": r["id"], "method": e, "seconds": d["seconds"]}
        for r in items
        for e, d in r["methods"].items()
    ]
    fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    ax.boxplot([[r["seconds"] for r in runtime if (r["model"], r["method"]) == k] for k in keys])
    ax.set_yscale("log")
    ax.set_xticks(
        range(1, 5), [f"{NAMES[m]} · {e.upper()}" for m, e in keys], rotation=22, ha="right"
    )
    ax.set_ylabel("Explanation seconds (log scale)")
    save(
        fig,
        "07-runtime",
        runtime,
        "Actual explanation-engine time, excluding repeat-seed and deletion probes. "
        "Log scaling accommodates the different costs of linear attributions and transformer inference.",
    )
    failures = [r for r in edits if r["direction_met"] == "False"]
    if failures:
        fig, axes = plt.subplots(
            1,
            len(failures),
            figsize=(5 * len(failures), 3.5),
            squeeze=False,
            constrained_layout=True,
        )
        for ax, r in zip(axes.flat, failures, strict=True):
            for j, prefix in enumerate(("original", "modified")):
                ax.bar(
                    np.arange(1, 6) + (j - 0.5) * 0.34,
                    [float(r[f"{prefix}_p{i}"]) for i in range(1, 6)],
                    0.32,
                    label=prefix,
                    color=("#6586a0", "#b06b58")[j],
                )
            ax.set(
                title=f"{r['id']} · {NAMES[r['model']]}",
                ylim=(0, 1),
                xticks=range(1, 6),
                xlabel="Stars",
                ylabel="Probability",
            )
            ax.legend()
        save(
            fig,
            "08-direction-mismatches",
            failures,
            "All saved argmax direction mismatches. A probability redistribution "
            "can occur even when the predicted star rating does not change.",
        )
    lines = [
        "# Task 13B figure index",
        "",
        "All figures use frozen authored-review results. Green bars support the predicted class and red bars oppose it. "
        "They do not encode customer sentiment. SHAP and LIME scales differ.",
        "",
    ]
    for name, caption in sorted(INDEX, key=lambda p: p[0]):
        lines += [
            f"## {name}",
            "",
            caption,
            "",
            "Sources — [saved explanations](../../results/task13b/unseen-review-explanations.json) · "
            "[behavioural validation](../../results/task13b/behavioural-validation.csv) · "
            "[Task 12 research foundations](../../results/task12/q3-research-references.md)",
            "",
            " · ".join(f"[{fmt.upper()}]({name}.{fmt})" for fmt in ("pdf", "svg", "png", "json")),
            "",
        ]
    (FIG / "figure-index.md").write_text("\n".join(lines))
    print(f"Rendered {len(INDEX)} figure sets")


if __name__ == "__main__":
    main()
