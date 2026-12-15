"""Verify explanation artifacts and render technical results."""

import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
import numpy as np
from scipy.stats import spearmanr

from reviewlens.explain.phase5 import (
    ROOT,
    SEED,
    digest,
    read,
    require,
    sha256_file,
    verify_models,
    write,
)

OUT = Path("reports/results/task12")
FIG = Path("reports/figures/task12")
COMBOS = ("lr-shap", "lr-lime", "bert-shap", "bert-lime")
NAMES = dict(zip(COMBOS, ("LR · SHAP", "LR · LIME", "DistilBERT · SHAP", "DistilBERT · LIME")))
COL = dict(zip(COMBOS, ("#2b7083", "#886193", "#278265", "#aa6252")))
SUPPORT, OPPOSE = "#237858", "#a34644"
INDEX = []


def csv_file(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        out.writeheader()
        out.writerows(rows)


def save(fig, name, rows, caption, source):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    csv_file(FIG / f"{name}.csv", rows)
    INDEX.append({"name": name, "caption": caption, "source": source})


def validated():
    lock = read(ROOT / "locked.json")
    require(verify_models() == lock["models"], "Frozen weights changed")
    require(
        sha256_file(ROOT / "background.json") == lock["background_sha256"]
        and sha256_file(Path("src/reviewlens/explain/phase5.py")) == lock["source_sha256"],
        "Locked explanation inputs changed",
    )
    rows = lock["rows"]
    require(
        len({r["business"] for r in rows}) == len({r["review_id"] for r in rows}) == len(rows),
        "Cohort overlaps",
    )
    expected = set(
        sorted((r["review_id"] for r in rows), key=lambda key: digest([SEED, "stability", key]))[
            :30
        ]
    )
    bg = read(ROOT / "background.json")["mean"]
    bghash = digest(bg)
    from transformers import AutoTokenizer
    from reviewlens.explain.phase5 import MODEL

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    verified = []
    for i, row in enumerate(rows):
        envelope = read(ROOT / "explanations" / f"{i:04}.json")
        item = envelope["data"]
        require(
            envelope["key"] == digest([row, lock["config"], bghash, lock["source_sha256"]])
            and envelope["sha256"] == digest(item)
            and item["review_id"] == row["review_id"],
            "Result mismatch",
        )
        ids = item["spans"]
        require(
            ids
            and all(0 <= a < b <= item["visible_end"] <= len(row["text"]) for a, b in ids)
            and all(b <= c for (_, b), (c, _) in zip(ids, ids[1:])),
            "Invalid source group offsets",
        )
        source_offsets = tokenizer(
            row["text"], max_length=256, truncation=True, return_offsets_mapping=True
        )["offset_mapping"]
        require(
            [list(pair) for pair in source_offsets] == item["token_offsets"],
            "Pinned tokenizer independently returned different source offsets",
        )
        for a, b in item["token_offsets"]:
            require(
                0 <= a <= b <= item["visible_end"]
                and (a == b or any(l < b and r > a for l, r in ids)),
                "Token offsets do not reconcile",
            )
        for name, r in item["records"].items():
            m, method = name.split("-")
            require(
                r["class_index"] == row[m] - 1
                and len(r["weights"]) == len(ids)
                and np.isfinite(r["weights"]).all()
                and ("repeat_weights" in r) == (row["review_id"] in expected),
                "Explanation target/sampling mismatch",
            )
            if method == "shap":
                residual = np.asarray(r.get("unmapped_and_absent", [0] * 5))
                err = np.max(
                    np.abs(
                        np.asarray(r["full"])
                        - np.asarray(r["baseline"])
                        - np.asarray(r["weights"]).sum(0)
                        - residual
                    )
                )
                require(
                    np.isclose(err, r["additivity_error"], atol=1e-12) and err < 1e-7,
                    "Additivity error",
                )
        require(set(item["records"]) == set(COMBOS), "Missing explanation combination")
        verified.append((row, item))
    return lock, verified


def top(a, k=5):
    return set(sorted(range(len(a)), key=lambda i: (-abs(a[i]), i))[:k])


def agreement(a, b):
    aa, bb = top(a), top(b)
    shared = aa & bb
    signed = [i for i in shared if a[i] != 0 and b[i] != 0]
    return {
        "top_jaccard": len(shared) / len(aa | bb),
        "direction_agreement": float(np.mean([np.sign(a[i]) == np.sign(b[i]) for i in signed]))
        if signed
        else None,
        "rank_rho": float(spearmanr(np.abs(a), np.abs(b)).statistic)
        if len(a) > 1 and np.ptp(np.abs(a)) > 0 and np.ptp(np.abs(b)) > 0
        else None,
    }


def evaluate(records):
    review_metrics = []
    stability = []
    paired = []
    curves = []
    for row, item in records:
        groups = item["records"]
        for name, r in groups.items():
            model, method = name.split("-")
            target = r["class_index"]
            # In the stored curve, index 1 is the predeclared 20% point.
            f = r["faithfulness"][1]
            values = np.asarray(r["weights"])[:, target]
            metric = {
                "id": row["review_id"],
                "combination": name,
                "prediction": row[model],
                "truth": row["stars"],
                "error": abs(row[model] - row["stars"]),
                "truncated": item["truncated"],
                "seconds": r["seconds"],
                "evaluations": r["evaluations"],
                "diagnostic_evaluations": r["faithfulness_evaluations"],
                "peak_rss_bytes": item["peak_rss_bytes"],
                "sampled_mps_bytes": item["sampled_mps_bytes"],
                "fidelity": r["fidelity"][target] if method == "lime" else None,
                "local_abs_error": abs(r["full"][target] - r["local_full"][target])
                if method == "lime"
                else None,
                "additivity_error": r.get("additivity_error"),
                "positive_groups": int((values > 0).sum()),
                "negative_groups": int((values < 0).sum()),
                "deletion_gain": f["deletion"] - f["random_deletion"],
                **f,
            }
            review_metrics.append(metric)
            for point in r["faithfulness"]:
                curves.append({"id": row["review_id"], "combination": name, **point})
            for i, repeat in enumerate(r.get("repeat_weights", []), 1):
                stability.append(
                    {
                        "id": row["review_id"],
                        "combination": name,
                        "repeat": i,
                        **agreement(values, np.asarray(repeat)[:, target]),
                    }
                )
        for a, b in (
            ("lr-shap", "lr-lime"),
            ("bert-shap", "bert-lime"),
            ("lr-shap", "bert-shap"),
            ("lr-lime", "bert-lime"),
        ):
            aa, bb = groups[a], groups[b]
            if aa["class_index"] != bb["class_index"]:
                continue
            paired.append(
                {
                    "id": row["review_id"],
                    "pair": a + " vs " + b,
                    "target": aa["class_index"] + 1,
                    **agreement(
                        np.asarray(aa["weights"])[:, aa["class_index"]],
                        np.asarray(bb["weights"])[:, bb["class_index"]],
                    ),
                }
            )
    return review_metrics, stability, paired, curves


def stats(x):
    a = np.asarray([z for z in x if z is not None], float)
    return (
        {
            "n": len(a),
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "p05": float(np.quantile(a, 0.05)),
            "p95": float(np.quantile(a, 0.95)),
        }
        if len(a)
        else {"n": 0}
    )


def summaries(rows, stability, paired):
    numeric = (
        "deletion",
        "random_deletion",
        "deletion_gain",
        "sufficiency_gap",
        "retention_probability",
        "random_retention_probability",
        "changed",
        "random_change_rate",
        "seconds",
        "evaluations",
        "diagnostic_evaluations",
        "fidelity",
        "local_abs_error",
        "additivity_error",
        "positive_groups",
        "negative_groups",
    )
    result = {}
    for key in COMBOS:
        panel = [r for r in rows if r["combination"] == key]
        metrics = {name: stats([r[name] for r in panel]) for name in numeric}
        reps = [r for r in stability if r["combination"] == key]
        result[key] = {
            "reviews": len(panel),
            "metrics": metrics,
            "stability": {
                name: stats([r[name] for r in reps])
                for name in ("top_jaccard", "rank_rho", "direction_agreement")
            },
        }
    pair_stats = {}
    for pair in sorted({p["pair"] for p in paired}):
        panel = [r for r in paired if r["pair"] == pair]
        pair_stats[pair] = {
            name: stats([r[name] for r in panel])
            for name in ("top_jaccard", "rank_rho", "direction_agreement")
        }
    rng = np.random.default_rng(SEED)
    contrast = []
    for model in ("lr", "bert"):
        partitions = [
            {r["id"]: r for r in rows if r["combination"] == model + "-" + method}
            for method in ("shap", "lime")
        ]
        ids = sorted(partitions[0])
        require(ids == sorted(partitions[1]), "Unpaired explanation cohort")
        sample = rng.integers(0, len(ids), (4000, len(ids)))
        for metric in ("deletion", "deletion_gain", "sufficiency_gap", "changed"):
            d = np.array(
                [float(partitions[0][i][metric]) - float(partitions[1][i][metric]) for i in ids]
            )
            contrast.append(
                {
                    "model": model,
                    "metric": metric,
                    "delta_shap_minus_lime": float(d.mean()),
                    "ci95": np.quantile(d[sample].mean(axis=1), [0.025, 0.975]).tolist(),
                }
            )
    return result, pair_stats, contrast


def figure(name, rows, caption, source, fields, ylabels):
    fig, axes = plt.subplots(
        1, len(fields), figsize=(4.4 * len(fields), 3.6), constrained_layout=True, squeeze=False
    )
    for ax, field, label in zip(axes.flat, fields, ylabels, strict=True):
        for i, key in enumerate(COMBOS):
            values = [r[field] for r in rows if r["combination"] == key and r[field] is not None]
            if values:
                bp = ax.boxplot(
                    values, positions=[i], showfliers=False, widths=0.55, patch_artist=True
                )
                bp["boxes"][0].set_facecolor(COL[key])
                bp["boxes"][0].set_alpha(0.68)
        ax.set_xticks(range(4), [NAMES[k] for k in COMBOS], rotation=25, ha="right")
        ax.set_ylabel(label)
        ax.axhline(0, color="#9da5ad", lw=0.65)
        ax.grid(axis="y", alpha=0.2)
    save(fig, name, rows, caption, source)


def text_figure(name, row, item, method):
    key = "bert-" + method
    r = item["records"][key]
    w = np.asarray(r["weights"])[:, r["class_index"]]
    selected = top(w, 6)
    entries = []
    for i, (a, b) in enumerate(item["spans"]):
        entries.append(
            {
                "start": a,
                "end": b,
                "text": row["text"][a:b],
                "weight": float(w[i]),
                "highlight": i in selected,
                "truth": row["stars"],
                "prediction": row["bert"],
            }
        )
    lines = []
    for group in entries:
        for token in group["text"].split():
            lines.append(
                (
                    token,
                    (SUPPORT if group["weight"] > 0 else OPPOSE)
                    if group["highlight"] and group["weight"]
                    else None,
                )
            )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.set_axis_off()
    ax.set_title(
        f"Saved DistilBERT {method.upper()} · predicted {row['bert']}, reference {row['stars']}",
        loc="left",
    )
    x, y = 0.01, 0.92
    font = FontProperties(family="DejaVu Sans", size=9)
    for word, color in lines:
        width = (TextPath((0, 0), word, prop=font).get_extents().width + 5) / 570
        if x + width > 0.98:
            x = 0.01
            y -= 0.082
        if y < 0.12:
            ax.text(
                0.01,
                0.08,
                "Displayed excerpt ends here; the CSV retains all source groups.",
                transform=ax.transAxes,
                fontsize=8,
            )
            break
        if color:
            ax.add_patch(
                Rectangle(
                    (x - 0.002, y - 0.019),
                    width - 0.004,
                    0.048,
                    transform=ax.transAxes,
                    color=color,
                    alpha=0.18,
                )
            )
        ax.text(x, y, word, transform=ax.transAxes, fontsize=9, va="center")
        x += width
    ax.text(
        0.01,
        0.015,
        "Green supports the shown class. Red opposes it. Only the six strongest source groups are highlighted.",
        transform=ax.transAxes,
        fontsize=8,
    )
    save(
        fig,
        name,
        entries,
        "Observed text explanation with a fixed six-group highlight budget. "
        "Colour encodes the signed class attribution. The reference is displayed here for research reporting only.",
        "Lundberg & Lee (2017) for SHAP; Ribeiro et al. (2016) for LIME, implemented with the pinned text masker",
    )


def render(records, metrics, stability, paired, curves):
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )
    severe = min(
        (pair for pair in records if abs(pair[0]["bert"] - pair[0]["stars"]) >= 2),
        key=lambda pair: (len(pair[0]["text"]) < 35, len(pair[0]["text"]), pair[0]["review_id"]),
    )
    correct = min(
        (pair for pair in records if pair[0]["bert"] == pair[0]["stars"]),
        key=lambda pair: (len(pair[0]["text"]) < 35, len(pair[0]["text"]), pair[0]["review_id"]),
    )
    row, item = severe
    text_figure("01-shap-text", row, item, "shap")
    text_figure("02-lime-text", row, item, "lime")
    for method, n in (("shap", 3), ("lime", 4)):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), constrained_layout=True)
        rows = []
        for ax, model in zip(axes, ("lr", "bert"), strict=True):
            r = item["records"][model + "-" + method]
            target = r["class_index"]
            w = np.asarray(r["weights"])[:, target]
            chosen = sorted(top(w, 6), key=lambda i: w[i])
            for pos, i in enumerate(chosen):
                a, b = item["spans"][i]
                phrase = row["text"][a:b].strip().replace("\n", " ")
                rows.append(
                    {
                        "combination": model + "-" + method,
                        "start": a,
                        "end": b,
                        "text": phrase,
                        "weight": float(w[i]),
                        "space": r["output_space"],
                    }
                )
                ax.barh(pos, float(w[i]), color=SUPPORT if w[i] > 0 else OPPOSE)
            ax.set_yticks(
                range(len(chosen)),
                [
                    (row["text"][slice(*item["spans"][i])].strip().replace("\n", " "))[:36]
                    for i in chosen
                ],
            )
            ax.set_xlabel(r["output_space"])
            ax.set_title(NAMES[model + "-" + method])
            ax.axvline(0, color="#697279", lw=0.7)
        save(
            fig,
            f"{n:02}-{method}-signed-features",
            rows,
            "Most influential signed source groups for the matched severe DistilBERT error example. "
            "Each panel explains its own predicted class. Raw magnitudes have method- and model-specific semantics.",
            "Lundberg & Lee (2017) or Ribeiro et al. (2016)",
        )
    strata = []
    for name in COMBOS:
        for label, status in (
            ("correct", lambda r: r["error"] == 0),
            ("incorrect", lambda r: r["error"] > 0),
        ):
            x = [r for r in metrics if r["combination"] == name and status(r)]
            strata.append(
                {
                    "combination": name,
                    "category": label,
                    "n": len(x),
                    "deletion": float(np.mean([r["deletion"] for r in x])),
                }
            )
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    for i, row in enumerate(strata):
        ax.bar(
            i,
            row["deletion"],
            color=COL[row["combination"]],
            alpha=1 if row["category"] == "correct" else 0.47,
        )
    ax.set_xticks(
        range(8),
        [NAMES[r["combination"]] + "\n" + r["category"] for r in strata],
        rotation=24,
        ha="right",
    )
    ax.set_ylabel("Mean 20% deletion probability drop")
    ax.axhline(0, color="#727982", lw=0.7)
    save(
        fig,
        "05-correct-versus-incorrect",
        strata,
        "Deletion diagnostic by observed correctness. Differences are conditional on the deliberately balanced cohort.",
        "DeYoung et al. (2020), rationale erasure adaptation",
    )
    text_figure("06-correct-reference-example", *correct, "shap")
    figure(
        "07-faithfulness",
        metrics,
        "Distribution of predicted-class probability changes at the nominal 20% unit fraction. "
        "Compare targeted deletion to its per-review random reference; a smaller sufficiency gap retains more confidence.",
        "DeYoung et al. (2020)",
        ("deletion_gain", "sufficiency_gap"),
        ("Targeted − random deletion", "Sufficiency gap"),
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 6.7), sharex=True, sharey=True, constrained_layout=True
    )
    long = []
    for ax, name in zip(axes.flat, COMBOS, strict=True):
        for field, style, label in (
            ("deletion", "-", "Targeted deletion drop"),
            ("random_deletion", "--", "Random deletion drop"),
            ("retention_probability", "-", "Targeted retained probability"),
            ("random_retention_probability", "--", "Random retained probability"),
        ):
            points = []
            for frac in (0.1, 0.2, 0.4, 0.6, 1.0):
                items = [
                    r
                    for r in curves
                    if r["combination"] == name and r["requested_fraction"] == frac
                ]
                points.append(
                    {
                        "combination": name,
                        "nominal_fraction": frac,
                        "series": field,
                        "value": float(np.mean([r[field] for r in items])),
                    }
                )
            long.extend(points)
            ax.plot(
                [p["nominal_fraction"] for p in points],
                [p["value"] for p in points],
                linestyle=style,
                marker="o",
                color="#327f6c" if "retention" in field else "#305a97",
                label=label,
            )
        ax.set_title(NAMES[name])
        ax.axhline(0, color="#adb5bd", lw=0.6)
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel("Nominal fraction of visible source groups")
    fig.supylabel("Predicted-class probability or change")
    save(
        fig,
        "08-deletion-retention",
        long,
        "Mean predicted-class probability drops and retained probabilities. "
        "Rank groups by support, then average three random comparisons. Integer group counts round up.",
        "DeYoung et al. (2020)",
    )
    figure(
        "09-stability",
        stability,
        "Top-5 Jaccard and Spearman agreement across the two additional seeds per stability review. "
        "Linear SHAP is deterministic; that result does not test robustness to edited input.",
        "Lundberg & Lee (2017); Ribeiro et al. (2016)",
        ("top_jaccard", "rank_rho"),
        ("Top-5 Jaccard", "Absolute-rank Spearman ρ"),
    )
    for mode, n in (("method", 10), ("model", 11)):
        groups = [
            r
            for r in paired
            if (r["pair"].split("-")[0] == r["pair"].split(" vs ")[1].split("-")[0])
            == (mode == "method")
        ]
        key = sorted({r["pair"] for r in groups})
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
        for ax, field in zip(axes, ("top_jaccard", "direction_agreement"), strict=True):
            vals = [
                [r[field] for r in groups if r["pair"] == k and r[field] is not None] for k in key
            ]
            ax.boxplot(vals, showfliers=False)
            ax.set_xticks(range(1, len(key) + 1), key, rotation=18, ha="right")
            ax.set_ylabel(field.replace("_", " "))
            ax.set_ylim(0, 1.04)
        save(
            fig,
            f"{n:02}-{mode}-agreement",
            groups,
            "Agreement uses shared source groups. Across models, "
            "only records with the same explained rating are included. Agreement is descriptive.",
            "ReviewLens common-unit comparison informed by SHAP and LIME",
        )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    memory = []
    for ax, field, lab in zip(
        axes[:2],
        ("seconds", "evaluations"),
        ("Time per explanation (s)", "Unique model inputs"),
        strict=True,
    ):
        for i, key in enumerate(COMBOS):
            vals = [r[field] for r in metrics if r["combination"] == key]
            box = ax.boxplot(vals, positions=[i], widths=0.52, showfliers=False, patch_artist=True)
            box["boxes"][0].set_facecolor(COL[key])
        ax.set_xticks(range(4), [NAMES[k] for k in COMBOS], rotation=24, ha="right")
        ax.set_ylabel(lab)
    for i, stage in enumerate(("Benchmark", "Main")):
        snapshots = (
            [read(path)["data"] for path in (ROOT / "benchmark").glob("*.json")]
            if i == 0
            else [item for _, item in records]
        )
        for j, (key, label, color) in enumerate(
            (
                ("peak_rss_bytes", "Peak process RSS", "#2b7083"),
                ("sampled_mps_bytes", "Peak sampled Metal driver", "#aa6252"),
            )
        ):
            value = max(r[key] or 0 for r in snapshots) / 1024**2
            memory.append({"stage": stage, "memory_metric": label, "memory_mib": value})
            axes[2].bar(
                i + (j - 0.5) * 0.36, value, 0.35, color=color, label=label if i == 0 else None
            )
    axes[2].set_xticks((0, 1), ("Benchmark", "Main"))
    axes[2].set_ylabel("Shared process memory (MiB)")
    axes[2].legend(fontsize=7, frameon=False)
    save(
        fig,
        "12-computational-cost",
        metrics + memory,
        "Inference calls are deduplicated inputs per explanation. Timing excludes separate faithfulness probes. "
        "Memory belongs to the shared run and is not attributed to each method. RSS and post-explanation Metal "
        "driver allocation are distinct measurements.",
        "Task 12 measured local execution",
    )


def main():
    started = perf_counter()
    lock, records = validated()
    metrics, stability, pairs, curves = evaluate(records)
    summary, paired, contrasts = summaries(metrics, stability, pairs)
    csv_file(OUT / "q3-technical-metrics.csv", metrics)
    csv_file(OUT / "q3-stability.csv", stability)
    csv_file(OUT / "q3-agreement.csv", pairs)
    csv_file(OUT / "q3-faithfulness-curves.csv", curves)
    telemetry = [
        json.loads(s)
        for s in (ROOT / "telemetry.jsonl").read_text().splitlines()
        if s.endswith("}")
    ]
    dims = {
        model: {
            k: dict(Counter(fn(row) for row, _ in records))
            for k, fn in (
                ("predicted", lambda r: r[model]),
                ("error", lambda r: min(2, abs(r["stars"] - r[model]))),
                (
                    "confidence",
                    lambda r: (
                        "low"
                        if max(r[model + "_prob"]) < 0.60
                        else "middle"
                        if max(r[model + "_prob"]) < 0.80
                        else "high"
                    ),
                ),
            )
        }
        for model in ("lr", "bert")
    }
    pilot = [read(p)["data"] for p in sorted((ROOT / "benchmark").glob("*.json"))]
    require(len(pilot) == 10, "Incomplete benchmark evidence")
    for key in COMBOS:
        entries = [r["records"][key] for r in pilot]
        dims[key] = {
            "benchmark_seconds": stats([r["seconds"] for r in entries]),
            "benchmark_unique_model_inputs": stats([r["evaluations"] for r in entries]),
            "benchmark_inputs_per_second": sum(r["evaluations"] for r in entries)
            / sum(r["seconds"] for r in entries),
        }
    report = {
        "review_count": len(records),
        "successful_explanations": len(metrics),
        "truth": dict(Counter(r["stars"] for r, _ in records)),
        "lengths": dict(
            Counter(
                "short" if r["words"] < 50 else "medium" if r["words"] < 120 else "long"
                for r, _ in records
            )
        ),
        "sampling": dims,
        "high_confidence_errors": {
            m: sum(abs(r["stars"] - r[m]) > 0 and max(r[m + "_prob"]) >= 0.8 for r, _ in records)
            for m in ("lr", "bert")
        },
        "truncated": sum(x["truncated"] for _, x in records),
        "summary": summary,
        "agreement": paired,
        "paired": contrasts,
        "peak_rss_bytes": max(x["peak_rss_bytes"] for _, x in records),
        "sampled_mps_bytes": max((x["sampled_mps_bytes"] or 0) for _, x in records),
        "benchmark_peak_rss_bytes": max(x["peak_rss_bytes"] for x in pilot),
        "benchmark_mps_bytes": max(x["sampled_mps_bytes"] or 0 for x in pilot),
        "sampled_swap_bytes": stats([r.get("swap_bytes") for r in telemetry]),
        "verified_locked_sha256": sha256_file(ROOT / "locked.json"),
    }
    write(OUT / "technical-summary.json", report)
    render(records, metrics, stability, pairs, curves)
    lines = [
        "# Q3 figure index",
        "",
        "Figures use saved validation outputs. Example text and source groups are private research data. "
        "Human figures remain pending genuine study responses.",
        "",
    ]
    for i, item in enumerate(INDEX, 1):
        stem = item["name"]
        lines.extend(
            [
                f"## Figure {i}. {stem[3:].replace('-', ' ').capitalize()}",
                "",
                item["caption"],
                "",
                item["source"]
                + ". [Reference details](../../results/task12/q3-research-references.md)",
                "",
                " · ".join(
                    f"[{ext.upper()}]({stem}.{ext})" for ext in ("pdf", "svg", "png", "csv")
                ),
                "",
            ]
        )
    (FIG / "figure-index.md").write_text("\n".join(lines))
    print(
        f"Verified {len(metrics)} explanations and generated {len(INDEX)} technical figure sets in {perf_counter() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
