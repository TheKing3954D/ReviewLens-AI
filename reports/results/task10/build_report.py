"""Build a technical report from completed and independently verified Task 10 artifacts."""

from pathlib import Path
import json
import statistics

from render import inventory, plots, table, inspection
from reviewlens.clustering.compare4c import ALGORITHMS, write_json
from reviewlens.clustering.cohort import sha256_file

ROOT = Path("artifacts/task10")
OUT = Path("reports/results/task10")


def load(path):
    return json.loads(path.read_text()) if path.exists() and path.stat().st_size else None


def value(scores, key):
    number = scores.get(key)
    return "—" if number is None else f"{number:.3f}"


def build():
    info = load(ROOT / "input/manifest.json")
    lines = [
        "# Task 10 · Automated aspect discovery and clustering",
        "",
        "RQ2 compares methods for discovering customer experience themes from a shared set of contextual "
        "aspect embeddings. The original RQ2 asks how effectively K-Means, agglomerative clustering, DBSCAN, "
        "HDBSCAN, Gaussian mixtures, and spectral clustering group review embeddings by service issue and "
        "provide evidence about customer intent. The pretrained extraction condition is principal. The "
        "linguistic condition provides a separate comparison on different aspect observations.",
        "",
        "[Prospective amendment](protocol.md) · [Research sources and benchmark access](research-foundations.md) "
        "· [Reproduction commands](reproduce.md) · [Execution conventions](execution-conventions.md)",
        "",
        "No external benchmark score is reported. Accessible official archive links redirected to META-SHARE "
        "login, and several catalogue links timed out. Yelp calibration remains exploratory. No new human "
        "aspect annotation was required. The held-out rating test and supervised models remained outside this work.",
        "",
        "## Extraction and embedding inventory",
        "",
        f"The locked review Parquet SHA-256 is `{info['reviews_sha256']}`. All prefixes preserve the Phase 2 ranked "
        "order and one review per business. The control draws exclude the 350 annotation businesses using "
        "manifest identity metadata.",
        "",
        "| Condition | Reviews | Aspects | Zero spans | Windows | Long-window splits | Ambiguous | Absent | Duplicate | Malformed | Output cap | Context vectors | Aspect vectors | Review vectors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in ("instruct", "spacy"):
        for prefix in (3000, 5000, 10000):
            end = ROOT / condition / f"{prefix // 10 - 1:07}" / "receipt.json"
            if not end.exists():
                lines.append(f"| {condition} | {prefix:,} pending |" + " — |" * 12)
                continue
            numbers = inventory(ROOT, condition, prefix)
            fields = (
                "reviews",
                "spans",
                "no_spans",
                "windows",
                "split_sentences",
                "ambiguous",
                "absent",
                "duplicate_prediction",
                "malformed",
                "generation_cap",
                "embedding_context",
                "embedding_aspect",
                "embedding_review",
            )
            lines.append(
                f"| {condition} | "
                + " | ".join(
                    f"{numbers[k]:,}"
                    if k in numbers
                    else ("—" if k.startswith("embedding_") else "0")
                    for k in fields
                )
                + " |"
            )
    lines += [
        "",
        "InstructABSA used `kevinscaria/ate_tk-instruct-base-def-pos-restaurants` at "
        "`5ae9b3b9cf62fca81156cdb8a5c98c516e3d2ea5`. The encoder was "
        "`sentence-transformers/all-MiniLM-L6-v2` at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. "
        "The separate linguistic extractor used spaCy 3.8.11 with en_core_web_sm 3.8.0. "
        "The two extractors persisted source "
        "span positions, sentence context and review and business links. MiniLM uses masked mean pooling, "
        "L2 normalization and a 256-token limit. Review vectors aggregate fixed-length chunks. No dimensionality "
        "reduction entered clustering. Zero input truncation is claimed only where processing kept windows and "
        "diagnostics, with over-limit sentences split and caps reported as applicable.",
        "",
        "### Runtime and peak process memory",
        "",
    ]
    for name in (
        "spacy",
        "instruct",
        "spacy-embeddings",
        "instruct-embeddings-3000",
        "instruct-embeddings-5000",
        "instruct-embeddings-10000",
    ):
        result = load(OUT / f"{name}.json")
        if result:
            lines.append(
                f"- {name} verified {result['counts']['reviews']:,} reviews, computed "
                f"{result['counts']['computed_reviews']:,} during this invocation, took "
                f"{result['job_seconds']:.1f} s and peaked at "
                f"{result['peak_rss_bytes'] / 1024**2:.0f} MiB RSS. Compressed Parquet occupied "
                f"{result['checkpoint_bytes'] / 1024**2:.1f} MiB at completion."
                + (
                    f" Measured inference throughput was {result['reviews_per_second']:.2f} reviews/s."
                    if result["reviews_per_second"]
                    else ""
                )
                + (
                    f" Post-batch MPS driver allocations peaked at "
                    f"{result['mps_max_sampled_driver_bytes'] / 1024**2:.0f} MiB."
                    if result["mps_max_sampled_driver_bytes"]
                    else ""
                )
            )
    chunks = [
        doc
        for path in sorted(OUT.glob("instruct-embeddings-*.json"))
        if (doc := load(path)) is not None
    ]
    if chunks:
        inferred = sum(x["counts"]["computed_reviews"] for x in chunks)
        total_seconds = sum(x["inference_seconds"] for x in chunks)
        if total_seconds:
            lines.append(
                f"- Including intermediate prefetch and resume invocations, the principal encoder performed "
                f"{inferred:,} review computations in {total_seconds:.1f} inference seconds "
                f"({inferred / total_seconds:.2f} reviews/s)."
            )
    telemetry = ROOT / "telemetry.jsonl"
    if telemetry.exists():
        samples = [
            json.loads(line) for line in telemetry.read_text().splitlines() if line.endswith("}")
        ]
        swaps = [r["swap_bytes"] for r in samples if r.get("swap_bytes") is not None]
        disk = [r["disk_free_bytes"] for r in samples if "disk_free_bytes" in r]
        if swaps and disk:
            lines.append(
                f"- Sampled system swap ranged from {min(swaps) / 1024**3:.2f} to {max(swaps) / 1024**3:.2f} "
                f"GiB. Minimum observed free disk was {min(disk) / 1024**3:.1f} GiB. The exposure of MPS "
                "memory through RSS is limited, so see the invocation's sampled MPS counters separately."
            )
    for condition in ("instruct", "spacy"):
        root = ROOT / f"compare-{condition}-3000"
        comparison = load(root / "comparison.json")
        lines += ["", f"## Controlled comparison · {condition}", ""]
        if not comparison:
            lines += [
                "Pending the validated 3,000-review embedding prefix and completed comparison."
            ]
            continue
        plots(comparison, OUT)
        table(comparison, OUT)
        themes_path = root / "themes-private.json"
        if themes_path.exists():
            inspection(root, OUT, condition)
        inputs = load(root / "inputs.json")
        intersection = comparison["intersection"]
        if any(entry.get("status") == "all_noise" for entry in comparison["results"].values()):
            intersection = 0
        lines += [
            f"Discovery used {comparison['discovery_aspects']:,} aspects. The final fit used "
            f"{comparison['final_aspects']:,} common aspects from {inputs['final_businesses']:,} businesses. "
            f"The intersection assigned by all six contained {intersection:,} aspect rows. "
            "Silhouette and DBCV differ in their geometry and treatment of noise. Adjusted silhouette charges "
            "every unassigned item a value of −1.",
            "",
            "| Method | Status | Clusters | Coverage | Silhouette | Adjusted | DB | CH | DBCV | Median business ARI | Fit s |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name in ALGORITHMS:
            entry = comparison["results"][name]
            scores = entry.get("metrics", {})
            aris = [
                r["assigned_ari"]
                for r in entry.get("stability", [])
                if r["kind"] == "business" and r.get("assigned_ari") is not None
            ]
            cells = [
                name,
                entry.get("status", entry.get("preflight", "missing")),
                str(scores.get("clusters", "—")),
            ]
            cells.extend(
                value(scores, k)
                for k in (
                    "coverage",
                    "silhouette",
                    "adjusted_silhouette",
                    "davies_bouldin",
                    "calinski_harabasz",
                    "dbcv",
                )
            )
            cells.extend(
                (f"{statistics.median(aris):.3f}" if aris else "—", value(entry, "fit_seconds"))
            )
            lines.append("| " + " | ".join(cells) + " |")
        n = len(comparison["search"])
        valid = sum(item["status"] == "ok" for item in comparison["search"])
        lines += [
            "",
            f"The discovery grid retained {n} attempts, including {n - valid} failures or degenerate "
            "results. JSON records every attempted setting, cluster sizes, seed and business resampling "
            "results, shared intersection metrics and resource measurements. The preflight gate ran Ward and "
            "Spectral separately before full-size fits.",
            f"[Metrics table]({condition}-metrics.csv) · [Coverage and silhouette figure]"
            f"({condition}-coverage-and-silhouette.pdf) · "
            f"[Human inspection]({condition}-theme-inspection.md)",
            "",
        ]
        if themes_path.exists():
            raw = load(themes_path)
            lines += [
                "The most prevalent candidate groups for brief human inspection include the following. "
                "Labels were derived from observed phrases and remain provisional.",
                "",
            ]
            for name, groups in raw.items():
                if not groups:
                    continue
                group = max(groups, key=lambda g: g["aspects"])
                label = group["automatic_label"].replace("\n", " ").replace("\r", " ")
                lines.append(
                    f"- {name}, group {group['cluster']} counted {group['aspects']} aspects from "
                    f"{group['businesses']} businesses. Automatic label: {label}."
                )
    lines += ["", "## Larger analyses", ""]
    for condition in ("instruct", "spacy"):
        for prefix in (5000, 10000):
            sc = load(ROOT / f"scale-{condition}-{prefix}/scale.json")
            if sc:
                lines.append(
                    f"- {condition} at {prefix:,} reviews. Fixed K-Means processed "
                    f"{sc['context_aspect']['observations']:,} contextual aspects and "
                    f"{sc['review']['observations']:,} review vectors as distinct units. "
                    "Sample-based metrics are diagnostic."
                )
    lines += [
        "",
        "At roughly two pretrained reviews/s, 25,000 and 200,000 reviews would take about 3.5 h "
        "and 27.8 h respectively before embedding and validation. This is an extrapolation from local "
        "throughput, with costs sensitive to review length. Expanded targets also exceed the training "
        "business count at 25,000 and need a separately specified multi-review-per-business policy.",
        "",
        "## Limits and interpretation",
        "",
        "Extraction counts indicate processing and candidate yield. They do not measure target accuracy. "
        "Themes describe the selected spans and embedding geometry, with potential bias toward frequent "
        "or opinion-rich expressions. Conditioning each comparison on an identical aspect cohort prevents "
        "observation differences between its six methods. Different extractors and review-level vectors have "
        "different units. Compare them qualitatively. Interpret low silhouette or business-level stability as "
        "evidence about separability, with clearly documented coverage. Validate automatic labels by brief "
        "human inspection before using them as research conclusions. No universal winner follows from a "
        "single measure. No expanded 25,000–200,000 cohort was launched.",
        "",
        "[Controlled interpretation](interpretation.md) · [Tests](test-results.txt) · "
        "[Artifact integrity check](integrity-result.json) · [Source alignment check](source-alignment.json)",
        "",
    ]
    (OUT / "technical-report.md").write_text("\n".join(lines))
    entries = {}
    for relative in (
        "input",
        "instruct",
        "spacy",
        "instruct-embeddings",
        "spacy-embeddings",
        "compare-instruct-3000",
        "compare-spacy-3000",
        "scale-instruct-5000",
        "scale-instruct-10000",
        "scale-spacy-5000",
        "scale-spacy-10000",
    ):
        for path in sorted((ROOT / relative).rglob("*")):
            if path.is_file() and not any(part.startswith("tmp") for part in path.parts):
                if path.suffix == ".parquet" and path.with_name("receipt.json").exists():
                    expected = load(path.with_name("receipt.json"))["sha256"]
                else:
                    expected = sha256_file(path)
                entries[str(path.relative_to(ROOT))] = expected
    write_json(
        ROOT / "artifact-manifest.json",
        {"files": entries, "protocol_sha256": sha256_file(OUT / "protocol.md")},
    )


if __name__ == "__main__":
    build()
