"""Download helpers for private explorer output."""

import csv
import io
import json
import zipfile

from .explorer import markup

CSS = """<style>.review{white-space:pre-wrap;line-height:1.9;overflow-wrap:anywhere}
mark.support{background:#d8f3e7;color:#14563e;border-bottom:2px solid #198459}
mark.oppose{background:#ffe2de;color:#742d2a;border-bottom:2px solid #b34e46}
.tail{color:#686d74;background:#f2f3f5}</style>"""


def csv_bytes(rows):
    f = io.StringIO(newline="")
    if not rows:
        return b""
    writer = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: (
                    "'" + v
                    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                )
                for k, v in row.items()
            }
        )
    return f.getvalue().encode("utf-8")


def attribution_rows(items):
    return [
        {
            "id": item["id"],
            "model": item["model"],
            "method": method,
            "rating": item["rating"],
            "output_space": detail["output_space"],
            **group,
        }
        for item in items
        if "error" not in item
        for method, detail in item["methods"].items()
        for group in detail["source_groups"]
    ]


def prediction_rows(items):
    return [
        {
            "id": r["id"],
            "model": r["model"],
            "status": r.get("error", "ok"),
            **(
                {}
                if "error" in r
                else {
                    "rating": r["rating"],
                    "predicted_probability": r["predicted_probability"],
                    "inference_seconds": r["inference_seconds"],
                    "truncated": r["truncated"],
                    **{f"p{i}": p for i, p in enumerate(r["probabilities"], 1)},
                }
            ),
        }
        for r in items
    ]


def visualizations(items):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for index, r in enumerate(items, 1):
            if "error" in r:
                continue
            for label, detail in r["methods"].items():
                view = markup(
                    r["text"],
                    detail["support"] + detail["oppose"],
                    r["visible_end"],
                    r["truncated"],
                )
                z.writestr(
                    f"{index:03}-{label}.html",
                    f"<!doctype html><meta charset=utf-8>{CSS}"
                    f"<h1>{label.upper()} · {r['rating']} stars</h1>"
                    "<p>Green supports and red opposes the selected model rating.</p>" + view,
                )
    return out.getvalue()


def exports(items):
    return {
        "Predictions CSV": ("predictions.csv", csv_bytes(prediction_rows(items)), "text/csv"),
        "Explanations JSON": (
            "explanations.json",
            json.dumps(items, ensure_ascii=False, allow_nan=False).encode(),
            "application/json",
        ),
        "Attributions CSV": ("attributions.csv", csv_bytes(attribution_rows(items)), "text/csv"),
        "Review visualisations ZIP": (
            "visualisations.zip",
            visualizations(items),
            "application/zip",
        ),
    }


def resume_batch(folder, items, model):
    """Read and retry only missing items from a previously bound private directory."""
    from .phase5 import digest, read, require

    saved = {}
    for i, (rid, text) in enumerate(items):
        path = folder / f"{i:03}.json"
        if path.exists():
            entry = read(path)
            result = entry["result"]
            require(
                entry["sha256"] == digest(result)
                and result["id"] == rid
                and result["model"] == model
                and result.get("text", text) == text,
                "Batch checkpoint failed integrity check",
            )
            saved[i] = result
    return saved


def complete_batch(folder, items, model, predict):
    """Yield each committed outcome, atomically preserving earlier work on interruption."""
    from .phase5 import digest, write

    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    saved = resume_batch(folder, items, model)
    for i, (rid, text) in enumerate(items):
        if i in saved:
            continue
        try:
            result = {"id": rid, **predict(text)}
        except (ValueError, RuntimeError) as exc:
            result = {"id": rid, "model": model, "error": str(exc)}
        write(folder / f"{i:03}.json", {"result": result, "sha256": digest(result)})
        yield i, result
