"""Local single-review inference and Task 12 explanation adapter."""

import csv
import html
import io
from time import perf_counter

import numpy as np
from scipy.special import softmax

from .phase5 import (
    Instance,
    Models,
    ROOT,
    SEED,
    diagnose,
    digest,
    lime,
    read,
    require,
    sha256_file,
    shap_linear,
    shap_permutations,
    verify_models,
)

MAX_TEXT = 16000
MAX_BATCH = 20


class Explorer:
    def __init__(self, device="cpu"):
        lock = read(ROOT / "locked.json")
        require(
            verify_models() == lock["models"]
            and sha256_file(ROOT / "background.json") == lock["background_sha256"]
            and sha256_file(__import__("pathlib").Path(__file__).with_name("phase5.py"))
            == lock["source_sha256"],
            "Task 12 frozen inputs changed",
        )
        self.models = Models(device)
        self.background = read(ROOT / "background.json")["mean"]
        self.config = {**lock["config"], "device": device}

    def analyse(self, text, model, methods=("shap", "lime"), *, diagnostics=False):
        require(
            isinstance(text, str) and text.strip() and len(text) <= MAX_TEXT,
            "Enter 1–16,000 characters of review text",
        )
        require(
            model in ("lr", "bert")
            and set(methods) <= {"shap", "lime"}
            and len(set(methods)) == len(methods),
            "Unknown model or explanation selection",
        )
        instance = Instance(self.models, {"text": text}, self.config["features"])
        started = perf_counter()
        full = np.ones((1, instance.n), bool)
        p = instance.predict(model, full, probabilities=True)[0]
        elapsed = perf_counter() - started
        require(
            p.shape == (5,) and np.isfinite(p).all() and np.isclose(p.sum(), 1) and (p >= 0).all(),
            "Invalid frozen model probability distribution",
        )
        cls = int(p.argmax())
        output = {
            "text": text,
            "model": model,
            "rating": cls + 1,
            "probabilities": p.tolist(),
            "predicted_probability": float(p[cls]),
            "inference_seconds": elapsed,
            "visible_end": instance.end,
            "truncated": instance.truncated,
            "methods": {},
        }
        for method in methods:
            started = perf_counter()
            seed = int(digest([SEED, "explorer", text, model, method])[:8], 16)
            if method == "shap":
                r = (
                    shap_linear(instance, self.background)
                    if model == "lr"
                    else shap_permutations(instance, model, seed, self.config["permutations"])
                )
                baseline = np.asarray(r["baseline"])
                residual = np.asarray(r.get("unmapped_and_absent", [0] * 5))
                err = float(
                    np.max(
                        np.abs(
                            np.asarray(r["full"])
                            - baseline
                            - np.asarray(r["weights"]).sum(0)
                            - residual
                        )
                    )
                )
                explained = softmax(r["full"])
                metric = {
                    "additivity_error": err,
                    "baseline": float(baseline[cls]),
                    "unmapped_or_absent": float(residual[cls]),
                }
                require(err < 1e-7, "SHAP additivity failed")
            else:
                r = lime(instance, model, seed, self.config["lime_samples"])
                explained = np.asarray(r["full"])
                metric = {
                    "weighted_r2": r["fidelity"][cls],
                    "local_full_probability": r["local_full"][cls],
                    "baseline": r["baseline"][cls],
                }
            require(
                int(explained.argmax()) == cls and np.allclose(explained, p, atol=3e-4),
                "Explanation does not correspond to the model prediction",
            )
            values = []
            for (a, b), w in zip(instance.spans, np.asarray(r["weights"])[:, cls], strict=True):
                require(0 <= a < b <= instance.end and np.isfinite(w), "Invalid attribution")
                values.append({"start": a, "end": b, "phrase": text[a:b], "attribution": float(w)})
            supports = sorted(
                (v for v in values if v["attribution"] > 0),
                key=lambda v: (-v["attribution"], v["start"]),
            )[:5]
            opposes = sorted(
                (v for v in values if v["attribution"] < 0),
                key=lambda v: (v["attribution"], v["start"]),
            )[:5]
            detail = {
                "rating": cls + 1,
                "source_groups": values,
                "support": supports,
                "oppose": opposes,
                "summary": summary(supports, opposes, cls + 1),
                "output_space": r["output_space"],
                "seconds": perf_counter() - started,
                "seed": seed,
                "unique_inputs": r["evaluations"],
                **metric,
            }
            if diagnostics:
                detail["faithfulness"], detail["diagnostic_inputs"] = diagnose(
                    instance, model, r, cls, seed
                )
                weights = np.asarray(r["weights"])[:, cls]
                stability = []
                for offset in (1, 2):
                    if method == "shap" and model == "lr":
                        again = weights
                    else:
                        repeat = (
                            shap_permutations(
                                instance, model, seed + offset, self.config["permutations"]
                            )
                            if method == "shap"
                            else lime(instance, model, seed + offset, self.config["lime_samples"])
                        )
                        again = np.asarray(repeat["weights"])[:, cls]
                    stability.append(overlap(weights, again))
                detail["stability_top5_jaccard"] = stability
            output["methods"][method] = detail
        output["configuration"] = dict(self.config)
        if len(methods) == 2:
            output["top5_jaccard"] = overlap(
                *[
                    [s["attribution"] for s in output["methods"][m]["source_groups"]]
                    for m in ("shap", "lime")
                ]
            )
        return output


def overlap(left, right):
    def leading(weights):
        return set(sorted(range(len(weights)), key=lambda i: (-abs(weights[i]), i))[:5])

    a, b = map(leading, (left, right))
    return len(a & b) / len(a | b) if a | b else None


def summary(support, oppose, rating):
    parts = []
    for verb, records in (("supports", support), ("opposes", oppose)):
        phrases = [f"“{row['phrase']}”" for row in records[:2]]
        parts.append(
            f"Text that {verb} the model’s {rating}-star rating: "
            + ("; ".join(phrases) if phrases else "none shown")
        )
    return ". ".join(parts) + ". These are model attributions, not verified customer issues."


def markup(text, rows, visible_end, truncated):
    start = 0
    parts = []
    for r in sorted(rows, key=lambda x: x["start"]):
        a, b = r["start"], r["end"]
        require(start <= a < b <= visible_end and text[a:b] == r["phrase"], "Invalid highlight")
        sign = "support" if r["attribution"] > 0 else "oppose"
        parts.extend(
            (html.escape(text[start:a]), f'<mark class="{sign}">{html.escape(text[a:b])}</mark>')
        )
        start = b
    parts.append(html.escape(text[start:visible_end]))
    if truncated:
        parts.append(
            '<span class="tail"> [End of explained input] '
            + html.escape(text[visible_end:])
            + "</span>"
        )
    else:
        parts.append(html.escape(text[visible_end:]))
    return '<div class="review">' + "".join(parts) + "</div>"


def parse_batch(payload):
    require(len(payload) <= MAX_BATCH * MAX_TEXT * 4 + 4096, "CSV exceeds upload limit")
    rows = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    require(rows.fieldnames == ["id", "text"], "CSV must have exactly id,text headers")
    items = []
    used = set()
    for r in rows:
        require(
            len(items) < MAX_BATCH and None not in r and r.get("id") and r.get("text") is not None,
            "Invalid CSV row or over 20 reviews",
        )
        key = r["id"].strip()
        require(
            key and len(key) <= 100 and key not in used,
            "Review identifiers must be unique and nonblank",
        )
        require(r["text"].strip() and len(r["text"]) <= MAX_TEXT, "Invalid review text")
        items.append((key, r["text"]))
        used.add(key)
    require(items, "CSV is empty")
    return items
