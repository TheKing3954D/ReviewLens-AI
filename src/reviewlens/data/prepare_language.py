"""Local language triage worksheets. Detector predictions are suggestions only."""

from collections import Counter
import csv
import random
import re

from langdetect import DetectorFactory, LangDetectException, detect_langs

NON_LATIN = re.compile(r"[\u0370-\u052f\u0590-\u08ff\u0900-\u0dff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
LATIN = re.compile(r"[a-zA-Z]")
UNUSUAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd\u200b\u202a-\u202e]")


class LanguageAudit:
    def __init__(self, seed, uniform, targeted):
        self.seed = seed
        self.rng = random.Random(seed)
        self.limits = {"uniform": uniform, "very_short": targeted, "unusual_format": targeted,
                       "possible_mixed_scripts": targeted}
        self.frames = Counter()
        self.samples = {name: [] for name in self.limits}

    def add(self, review_id, business_id, text, words):
        self.consider("uniform", review_id, business_id, text)
        if not self.limits["very_short"]:
            return
        if words < 10:
            self.consider("very_short", review_id, business_id, text)
        if "\n\n" in text or UNUSUAL.search(text):
            self.consider("unusual_format", review_id, business_id, text)
        if NON_LATIN.search(text) and LATIN.search(text):
            self.consider("possible_mixed_scripts", review_id, business_id, text)

    def consider(self, name, review_id, business_id, text):
        limit = self.limits[name]
        self.frames[name] += 1
        sample = self.samples[name]
        index = len(sample) if len(sample) < limit else self.rng.randrange(self.frames[name])
        if index < limit:
            item = (review_id, business_id, text[:4000], len(text) > 4000)
            if index == len(sample):
                sample.append(item)
            else:
                sample[index] = item

    def write(self, path, train_businesses):
        DetectorFactory.seed = self.seed
        items = {}
        for frame, sample in self.samples.items():
            for review_id, business_id, text, truncated in sample:
                if review_id not in items:
                    try:
                        labels = detect_langs(text)
                        top = labels[0]
                    except (LangDetectException, IndexError):
                        top = None
                    items[review_id] = (top, truncated, business_id, [])
                items[review_id][3].append(frame)

        uniform = Counter()
        targeted = Counter()
        worksheet_rows = 0
        with path.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(("review_id", "audit_frames", "detector_label", "detector_score",
                             "detector_input_truncated", "manual_label", "manual_notes"))
            for review_id, (top, truncated, business_id, frames) in sorted(items.items()):
                label, score = (top.lang, top.prob) if top else ("undetermined", None)
                if "uniform" in frames:
                    uniform[label] += 1
                    uniform["below_0.90"] += score is not None and score < 0.90
                if label not in ("en", "undetermined"):
                    frames.append("predicted_non_english")
                if score is None or score < 0.90:
                    frames.append("low_confidence_or_undetermined")
                if business_id not in train_businesses:
                    continue
                worksheet_rows += 1
                targeted.update(frames)
                writer.writerow((review_id, "|".join(frames), label, score, truncated, "", ""))
        return {
            "seed": self.seed, "reservoir_frame_sizes": dict(self.frames),
            "uniform_predictions": dict(uniform), "uniform_rows": len(self.samples["uniform"]),
            "worksheet_frame_counts": dict(targeted), "worksheet_rows": worksheet_rows,
            "worksheet_scope": "training businesses only",
            "manual_annotation_status": "pending", "automatic_exclusions": 0,
        }
