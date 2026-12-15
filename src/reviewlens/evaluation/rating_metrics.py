"""Bounded confusion-matrix metrics for five ordinal ratings."""

import numpy as np

CLASSES = (1, 2, 3, 4, 5)
LENGTH_LABELS = ("1–9", "10–49", "50–99", "100–199", "200+")
VOLUME_LABELS = ("1–19", "20–49", "50–99", "100–199", "200+")


def length_band(words):
    return LENGTH_LABELS[np.searchsorted((10, 50, 100, 200), words, side="right")]


def volume_band(reviews):
    return VOLUME_LABELS[np.searchsorted((20, 50, 100, 200), reviews, side="right")]


def confusion(actual, predicted):
    actual = np.asarray(actual, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)
    if (
        actual.ndim != 1
        or actual.shape != predicted.shape
        or np.any((actual < 1) | (actual > 5) | (predicted < 1) | (predicted > 5))
    ):
        raise ValueError("Expected equally sized vectors of star ratings from 1 to 5.")
    return np.bincount((actual - 1) * 5 + predicted - 1, minlength=25).reshape(5, 5)


def safe_divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def scores(matrix):
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    hits = matrix.diagonal()
    total = int(actual.sum())
    precision = safe_divide(hits, predicted)
    recall = safe_divide(hits, actual)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    distance = np.abs(np.subtract.outer(CLASSES, CLASSES))
    return {
        "reviews": total,
        "accuracy": float(hits.sum() / total) if total else None,
        "macro_f1": float(f1.mean()) if total else None,
        "weighted_f1": float(np.dot(f1, actual) / total) if total else None,
        "ordinal_mae": float((matrix * distance).sum() / total) if total else None,
        "per_class": {
            str(k): {
                "precision": p,
                "recall": r,
                "f1": f,
                "support": int(n),
                "error_rate": 1 - r if n else None,
            }
            for k, p, r, f, n in zip(CLASSES, precision, recall, f1, actual, strict=True)
        },
        "prediction_distribution": dict(zip(map(str, CLASSES), predicted.tolist(), strict=True)),
        "truth_distribution": dict(zip(map(str, CLASSES), actual.tolist(), strict=True)),
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
        "adjacent_errors": int(matrix[distance == 1].sum()),
        "larger_errors": int(matrix[distance > 1].sum()),
    }
