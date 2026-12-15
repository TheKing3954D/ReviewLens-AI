import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from reviewlens.clustering.annotation import Store, validate
from reviewlens.clustering.aspect_metrics import evaluate, partial_matches, span_scores
from reviewlens.clustering.cohort import allocate, open_subset, text_hash
from reviewlens.clustering.extraction import align, sentences, unique_spans
from reviewlens.clustering.pilot import checkpoint


def test_align_source_offsets_and_repeated_mentions():
    text = "🍜 crème brûlée. Crème brûlée and wine list. tea or tea."
    matches = []
    for a, b in sentences(text):
        spans, _ = align("crème brûlée, Crème brûlée, wine list", text, a, b, a, b)
        matches.extend(spans)
    assert [(row["aspect"], text[row["start"] : row["end"]]) for row in matches] == [
        ("crème brûlée", "crème brûlée"),
        ("Crème brûlée", "Crème brûlée"),
        ("wine list", "wine list"),
    ]
    assert matches[0]["start"] == 2
    spans, events = align("tea, tea, nonexistent, , noaspectterm", text, 0, len(text), 0, len(text))
    assert not spans
    assert [row["kind"] for row in events] == [
        "ambiguous",
        "duplicate_prediction",
        "absent",
        "malformed",
        "malformed",
    ]
    assert unique_spans(matches + matches) == matches
    assert align("", "", 0, 0, 0, 0) == align("noaspectterm", "", 0, 0, 0, 0) == ([], [])
    assert (
        align("tea", text, 0, len(text), 0, len(text), capped=True)[1][0]["kind"]
        == "generation_cap"
    )


def test_annotation_unicode_offsets_and_resume(tmp_path):
    text = "🫖\r\ncafe\u0301"
    utf16_prefix = "🫖\r\n".encode("utf-16-le")
    assert len(utf16_prefix) // 2 == 4
    start = len(utf16_prefix.decode("utf-16-le"))
    assert start == 3 and text[start:] == "cafe\u0301"
    row = {"review_id": "r", "text": text, "text_sha256": text_hash(text)}
    db = tmp_path / "progress.db"
    first = Store(db, "manifest", "calibration", "a")
    first.save(row, [[start, len(text)]], "draft", "", 0)
    first.position(4)
    first.db.close()
    restored = Store(db, "manifest", "calibration", "a")
    assert restored.position() == 4
    assert restored.get("r")["spans"] == [[3, 8]]
    with pytest.raises(ValueError, match="Stale"):
        restored.save(row, [[3, 8]], "complete", "", 0)
    assert restored.done() == 0
    assert restored.save(row, [[3, 8]], "complete", "", 1)["done"] == 1
    with pytest.raises(ValueError, match="overlap"):
        validate(text, [[3, 7], [4, 8]], "draft", "")
    with pytest.raises(ValueError, match="explicit"):
        validate("", [], "complete", "")
    assert validate("", [], "none", "") == []
    with pytest.raises(ValueError, match="different"):
        Store(db, "manifest", "evaluation", "a")


def test_metrics_penalise_invalid_and_deduplicate_matching():
    result = span_scores(
        [
            ("r1", [(0, 4), (6, 10)], [(0, 4), (0, 4), (6, 9)], ["absent"]),
            ("r2", [], [], []),
        ],
        elapsed_seconds=2,
    )
    assert result["counts"]["exact_tp"] == 1
    assert result["counts"]["exact_fp"] == 3
    assert result["partial"]["f1"] == pytest.approx(2 / 3)
    assert result["review_macro_f1"] == pytest.approx(2 / 3)
    assert result["coverage"] == 0.5 and result["reviews_per_second"] == 1
    assert len(partial_matches([(0, 4), (2, 6)], [(1, 5)])) == 1


def test_subsets_are_disjoint_and_evaluation_denied_before_io(tmp_path):
    rows = [{"stars": n % 5 + 1, "words": n + 1, "business_id": str(n)} for n in range(24)]
    quotas = {"calibration": 5, "development": 7, "evaluation": 10, "pilot": 2}
    groups = allocate(rows, quotas, 43)
    assert groups == allocate(rows, quotas, 43)
    assert {key: len(value) for key, value in groups.items()} == quotas
    assert len({row["business_id"] for group in groups.values() for row in group}) == 24
    with pytest.raises(ValueError, match="pinned freeze"):
        evaluate(tmp_path, "", "evaluation", tmp_path / "absent", tmp_path / "absent")
    manifest = tmp_path / "manifest.json"
    member = {"review_id": "same", "business_id": "same", "source_row": 1}
    manifest.write_text(
        json.dumps({"subsets": {key: {"members": [member]} for key in ("pilot", "evaluation")}})
    )
    pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="overlap"):
        open_subset(tmp_path, "pilot", pin)


def test_checkpoint_interruption_reuse_and_corruption(tmp_path):
    schema = pa.schema([("id", pa.int64())])
    sentinel = tmp_path / "historical.json"
    sentinel.write_text("original")
    run = tmp_path / "run"
    assert checkpoint(run, 0, "k", schema, lambda: [{"id": 9}]) == ([{"id": 9}], False)

    def interrupted():
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        checkpoint(run, 1, "k2", schema, interrupted)
    assert not (run / "0000001").exists()
    assert checkpoint(run, 0, "k", schema, interrupted) == ([{"id": 9}], True)
    assert sentinel.read_text() == "original"
    pq.write_table(pa.table({"id": [4]}), run / "0000000" / "rows.parquet")
    with pytest.raises(ValueError, match="corrupt"):
        checkpoint(run, 0, "k", schema, interrupted)
