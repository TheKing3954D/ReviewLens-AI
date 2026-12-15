import csv
import hashlib
import io
import json
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from reviewlens.data.inspect_archive import REVIEW, BudgetReached
from reviewlens.data.prepare_archive import MASTER, run
from reviewlens.data.prepare_splits import allocate, nested_ranks
from reviewlens.data.profile_archive import archive_identity


@pytest.fixture
def inputs(tmp_path):
    source_text = "Don't change THIS! 🍽️\n\nDeux paragraphes."
    business = {"a": True, "b": True, "c": True, "d": True, "outside": False}
    rows = [
        ("a", "r1", 5, source_text),
        ("a", "r2", 5, source_text),
        ("a", "r3", 2, "A distinct review"),
        ("b", "r4", 3, "cross business"),
        ("c", "r5", 3, "cross business"),
        ("c", "r6", 3, "Same conflict"),
        ("c", "r7", 2, "Same conflict"),
        ("b", "r8", 4, "Another review"),
        ("c", "r9", 1, "A new review"),
        ("d", "r10", 1, "Different wording"),
        ("d", "repeated", 2, "First ID conflict"),
        ("a", "repeated", 1, "Second ID conflict"),
        ("d", "invalid", 8, "bad rating"),
        ("d", "blank", 4, "  "),
        ("outside", "scope", 5, "eligible elsewhere"),
        ("unknown", "unlinked", 4, "unknown"),
    ]
    payload = (
        b"".join(
            json.dumps(
                {
                    "review_id": review,
                    "business_id": key,
                    "user_id": "shared-user" if number < 10 else "other",
                    "stars": stars,
                    "text": text,
                    "date": "invalid" if review == "r1" else "2020-02-29 12:00:00",
                }
            ).encode()
            + b"\n"
            for number, (key, review, stars, text) in enumerate(rows)
        )
        + b"invalid-json\n"
    )
    archive = tmp_path / "fixture.tar"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo(REVIEW)
        member.size = len(payload)
        tar.addfile(member, io.BytesIO(payload))
    lookup = tmp_path / "lookup.parquet"
    pq.write_table(
        pa.table({"business_id": list(business), "restaurant_eligible": list(business.values())}),
        lookup,
    )
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "population_scope": "complete_target_members",
                "reconciliation": {"counts": True},
                "archive_identity": archive_identity(archive),
                "business": {"counts": {"unique_business_ids": 5, "restaurant": 4}},
                "review": {"counts": {"records": 17}, "join_counts": {"restaurant": 14}},
            }
        )
    )
    return archive, profile, lookup, source_text


def test_complete_preparation_integrity(inputs, tmp_path):
    archive, profile, lookup, source_text = inputs
    out = tmp_path / "result"
    report = run(
        archive,
        profile,
        lookup,
        out,
        batch_size=2,
        uniform=4,
        targeted=1,
        q1_sizes=(1, 2, 5),
        q2_sizes=(1, 2, 4),
    )
    assert report["counts"] == {
        "source_lines": 17,
        "restaurant_linked": 14,
        "outside_restaurant_scope": 1,
        "source_unlinked_or_invalid": 2,
        "restaurant_excluded_before_master": 2,
        "master_rows": 12,
        "modelling_quarantine": 6,
        "primary_split_rows": 6,
    }
    master = pq.ParquetFile(out / "restaurant_master.parquet")
    assert master.schema_arrow == MASTER
    assert master.num_row_groups == 6
    rows = {row["source_row"]: row for row in master.read().to_pylist()}
    assert rows[1]["text"] == source_text
    assert rows[1]["text_hash"] == hashlib.sha256(source_text.encode()).digest()
    assert rows[1]["date"] is None
    assert report["duplicates"]["exact_text"]["matching_rating_groups"] == 2
    assert report["duplicates"]["exact_text"]["conflicting_rating_groups"] == 1
    assert report["duplicates"]["quarantine_reasons"] == {
        "duplicate_review_id": 2,
        "exact_text_across_businesses": 2,
        "conflicting_exact_text_label": 2,
    }
    assert report["checks"]["cross_split_exact_text_groups"] == 0
    assert report["checks"]["cross_split_businesses"] == 0
    paths = [
        out / "development/train.parquet",
        out / "development/validation.parquet",
        out / "heldout/test.parquet",
    ]
    seen = set()
    businesses = set()
    digests = set()
    split_ids = []
    for path in paths:
        manifest = pq.read_table(path).to_pylist()
        keys = {item["source_row"] for item in manifest}
        assert all(rows[item["source_row"]]["review_id"] == item["review_id"] for item in manifest)
        local_business = {rows[k]["business_id"] for k in keys}
        local_digests = {rows[k]["text_hash"] for k in keys}
        assert not (keys & seen or local_business & businesses or local_digests & digests)
        seen.update(keys)
        businesses.update(local_business)
        digests.update(local_digests)
        split_ids.append(keys)
    assert len(seen) == 6
    assert {1, 2}.issubset(seen)
    q1 = pq.read_table(out / "development/q1_train_candidates.parquet").to_pylist()
    q2 = pq.read_table(out / "development/q2_development_candidates.parquet").to_pylist()
    assert {r["source_row"] for r in q1 + q2}.issubset(split_ids[0])
    assert report["q1"]["1"]["reviews"] == 1
    assert sum(report["q1"]["5"]["ratings"].values()) == len(q1)
    assert len({rows[r["source_row"]]["business_id"] for r in q2}) == len(q2)
    with (out / "language_annotation_worksheet.csv").open() as source:
        table = list(csv.DictReader(source))
        train_businesses = {rows[key]["business_id"] for key in split_ids[0]}
        worksheet_ids = {row["review_id"] for row in table}
        assert worksheet_ids <= {
            row["review_id"] for row in rows.values() if row["business_id"] in train_businesses
        }
        assert all(not row["manual_label"] for row in table)
    assert not list(out.rglob("*.sqlite"))


def test_deterministic_group_assignment_and_nested_draw():
    groups = {str(i): [i, 1, 2, 1, 4] for i in range(40)}
    assert allocate(groups, 42) == allocate(dict(reversed(list(groups.items()))), 42)
    full = nested_ranks(100, (10, 30, 50), 42)
    assert full == nested_ranks(100, (10, 30, 50), 42)
    sets = [{row for row, rank in full.items() if rank <= n} for n in (10, 30, 50)]
    assert sets[0] < sets[1] < sets[2]
    assert [len(s) for s in sets] == [10, 30, 50]


def test_bounded_pilot_and_atomic_failure(inputs, tmp_path):
    archive, profile, lookup, _ = inputs
    pilot = tmp_path / "pilot"
    result = run(archive, profile, lookup, pilot, pilot_lines=3, batch_size=2)
    assert result["scope"] == "pilot_prefix"
    assert result["counts"]["master_rows"] == 3
    assert not (pilot / "split-lock.json").exists()
    with pytest.raises(FileExistsError):
        run(archive, profile, lookup, pilot, pilot_lines=3)
    failed = tmp_path / "failed"
    with pytest.raises(BudgetReached):
        run(archive, profile, lookup, failed, max_bytes=512)
    assert not failed.exists()
    assert not list(tmp_path.glob(".prepare-*"))
