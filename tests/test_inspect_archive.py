import io
import json
import tarfile

import pytest

from reviewlens.data import inspect_archive as inspector


def jsonl(*rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


def make_archive(tmp_path, members, *, compressed=False):
    path = tmp_path / ("fixture.tar" if compressed else "fixture.tar.gz")
    with tarfile.open(path, "w:gz" if compressed else "w") as archive:
        for name, payload in members:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    return path


@pytest.mark.parametrize("compressed", [False, True])
def test_detects_compression_and_reports_members(tmp_path, compressed):
    path = make_archive(
        tmp_path,
        [
            ("notes.txt", b"example"),
            (f"nested/{inspector.REVIEW}", jsonl({"stars": 4.0, "text": "Quick service"})),
            ("after.json", jsonl({"unused": True})),
        ],
        compressed=compressed,
    )
    report = inspector.inspect_archive(path, members=[inspector.REVIEW])
    assert report["compression"] == ("gzip" if compressed else "none")
    assert [item["name"] for item in report["members"]] == [
        "notes.txt",
        f"nested/{inspector.REVIEW}",
    ]
    assert report["members"][0]["size_bytes"] == 7
    assert report["inventory_scope"] == "partial"
    assert report["stop_reason"] == "selected_members_inspected"
    result = report["member_statistics"][inspector.REVIEW]
    assert result["statistics_scope"] == "whole_member"
    assert result["schema"]["stars"] == ["float"]
    assert result["schema"]["text"] == ["str"]
    assert result["rating_counts"] == {"1": 0, "2": 0, "3": 0, "4": 1, "5": 0}
    assert result["review_length_words"] == {"count": 1, "min": 2, "median": 2, "p95": 2, "max": 2}


def test_record_limit_and_privacy(tmp_path):
    path = make_archive(
        tmp_path,
        [
            (
                inspector.REVIEW,
                jsonl(
                    {
                        "stars": 5,
                        "text": "private synthetic phrase",
                        "user_id": "private-user",
                        "business_id": "private-business",
                    },
                    {"stars": 2},
                ),
            )
        ],
    )
    report = inspector.inspect_archive(path, members=[inspector.REVIEW], max_records=1)
    result = report["member_statistics"][inspector.REVIEW]
    assert result["statistics_scope"] == "sample"
    assert result["stop_reason"] == "record_limit"
    assert result["records_seen"] == result["rating_counts"]["5"] == 1
    assert result["rating_counts"]["2"] == 0
    assert all(
        secret not in json.dumps(report)
        for secret in ("private synthetic phrase", "private-user", "private-business")
    )


def test_missing_values_and_invalid_json(tmp_path):
    payload = jsonl({"stars": True, "text": ""}, {"stars": None, "text": None}, {}, [])
    payload += b"broken\n\xff\n\n"
    path = make_archive(tmp_path, [(inspector.REVIEW, payload)])
    result = inspector.inspect_archive(path, members=[inspector.REVIEW])["member_statistics"][
        inspector.REVIEW
    ]
    assert result["records_seen"] == 7
    assert result["valid_json_objects"] == 3
    assert result["invalid_record_count"] == 4
    assert result["invalid_records"] == {"non_object_json": 1, "malformed_json": 3}
    assert result["missing_values"]["text"] == {"absent": 1, "null": 1, "blank": 1}
    assert result["invalid_ratings"] == 1
    assert result["review_length_words"]["median"] is None


def test_restaurant_category_prevalence(tmp_path):
    path = make_archive(
        tmp_path,
        [
            (
                inspector.BUSINESS,
                jsonl(
                    {"categories": " Food, rEsTauRanTs "},
                    {"categories": "Restaurant Supplies"},
                    {"categories": None},
                    {"categories": " , "},
                    {},
                ),
            )
        ],
    )
    result = inspector.inspect_archive(path, members=[inspector.BUSINESS])["member_statistics"][
        inspector.BUSINESS
    ]
    assert result["restaurant_categories"] == {
        "business_objects": 5,
        "with_categories": 2,
        "restaurant_count": 1,
        "share_of_categorised": 0.5,
    }


def test_missing_expected_member_after_complete_inventory(tmp_path):
    path = make_archive(tmp_path, [(inspector.BUSINESS, jsonl({}))])
    report = inspector.inspect_archive(path)
    assert report["inventory_scope"] == "complete"
    assert report["missing_members"] == report["uninspected_members"] == [inspector.REVIEW]


def test_traversal_limit_is_decompressed_and_does_not_claim_missing(tmp_path):
    path = make_archive(
        tmp_path,
        [
            ("filler", b"x" * 100_000),
            (inspector.REVIEW, jsonl({})),
        ],
        compressed=True,
    )
    assert path.stat().st_size < 4096
    report = inspector.inspect_archive(path, max_bytes=4096)
    assert report["stop_reason"] == "traversal_limit"
    assert report["decompressed_bytes_read"] == 4096
    assert report["inventory_scope"] == "partial"
    assert report["missing_members"] == []
    assert report["uninspected_members"] == list(inspector.DEFAULT_MEMBERS)


def test_stops_at_runtime_budget(tmp_path, monkeypatch):
    path = make_archive(tmp_path, [(inspector.REVIEW, jsonl({}))])
    ticks = iter([0.0, 2.0, 2.0])
    monkeypatch.setattr(inspector.time, "monotonic", lambda: next(ticks))
    report = inspector.inspect_archive(path, max_seconds=1)
    assert report["stop_reason"] == "runtime_limit"
    assert report["decompressed_bytes_read"] == 0


def test_oversized_line_counts_once_and_sampling_resumes(tmp_path):
    path = make_archive(
        tmp_path,
        [(inspector.REVIEW, jsonl({"text": "x" * 150_000}, {"stars": 3, "text": "Works"}))],
    )
    result = inspector.inspect_archive(
        path,
        members=[inspector.REVIEW],
        max_records=2,
        max_record_bytes=64,
    )["member_statistics"][inspector.REVIEW]
    assert result["invalid_records"] == {"oversized": 1}
    assert result["records_seen"] == 2
    assert result["rating_counts"]["3"] == 1


def test_partial_record_statistics_survive_traversal_limit(tmp_path):
    payload = jsonl({"stars": 3}) + b" " * 20_000
    path = make_archive(tmp_path, [(inspector.REVIEW, payload)], compressed=True)
    report = inspector.inspect_archive(path, members=[inspector.REVIEW], max_bytes=16_384)
    result = report["member_statistics"][inspector.REVIEW]
    assert report["stop_reason"] == result["stop_reason"] == "traversal_limit"
    assert result["statistics_scope"] == "sample"
    assert result["rating_counts"]["3"] == 1


def test_truncated_archive_is_partial(tmp_path):
    path = make_archive(tmp_path, [("other.json", jsonl({}))])
    path.write_bytes(path.read_bytes()[:1024])
    report = inspector.inspect_archive(path)
    assert report["stop_reason"] == "archive_error"
    assert report["inventory_scope"] == "partial"
    assert report["missing_members"] == []


def test_cli_outputs_json_and_nonzero_if_member_missing(tmp_path, capsys, monkeypatch):
    path = make_archive(tmp_path, [("unrelated", b"")])
    monkeypatch.setattr("sys.argv", ["inspect_archive", str(path)])
    assert inspector.main() == 1
    assert json.loads(capsys.readouterr().out)["missing_members"] == list(inspector.DEFAULT_MEMBERS)
