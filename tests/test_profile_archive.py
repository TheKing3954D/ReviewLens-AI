import csv
import io
import json
import tarfile

import pyarrow.parquet as pq
import pytest

from reviewlens.data.inspect_archive import BUSINESS, REVIEW
from reviewlens.data.profile_archive import category_tokens, rating, run


def records(*rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


@pytest.fixture
def archive(tmp_path):
    businesses = records(
        {"business_id": "a", "categories": " Restaurants, Food ", "name": "private-name"},
        {"business_id": "a", "categories": "Food"},
        {"business_id": "b", "categories": "Restaurant Supplies, Grocery"},
        {"business_id": "c", "categories": None},
        {"categories": ","},
    )
    base = {
        "review_id": "one",
        "business_id": "a",
        "user_id": "private-user",
        "text": "This synthetic review describes a good meal.",
        "stars": 5,
        "date": "2020-02-29 12:00:00",
    }
    reviews = (
        records(
            base,
            {**base, "stars": 4},
            {**base, "review_id": "two", "business_id": "b", "stars": 1},
            {"review_id": "three", "business_id": "unknown", "text": " ", "stars": True},
            {"review_id": "", "business_id": " ", "date": "2021-02-29 12:00:00"},
            {"review_id": "\ud800", "text": "\ud800"},
            {"business_id": "c", "stars": 2, "text": "An independently written synthetic example."},
            [],
        )
        + b"broken\n"
    )
    path = tmp_path / "fixture.tar"
    with tarfile.open(path, "w:gz") as tar:
        for name, payload in ((BUSINESS, businesses), ("skip.json", b"unused"), (REVIEW, reviews)):
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
    return path


def test_category_and_rating_validation():
    assert category_tokens(" RESTAURANTS, Food , FOOD") == {"restaurants", "food"}
    assert category_tokens("Restaurant Supplies") == {"restaurant supplies"}
    assert category_tokens(None) == set()
    assert [rating(value) for value in [1, 2.0, True, None, "5", 3.5, 6]] == [
        1,
        2,
        None,
        None,
        None,
        None,
        None,
    ]


def test_complete_profile_and_outputs(archive, tmp_path):
    output = tmp_path / "complete"
    result = run(archive, output, batch_size=2, sample_size=2)
    assert result["population_scope"] == "complete_target_members"
    assert result["archive_inventory_scope"] == "partial"
    assert result["target_members"] == {BUSINESS: "complete", REVIEW: "complete"}
    assert all(result["reconciliation"].values())
    businesses = result["business"]["counts"]
    assert businesses["records"] == 5
    assert businesses["duplicate_id_conflicting_flags"] == 1
    assert businesses["restaurant"] == businesses["other_food_without_restaurants"] == 1
    assert businesses["categories_missing"] == businesses["categories_empty_tokens"] == 1
    review = result["review"]
    assert review["counts"]["records"] == 9
    assert review["counts"]["rating_invalid"] == review["counts"]["text_invalid_unicode"] == 1
    assert review["counts"]["date_invalid"] == review["counts"]["text_blank"] == 1
    assert review["join_counts"] == {
        "restaurant": 2,
        "known_non_restaurant": 2,
        "unknown_business": 1,
        "invalid_business_id": 2,
    }
    assert review["batches_written"] == 4
    assert review["ratings"]["restaurant"] == {1: 0, 2: 0, 3: 0, 4: 1, 5: 1}
    sql = result["duplicates_and_frequency"]
    assert (
        sql["review_ids"]["excess_rows"]
        == sql["exact_text"]["different_id_groups_with_conflicting_ratings"]
        == 1
    )
    assert sql["exact_text"]["exact_text_excess_rows"] == 2
    assert sql["restaurant_business_frequency"]["unique_ids"] == 1
    assert result["language_sample"]["sample_size"] == 2
    report = (output / "profile.json").read_text()
    assert "private-user" not in report and "synthetic review" not in report
    lookup = pq.read_table(output / "data/business_lookup.parquet")
    assert lookup.column_names == [
        "business_id",
        "restaurant_eligible",
        "other_food_tag",
        "has_usable_categories",
    ]
    assert lookup.num_rows == 3
    with (output / "rating_counts.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert sum(int(row["count"]) for row in rows if row["review_scope"] == "restaurant") == 2
    assert len(list((output / "figures").glob("*.svg"))) == 4
    assert not list(output.rglob("*.sqlite"))


def test_bounded_pilot_and_existing_destination(archive, tmp_path):
    output = tmp_path / "pilot"
    result = run(archive, output, max_reviews=2, batch_size=1, sample_size=0)
    assert result["target_members"][REVIEW] == "partial"
    assert result["population_scope"] == "partial"
    assert result["stop_reason"] == "review_limit"
    assert result["review"]["counts"]["records"] == 2
    with pytest.raises(FileExistsError):
        run(archive, output)


def test_full_scan_fails_atomically_at_traversal_limit(archive, tmp_path):
    output = tmp_path / "incomplete"
    with pytest.raises(RuntimeError, match="traversal_limit"):
        run(archive, output, max_bytes=512)
    assert not output.exists()
    assert not list(tmp_path.glob(".profile-*"))
