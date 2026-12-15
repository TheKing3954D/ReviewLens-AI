"""Profile Yelp business and review populations in one sequential archive pass."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime
import gzip
import hashlib
import importlib.metadata
from itertools import islice
import json
from pathlib import Path, PurePosixPath
import platform
import random
import re
import resource
import sqlite3
import sys
import tarfile
import tempfile
import time

from reviewlens.data.inspect_archive import (
    BUSINESS, REVIEW, READ_CHUNK, DEFAULT_MAX_RECORD_BYTES,
    BoundedReader, BudgetReached, InspectedTarInfo, reject_constant,
)

FOOD_TAGS = frozenset({
    "food", "bakeries", "coffee & tea", "cafes", "desserts", "ice cream & frozen yogurt",
    "food trucks", "caterers", "specialty food", "grocery", "delis", "juice bars & smoothies",
    "bars", "breweries", "wineries",
})
DATE_FORMAT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}")
SCOPES = ("restaurant", "known_non_restaurant", "unknown_business", "invalid_business_id")
RATINGS = range(1, 6)
LANGUAGE_THRESHOLD = 0.90
LANGUAGE_CHAR_LIMIT = 4000


def missing_string(value):
    if value is None:
        return "missing"
    if not isinstance(value, str):
        return "invalid"
    if not value.strip():
        return "blank"
    return None


def id_problem(value):
    problem = missing_string(value)
    if not problem and not value.isascii() and re.search(r"[\ud800-\udfff]", value):
        return "invalid"
    return problem


def category_tokens(value):
    return {part.strip().casefold() for part in value.split(",") if part.strip()} if isinstance(value, str) else set()


def rating(value):
    return int(value) if type(value) in (int, float) and value in RATINGS else None


def peak_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def jsonl(source):
    while prefix := source.readline(DEFAULT_MAX_RECORD_BYTES + 1):
        if len(prefix) > DEFAULT_MAX_RECORD_BYTES:
            while prefix and not prefix.endswith(b"\n"):
                prefix = source.readline(READ_CHUNK)
            yield None, "oversized_line"
            continue
        try:
            row = json.loads(prefix.decode("utf-8"), parse_constant=reject_constant)
        except (ValueError, RecursionError):
            yield None, "malformed_json"
            continue
        if isinstance(row, dict):
            yield row, None
        else:
            yield None, "non_object_json"


@contextmanager
def open_archive(path, max_bytes):
    with path.open("rb") as raw:
        compressed = raw.read(2) == b"\x1f\x8b"
        raw.seek(0)
        if compressed:
            with gzip.GzipFile(fileobj=raw) as stream:
                reader = BoundedReader(stream, max_bytes, None)
                with tarfile.open(fileobj=reader, mode="r|", bufsize=READ_CHUNK,
                                  tarinfo=InspectedTarInfo) as archive:
                    yield archive, reader, "gzip"
        else:
            reader = BoundedReader(raw, max_bytes, None)
            with tarfile.open(fileobj=reader, mode="r|", bufsize=READ_CHUNK,
                              tarinfo=InspectedTarInfo) as archive:
                yield archive, reader, "none"


class Businesses:
    def __init__(self):
        self.counts = Counter()
        self.lookup = {}
        self.tags = {scope: Counter() for scope in ("restaurant", "other_food", "neither")}

    def add(self, row, error):
        self.counts["records"] += 1
        if error:
            self.counts[error] += 1
            return
        self.counts["objects"] += 1
        business_id = row.get("business_id")
        business_id_problem = id_problem(business_id)
        tags = category_tokens(row.get("categories"))
        category_problem = missing_string(row.get("categories"))
        if not tags:
            self.counts[f"categories_{category_problem or 'empty_tokens'}"] += 1
        if business_id_problem:
            self.counts[f"business_id_{business_id_problem}"] += 1
            return
        flags = ("restaurants" in tags, bool(tags & FOOD_TAGS), bool(tags))
        if business_id in self.lookup:
            self.counts["duplicate_id_rows"] += 1
            if flags != self.lookup[business_id]:
                self.counts["duplicate_id_conflicting_flags"] += 1
            return
        self.lookup[business_id] = flags
        restaurant, food, categorised = flags
        self.counts["restaurant" if restaurant else "non_restaurant"] += 1
        self.counts["other_food_tag"] += food
        self.counts["restaurant_and_other_food_tag"] += restaurant and food
        self.counts["other_food_without_restaurants"] += food and not restaurant
        self.counts["unique_without_usable_categories"] += not categorised
        self.tags["restaurant" if restaurant else "other_food" if food else "neither"].update(tags)

    def report(self):
        return {
            "counts": {**self.counts, "unique_business_ids": len(self.lookup)},
            "top_category_tags_by_group": {key: dict(value.most_common(25)) for key, value in self.tags.items()},
        }


class ReviewAudit:
    def __init__(self, businesses, db, batch_size, seed, sample_size):
        self.businesses = businesses
        self.db = db
        self.batch_size = batch_size
        self.counts = Counter()
        self.join = Counter()
        self.stars = defaultdict(Counter)
        self.lengths = defaultdict(Counter)
        self.years = defaultdict(Counter)
        self.bounds = {}
        self.sample_size = sample_size
        self.sample = []
        self.sample_population = 0
        self.rng = random.Random(seed)
        self.batch = []
        self.batches = 0

    def flush(self):
        if self.batch:
            self.db.executemany("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?)", self.batch)
            self.db.commit()
            self.batch.clear()
            self.batches += 1

    def add(self, row, error):
        self.counts["records"] += 1
        if error:
            self.counts[error] += 1
            return
        self.counts["objects"] += 1
        fields = {}
        for name in ("review_id", "user_id", "business_id", "text"):
            value = row.get(name)
            problem = missing_string(value) if name == "text" else id_problem(value)
            self.counts[f"{name}_{problem or 'valid'}"] += 1
            fields[name] = None if problem else value
        business_id = fields["business_id"]
        flags = self.businesses.lookup.get(business_id)
        if flags is None:
            scope = "invalid_business_id" if business_id is None else "unknown_business"
        else:
            scope = "restaurant" if flags[0] else "known_non_restaurant"
            self.counts["linked_uncategorised_business"] += not flags[2]
            self.counts["linked_other_food_without_restaurants"] += flags[1] and not flags[0]
        self.join[scope] += 1

        stars = rating(row.get("stars"))
        self.counts["rating_valid" if stars else
                    "rating_missing" if row.get("stars") is None else "rating_invalid"] += 1
        if stars:
            self.stars[scope][stars] += 1
        text = fields["text"]
        digest = None
        if text is not None:
            try:
                digest = hashlib.sha256(text.encode("utf-8")).digest()
            except UnicodeEncodeError:
                self.counts["text_valid"] -= 1
                self.counts["text_invalid_unicode"] += 1
            else:
                words = len(text.split())
                self.lengths[scope][words] += 1
                if scope == "restaurant":
                    self.add_to_sample(text, words, stars)
                    self.counts["restaurant_with_id_text_rating"] += bool(fields["review_id"] and stars)

        date = row.get("date")
        date_problem = missing_string(date)
        if not date_problem:
            try:
                if not DATE_FORMAT.fullmatch(date):
                    raise ValueError
                datetime.fromisoformat(date)
            except ValueError:
                date_problem = "invalid"
        self.counts[f"date_{date_problem or 'valid'}"] += 1
        if not date_problem:
            self.years[scope][date[:4]] += 1
            low, high = self.bounds.get(scope, (date, date))
            self.bounds[scope] = (min(low, date), max(high, date))

        self.batch.append((fields["review_id"], fields["user_id"], business_id,
                           digest, stars, int(flags[0]) if flags else None))
        if len(self.batch) >= self.batch_size:
            self.flush()

    def add_to_sample(self, text, words, stars):
        self.sample_population += 1
        index = (len(self.sample) if len(self.sample) < self.sample_size
                 else self.rng.randrange(self.sample_population))
        if index < self.sample_size:
            item = (text[:LANGUAGE_CHAR_LIMIT], words, stars, len(text) > LANGUAGE_CHAR_LIMIT)
            if index == len(self.sample):
                self.sample.append(item)
            else:
                self.sample[index] = item

    def report(self):
        total_stars = sum(self.stars.values(), Counter())
        total_lengths = sum(self.lengths.values(), Counter())
        total_years = sum(self.years.values(), Counter())
        bounds = list(self.bounds.values())
        return {
            "counts": dict(self.counts),
            "batches_written": self.batches,
            "join_counts": {scope: self.join[scope] for scope in SCOPES},
            "restaurant_share_all_review_lines": self.join["restaurant"] / self.counts["records"] if self.counts["records"] else None,
            "ratings": {scope: {star: counts[star] for star in RATINGS} for scope, counts in
                        [("overall", total_stars), *((s, self.stars[s]) for s in SCOPES)]},
            "length_words": {scope: length_summary(hist) for scope, hist in
                             [("overall", total_lengths), *((s, self.lengths[s]) for s in SCOPES)]},
            "dates": {
                "overall": {"first": min((x[0] for x in bounds), default=None),
                            "last": max((x[1] for x in bounds), default=None), "year_counts": dict(total_years)},
                **{s: {"first": self.bounds.get(s, (None, None))[0], "last": self.bounds.get(s, (None, None))[1],
                       "year_counts": dict(self.years[s])} for s in SCOPES},
            },
        }


def length_summary(hist):
    total = sum(hist.values())
    if not total:
        return {"count": 0, "histogram": {}}
    ordered = sorted(hist.items())

    def at_rank(rank):
        seen = 0
        for length, count in ordered:
            seen += count
            if seen >= rank:
                return length

    return {
        "count": total, "min": ordered[0][0], "max": ordered[-1][0],
        "mean": sum(length * count for length, count in ordered) / total,
        "median": (at_rank((total + 1) // 2) + at_rank(total // 2 + 1)) / 2,
        "p95": at_rank((95 * total + 99) // 100),
        "histogram": dict(ordered),
    }


def scalar_groups(db, column):
    values = db.execute(f"""
        SELECT count(*), coalesce(sum(n), 0), coalesce(max(n), 0),
               coalesce(sum(n > 1), 0), coalesce(sum(n - 1), 0)
        FROM (SELECT count(*) AS n FROM records WHERE {column} IS NOT NULL GROUP BY {column})
    """).fetchone()
    return dict(zip(("unique", "rows", "max_rows_per_id", "repeated_groups", "excess_rows"), values))


def frequency(db, column):
    # Only internal fixed column names reach this query. No identifiers leave SQLite.
    rows = dict(db.execute(f"""
        SELECT n, count(*) FROM (
            SELECT count(*) AS n FROM records WHERE {column} IS NOT NULL GROUP BY {column}
        ) GROUP BY n ORDER BY n
    """))
    groups = sum(rows.values())
    count = sum(n * multiplicity for n, multiplicity in rows.items())
    top = (groups + 99) // 100
    remaining = top
    top_reviews = 0
    for n, multiplicity in reversed(rows.items()):
        used = min(remaining, multiplicity)
        top_reviews += n * used
        remaining -= used
        if not remaining:
            break
    return {
        "unique_ids": groups, "review_rows": count, "single_review_ids": rows.get(1, 0),
        "max_reviews_per_id": max(rows, default=0), "mean_reviews_per_id": count / groups if groups else None,
        "median_reviews_per_id": length_summary(rows).get("median"),
        "p95_reviews_per_id": length_summary(rows).get("p95"),
        "top_1_percent_id_count": top, "top_1_percent_review_share": top_reviews / count if count else None,
    }


def database_statistics(db):
    names = ("exact_text_groups", "exact_text_excess_rows", "exact_text_rows_in_duplicate_groups",
             "groups_with_different_review_ids", "groups_with_conflicting_ratings",
             "different_id_groups_with_conflicting_ratings")
    duplicates = db.execute("""
        SELECT count(*), coalesce(sum(n - 1), 0), coalesce(sum(n), 0),
               coalesce(sum(ids > 1), 0), coalesce(sum(labels > 1), 0),
               coalesce(sum(ids > 1 AND labels > 1), 0)
        FROM (
            SELECT count(*) AS n, count(DISTINCT review_id) AS ids, count(DISTINCT stars) AS labels
            FROM records WHERE digest IS NOT NULL GROUP BY digest HAVING count(*) > 1
        )
    """).fetchone()
    return {
        "review_ids": scalar_groups(db, "review_id"),
        "exact_text": dict(zip(names, duplicates)),
        "reviewer_frequency": frequency(db, "user_id"),
        "business_frequency": frequency(db, "business_id"),
        "restaurant_business_frequency": frequency(db, "CASE WHEN restaurant = 1 THEN business_id END"),
    }


def audit_language(sample, population, seed):
    from langdetect import DetectorFactory, detect_langs, LangDetectException

    DetectorFactory.seed = seed
    overall = Counter()
    by_length = defaultdict(Counter)
    by_rating = defaultdict(Counter)
    for text, words, stars, truncated in sample:
        counts = Counter({"sampled": 1, "truncated_for_detection": int(truncated)})
        try:
            best = detect_langs(text)[0]
        except (LangDetectException, IndexError):
            counts["undetermined"] = 1
        else:
            counts[f"predicted_{best.lang}"] = 1
            if best.prob < LANGUAGE_THRESHOLD:
                counts["low_confidence"] = 1
            else:
                counts["high_confidence_english" if best.lang == "en" else "high_confidence_other"] = 1
        overall.update(counts)
        by_length["under_10_words" if words < 10 else "10_or_more_words"].update(counts)
        by_rating[str(stars) if stars else "missing_or_invalid"].update(counts)
    n = len(sample)
    english = overall["predicted_en"]
    interval = None
    if n:
        z = 1.96
        p = english / n
        center = (p + z*z/(2*n)) / (1 + z*z/n)
        radius = z * (p*(1-p)/n + z*z/(4*n*n))**0.5 / (1 + z*z/n)
        interval = [center - radius, center + radius]
    return {
        "method": "langdetect top prediction on a uniform reservoir of restaurant rows with usable text",
        "seed": seed, "sampling_population": population, "sample_size": n,
        "confidence_threshold": LANGUAGE_THRESHOLD, "max_characters_per_review": LANGUAGE_CHAR_LIMIT,
        "counts": dict(overall), "estimated_predicted_english_share": english / n if n else None,
        "approximate_wilson_95_interval_for_predicted_share": interval,
        "by_length": {key: dict(value) for key, value in by_length.items()},
        "by_rating": {key: dict(value) for key, value in by_rating.items()},
    }


def archive_identity(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "modified_ns": stat.st_mtime_ns, "changed_ns": stat.st_ctime_ns,
            "inode": stat.st_ino}


def consume_members(path, max_bytes, max_reviews, businesses, reviews):
    states = {}
    with open_archive(path, max_bytes) as (archive, reader, compression):
        try:
            for member in archive:
                name = PurePosixPath(member.name).name
                if name not in (BUSINESS, REVIEW) or not member.isfile() or member.issparse():
                    continue
                if name in states or (name == REVIEW and states.get(BUSINESS) != "complete"):
                    raise ValueError("Expected the complete business member before the review member.")
                states[name] = "partial"
                with archive.extractfile(member) as source:
                    for row, error in jsonl(source):
                        if name == BUSINESS:
                            businesses.add(row, error)
                        else:
                            reviews.add(row, error)
                            count = reviews.counts["records"]
                            if count % 1_000_000 == 0:
                                print(f"Profiled {count:,} review lines", file=sys.stderr, flush=True)
                            if max_reviews is not None and count >= max_reviews:
                                return states, reader.bytes_read, compression, "review_limit"
                states[name] = "complete"
                if name == REVIEW:
                    return states, reader.bytes_read, compression, "target_members_complete"
        except BudgetReached as exc:
            if max_reviews is None:
                raise RuntimeError(f"Full scan exceeded its bound: {exc}") from exc
            return states, reader.bytes_read, compression, str(exc)
        raise ValueError("Required business or review member is absent.")


def reconcile(business, review, sql, language):
    b, r = business["counts"], review["counts"]
    checks = {
        "business_lines": b.get("records", 0) == b.get("objects", 0) + sum(
            b.get(key, 0) for key in ("malformed_json", "non_object_json", "oversized_line")),
        "business_ids": b.get("objects", 0) == b["unique_business_ids"] + b.get("duplicate_id_rows", 0)
        + sum(b.get(f"business_id_{key}", 0) for key in ("missing", "blank", "invalid")),
        "business_eligibility": b["unique_business_ids"] == b.get("restaurant", 0) + b.get("non_restaurant", 0),
        "review_lines": r.get("records", 0) == r.get("objects", 0) + sum(
            r.get(key, 0) for key in ("malformed_json", "non_object_json", "oversized_line")),
        "joins": sum(review["join_counts"].values()) == r.get("objects", 0),
        "ratings": r.get("objects", 0) == sum(r.get(f"rating_{key}", 0) for key in ("valid", "missing", "invalid"))
        and sum(review["ratings"]["overall"].values()) == r.get("rating_valid", 0),
        "lengths": review["length_words"]["overall"]["count"] == r.get("text_valid", 0),
        "dates": sum(review["dates"]["overall"]["year_counts"].values()) == r.get("date_valid", 0),
        "review_ids": sql["review_ids"]["rows"] == r.get("review_id_valid", 0),
        "reviewer_ids": sql["reviewer_frequency"]["review_rows"] == r.get("user_id_valid", 0),
        "business_reference_ids": sql["business_frequency"]["review_rows"] == r.get("business_id_valid", 0),
        "restaurant_frequency": sql["restaurant_business_frequency"]["review_rows"] == review["join_counts"]["restaurant"],
        "language_frame": language["sampling_population"] == review["length_words"]["restaurant"]["count"],
    }
    if not all(checks.values()):
        raise RuntimeError("Counts failed to reconcile: " + ", ".join(k for k, value in checks.items() if not value))
    return checks


def build_profile(path, scratch, *, max_reviews=None, max_bytes=16 * 1024**3,
                  batch_size=20_000, seed=42, sample_size=1000):
    if min(max_bytes, batch_size) < 1 or sample_size < 0 or (max_reviews is not None and max_reviews < 1):
        raise ValueError("Use positive traversal, batch and pilot limits and a non-negative sample size.")
    started = time.perf_counter()
    fingerprint = archive_identity(path)
    businesses = Businesses()
    db_path = scratch / "review-index.sqlite"
    db = sqlite3.connect(db_path)
    try:
        db.executescript("""
            PRAGMA journal_mode=DELETE;
            PRAGMA cache_size=-32768;
            PRAGMA temp_store=FILE;
            CREATE TABLE records (review_id TEXT, user_id TEXT, business_id TEXT,
                                  digest BLOB, stars INTEGER, restaurant INTEGER);
        """)
        reviews = ReviewAudit(businesses, db, batch_size, seed, sample_size)
        states, traversed, compression, stop = consume_members(path, max_bytes, max_reviews, businesses, reviews)
        reviews.flush()
        scan_seconds = time.perf_counter() - started
        print("Computing disk-backed duplicate and frequency summaries", file=sys.stderr, flush=True)
        sql = database_statistics(db)
        index_bytes = db_path.stat().st_size
    finally:
        db.close()
    print("Running the language audit on the reservoir", file=sys.stderr, flush=True)
    language = audit_language(reviews.sample, reviews.sample_population, seed)
    business, review = businesses.report(), reviews.report()
    checks = reconcile(business, review, sql, language)
    if fingerprint != archive_identity(path):
        raise RuntimeError("Archive metadata changed during profiling.")
    report = {
        "population_scope": "complete_target_members" if stop == "target_members_complete" else "partial",
        "archive_inventory_scope": "partial",
        "target_members": states, "stop_reason": stop, "compression": compression,
        "archive_identity": fingerprint,
        "config": {"max_reviews": max_reviews, "max_decompressed_bytes": max_bytes, "batch_size": batch_size,
                   "language_seed": seed, "language_sample_size": sample_size, "food_tags": sorted(FOOD_TAGS),
                   "max_record_bytes": DEFAULT_MAX_RECORD_BYTES},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "profile_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "packages": {name: importlib.metadata.version(name)
                                     for name in ("numpy", "pyarrow", "matplotlib", "langdetect")}},
        "execution": {"decompressed_bytes_read": traversed, "scan_seconds": scan_seconds,
                      "review_records_per_scan_second": review["counts"].get("records", 0) / scan_seconds,
                      "temporary_index_bytes": index_bytes},
        "business": business, "review": review, "duplicates_and_frequency": sql,
        "language_sample": language, "reconciliation": checks,
    }
    return report, businesses.lookup


def save_outputs(stage, report, lookup, started):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from reviewlens.data.profile_figures import save_figures

    data = stage / "data"
    figures = stage / "figures"
    data.mkdir()
    figures.mkdir()
    schema = pa.schema([("business_id", pa.string()), ("restaurant_eligible", pa.bool_()),
                        ("other_food_tag", pa.bool_()), ("has_usable_categories", pa.bool_())])
    with pq.ParquetWriter(data / "business_lookup.parquet", schema, compression="zstd") as writer:
        entries = iter(lookup.items())
        while batch := list(islice(entries, 20_000)):
            writer.write_table(pa.Table.from_arrays(
                [[key for key, _ in batch], *[[flags[i] for _, flags in batch] for i in range(3)]],
                schema=schema,
            ))
    with (stage / "rating_counts.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("population_scope", "review_scope", "stars", "count"))
        writer.writerows((report["population_scope"], scope, stars, count)
                         for scope, ratings in report["review"]["ratings"].items()
                         for stars, count in ratings.items())
    save_figures(figures, report)
    report["execution"]["total_seconds"] = time.perf_counter() - started
    report["execution"]["peak_process_rss_bytes"] = peak_bytes()
    report["outputs"] = {"business_lookup": "data/business_lookup.parquet", "ratings": "rating_counts.csv",
                         "figures": sorted(str(path.relative_to(stage)) for path in figures.iterdir())}
    (stage / "profile.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(path, output, **settings):
    started = time.perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    # Stage on the destination filesystem. The scratch database is removed before publication.
    with tempfile.TemporaryDirectory(prefix=".profile-", dir=output.parent) as directory:
        work = Path(directory)
        with tempfile.TemporaryDirectory(prefix="scratch-", dir=work) as scratch:
            report, lookup = build_profile(path, Path(scratch), **settings)
        stage = work / "result"
        stage.mkdir()
        save_outputs(stage, report, lookup, started)
        if output.exists():
            raise FileExistsError(f"Choose a new output directory: {output}")
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New path for the atomic result bundle.")
    parser.add_argument("--max-reviews", type=int, help="Optional pilot limit after scanning businesses.")
    parser.add_argument("--max-bytes", type=int, default=16 * 1024**3)
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--language-sample-size", type=int, default=1000)
    args = parser.parse_args()
    report = run(args.archive, args.output, max_reviews=args.max_reviews, max_bytes=args.max_bytes,
                 batch_size=args.batch_size, seed=args.seed, sample_size=args.language_sample_size)
    print(json.dumps({"output": str(args.output), "scope": report["population_scope"],
                      "reviews": report["review"]["counts"].get("records", 0),
                      **report["execution"]}, indent=2))


if __name__ == "__main__":
    main()
