"""Create private, aspect-ready Yelp data and reproducible research manifests."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import sqlite3
import sys
import tempfile
import time

import pyarrow as pa
import pyarrow.parquet as pq

from reviewlens.data.inspect_archive import REVIEW
from reviewlens.data.prepare_language import LanguageAudit
from reviewlens.data.prepare_splits import Distribution, PROPORTIONS, SPLITS, allocate, diverse_offsets, nested_ranks
from reviewlens.data.profile_archive import DATE_FORMAT, archive_identity, id_problem, jsonl, missing_string, open_archive, peak_bytes, rating

MASTER = pa.schema([
    ("review_id", pa.string()), ("user_id", pa.string()), ("business_id", pa.string()),
    ("stars", pa.int8()), ("text", pa.string()), ("date", pa.timestamp("us")),
    ("text_hash", pa.binary(32)), ("word_count", pa.uint32()), ("source_row", pa.int64()),
])
MANIFEST = pa.schema([("source_row", pa.int64()), ("review_id", pa.string())])
RANKED = MANIFEST.append(pa.field("rank", pa.int32()))
QUARANTINE = MANIFEST.append(pa.field("reason", pa.string()))


def sha256_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def inputs(archive, report_path, lookup_path):
    profile = json.loads(report_path.read_text(encoding="utf-8"))
    if (profile["population_scope"] != "complete_target_members"
            or not all(profile["reconciliation"].values())
            or profile["archive_identity"] != archive_identity(archive)):
        raise ValueError("Phase 1B reconciliation or archive identity does not match.")
    lookup = {}
    for batch in pq.ParquetFile(lookup_path).iter_batches(batch_size=20_000, columns=["business_id", "restaurant_eligible"]):
        ids, flags = (column.to_pylist() for column in batch.columns)
        for key, flag in zip(ids, flags, strict=True):
            if id_problem(key) or key in lookup or type(flag) is not bool:
                raise ValueError("Invalid or repeated business lookup row.")
            lookup[key] = flag
    counts = profile["business"]["counts"]
    if (len(lookup), sum(lookup.values())) != (counts["unique_business_ids"], counts["restaurant"]):
        raise ValueError("Phase 1B business lookup counts do not match the profile.")
    return profile, lookup, {"archive_metadata": archive_identity(archive),
                             "phase1b_profile_sha256": sha256_file(report_path),
                             "business_lookup_sha256": sha256_file(lookup_path)}


def parsed_date(value):
    if isinstance(value, str) and DATE_FORMAT.fullmatch(value):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return None


def prepare_row(row, source_row, quality):
    for key in ("review_id", "business_id"):
        if problem := id_problem(row.get(key)):
            quality[f"{key}_{problem}"] += 1
            return None, f"{key}_{problem}"
    stars = rating(row.get("stars"))
    if stars is None:
        reason = "rating_missing" if row.get("stars") is None else "rating_invalid"
        quality[reason] += 1
        return None, reason
    text = row.get("text")
    if problem := missing_string(text):
        quality[f"text_{problem}"] += 1
        return None, f"text_{problem}"
    try:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
    except UnicodeEncodeError:
        quality["text_invalid_encoding"] += 1
        return None, "text_invalid_encoding"
    date = parsed_date(row.get("date"))
    if date is None:
        quality["date_missing" if row.get("date") is None else "date_invalid"] += 1
    user = row.get("user_id")
    if problem := id_problem(user):
        quality[f"user_id_{problem}"] += 1
        user = None
    return (row["review_id"], user, row["business_id"], stars, text, date, digest,
            len(text.split()), source_row), None


def write_rows(writer, schema, rows):
    if rows:
        writer.write_table(pa.Table.from_arrays(list(zip(*rows, strict=True)), schema=schema))


def ingest(archive_path, lookup, master, attrition, db, audit, batch_size, limit, max_bytes):
    counts, quality = Counter(), Counter()
    batch = []
    source_hash = hashlib.sha256()

    def flush(writer):
        write_rows(writer, MASTER, batch)
        db.executemany("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
            (source, review, user, business, stars, digest, words, date.year if date else None)
            for review, user, business, stars, _, date, digest, words, source in batch
        ))
        db.commit()
        batch.clear()

    with (open_archive(archive_path, max_bytes) as (tar, reader, compression),
          pq.ParquetWriter(master, MASTER, compression="zstd") as writer,
          attrition.open("w", newline="", encoding="utf-8") as rejected):
        csv_out = csv.writer(rejected)
        csv_out.writerow(("source_row", "reason"))
        for member in tar:
            if PurePosixPath(member.name).name != REVIEW or not member.isfile() or member.issparse():
                continue
            with tar.extractfile(member) as stream:
                for ordinal, (row, error) in enumerate(jsonl(stream), 1):
                    counts["source_lines"] += 1
                    business = row.get("business_id") if row is not None else None
                    business_problem = id_problem(business)
                    if error or business_problem or business not in lookup:
                        reason = error or ("business_id_" + business_problem if business_problem else "unknown_business")
                        quality[reason] += 1
                        counts["source_unlinked_or_invalid"] += 1
                        csv_out.writerow((ordinal, reason))
                    elif not lookup[business]:
                        counts["outside_restaurant_scope"] += 1
                    else:
                        counts["restaurant_linked"] += 1
                        prepared, reason = prepare_row(row, ordinal, quality)
                        if reason:
                            counts["restaurant_excluded_before_master"] += 1
                            csv_out.writerow((ordinal, reason))
                        else:
                            counts["master_rows"] += 1
                            source_hash.update(prepared[6])
                            batch.append(prepared)
                            audit.add(prepared[0], prepared[2], prepared[4], prepared[7])
                            if len(batch) == batch_size:
                                flush(writer)
                    if ordinal % 1_000_000 == 0:
                        print(f"Read {ordinal:,} source review lines", file=sys.stderr, flush=True)
                    if limit is not None and ordinal >= limit:
                        break
            flush(writer)
            return dict(counts), dict(quality), source_hash.hexdigest(), reader.bytes_read, compression
    raise ValueError("Review member missing.")


def duplicate_audit(db):
    # Group keys are persisted in the scratch DB only. Match the small duplicate tables
    # while scanning the index, instead of holding the full ID/digest population in RAM.
    db.executescript("""
        CREATE TABLE duplicate_ids AS SELECT review_id, count(*) AS n
        FROM records GROUP BY review_id HAVING n > 1;
        CREATE UNIQUE INDEX duplicate_id_key ON duplicate_ids (review_id);
        CREATE TABLE duplicate_text AS
        SELECT digest, count(*) AS n, count(DISTINCT business_id) AS businesses,
               count(DISTINCT stars) AS ratings, min(words) AS words
        FROM records GROUP BY digest HAVING n > 1;
        CREATE UNIQUE INDEX duplicate_text_key ON duplicate_text (digest);
        CREATE TABLE quarantine (source_row INTEGER PRIMARY KEY, reason TEXT NOT NULL);
        INSERT INTO quarantine
        SELECT r.source_row, CASE WHEN i.review_id IS NOT NULL THEN 'duplicate_review_id'
            WHEN t.businesses > 1 THEN 'exact_text_across_businesses' ELSE 'conflicting_exact_text_label' END
        FROM records r LEFT JOIN duplicate_ids i ON i.review_id = r.review_id
        LEFT JOIN duplicate_text t ON t.digest = r.digest
        WHERE i.review_id IS NOT NULL OR t.businesses > 1 OR t.ratings > 1;
    """)
    names = ("groups", "rows", "excess_rows", "matching_rating_groups", "conflicting_rating_groups",
             "cross_business_groups", "short_groups_under_10_words", "longer_groups",
             "within_business_matching_groups", "cross_business_short_groups", "cross_business_longer_groups")
    values = db.execute("""
        SELECT count(*), sum(n), sum(n - 1), sum(ratings = 1), sum(ratings > 1),
               sum(businesses > 1), sum(words < 10), sum(words >= 10), sum(businesses = 1 AND ratings = 1),
               sum(businesses > 1 AND words < 10), sum(businesses > 1 AND words >= 10)
        FROM duplicate_text
    """).fetchone()
    ids, rows = db.execute("SELECT count(*), coalesce(sum(n),0) FROM duplicate_ids").fetchone()
    return {"exact_text": {key: value or 0 for key, value in zip(names, values, strict=True)},
            "repeated_review_id_groups": ids, "rows_with_repeated_review_ids": rows,
            "quarantine_reasons": dict(db.execute("SELECT reason, count(*) FROM quarantine GROUP BY reason"))}


def verify_master(master, db, expected_hash, batch_size, lookup):
    file = pq.ParquetFile(master)
    if file.schema_arrow != MASTER:
        raise ValueError("Unexpected master schema.")
    expected = db.execute("SELECT source_row, review_id, user_id, business_id, stars, digest, words, year FROM records ORDER BY source_row")
    roundtrip = hashlib.sha256()
    seen = 0
    for batch in file.iter_batches(batch_size=batch_size):
        for review, user, business, stars, text, date, digest, words, source in zip(
            *(column.to_pylist() for column in batch.columns), strict=True
        ):
            if (hashlib.sha256(text.encode("utf-8")).digest() != digest
                    or (source, review, user, business, stars, digest, words, date.year if date else None)
                    != expected.fetchone() or rating(stars) is None or not lookup.get(business)):
                raise ValueError("Parquet does not match the streaming index or source hash.")
            roundtrip.update(digest)
            seen += 1
    if expected.fetchone() is not None or roundtrip.hexdigest() != expected_hash:
        raise ValueError("Master Parquet row count or ordered source text fingerprint mismatch.")
    return seen


def eligible_groups(db):
    groups = {}
    for business, stars, count in db.execute("""
        SELECT business_id, stars, count(*) FROM records r
        WHERE NOT EXISTS (SELECT 1 FROM quarantine q WHERE q.source_row = r.source_row)
        GROUP BY business_id, stars
    """):
        groups.setdefault(business, [0] * 5)[stars - 1] = count
    return groups


def lock_splits(db, stage, groups, seed, batch_size):
    assignment = allocate(groups, seed)
    total = sum(sum(item) for item in groups.values())
    distributions = {split: [0] * 5 for split in SPLITS}
    for business, split in assignment.items():
        for i, count in enumerate(groups[business]):
            distributions[split][i] += count
    if total >= 10_000:
        for split, target in zip(SPLITS, PROPORTIONS, strict=True):
            if abs(sum(distributions[split]) / total - target) > 0.01 or min(distributions[split]) == 0:
                raise ValueError("Split deviates by over one percentage point or lacks a class. Review before locking.")
    db.execute("CREATE TABLE assignment (business_id TEXT PRIMARY KEY, split TEXT NOT NULL)")
    db.executemany("INSERT INTO assignment VALUES (?, ?)", sorted(assignment.items()))
    paths = {"train": stage / "development" / "train.parquet",
             "validation": stage / "development" / "validation.parquet",
             "test": stage / "heldout" / "test.parquet"}
    fingerprints = {}
    with ExitStack() as stack:
        writers = {}
        for split, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            writers[split] = stack.enter_context(pq.ParquetWriter(path, MANIFEST, compression="zstd"))
        batches = {split: [] for split in SPLITS}
        for source, review, split in db.execute("""
            SELECT r.source_row, review_id, split FROM records r JOIN assignment USING (business_id)
            LEFT JOIN quarantine q ON q.source_row = r.source_row
            WHERE q.source_row IS NULL ORDER BY r.source_row
        """):
            batches[split].append((source, review))
            if len(batches[split]) >= batch_size:
                write_rows(writers[split], MANIFEST, batches[split])
                batches[split].clear()
        for split in SPLITS:
            write_rows(writers[split], MANIFEST, batches[split])
    for split, path in paths.items():
        if pq.ParquetFile(path).metadata.num_rows != sum(distributions[split]):
            raise ValueError("Split manifest count differs from business allocation.")
        fingerprints[split] = sha256_file(path)
    lock = {"seed": seed, "algorithm": "largest-first count and rating loss",
            "targets": dict(zip(SPLITS, PROPORTIONS, strict=True)), "manifest_sha256": fingerprints}
    (stage / "split-lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return paths, lock


def manifest_rows(path, batch_size):
    file = pq.ParquetFile(path)
    if file.schema_arrow != MANIFEST:
        raise ValueError("Unexpected split manifest schema.")
    for batch in file.iter_batches(batch_size=batch_size):
        yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)


def reviewer_overlap(db):
    names = ("train_only", "validation_only", "test_only", "train_validation_only",
             "train_test_only", "validation_test_only", "all_three")
    results = db.execute("""
        SELECT sum(train AND NOT val AND NOT test), sum(val AND NOT train AND NOT test),
               sum(test AND NOT train AND NOT val), sum(train AND val AND NOT test),
               sum(train AND test AND NOT val), sum(val AND test AND NOT train), sum(train AND val AND test)
        FROM (
            SELECT max(split = 'train') AS train, max(split = 'validation') AS val, max(split = 'test') AS test
            FROM records r JOIN assignment USING (business_id) LEFT JOIN quarantine q ON q.source_row = r.source_row
            WHERE q.source_row IS NULL AND r.user_id IS NOT NULL GROUP BY r.user_id
        )
    """).fetchone()
    return {key: value or 0 for key, value in zip(names, results, strict=True)}


def check_leakage(db):
    business_count = db.execute("""
        SELECT count(*) FROM (SELECT business_id FROM assignment GROUP BY business_id HAVING count(DISTINCT split) > 1)
    """).fetchone()[0]
    duplicate_count = db.execute("""
        SELECT count(*) FROM (
            SELECT r.digest FROM duplicate_text d JOIN records r ON d.digest = r.digest
            JOIN assignment USING (business_id) LEFT JOIN quarantine q ON q.source_row = r.source_row
            WHERE q.source_row IS NULL GROUP BY r.digest HAVING count(DISTINCT split) > 1
        )
    """).fetchone()[0]
    duplicate_ids = db.execute("""
        SELECT count(*) FROM records r JOIN duplicate_ids i USING (review_id)
        WHERE NOT EXISTS (SELECT 1 FROM quarantine q WHERE q.source_row = r.source_row)
    """).fetchone()[0]
    if business_count or duplicate_count or duplicate_ids:
        raise ValueError("Business, review ID, or exact-text leakage detected.")
    return {"cross_split_businesses": business_count, "cross_split_exact_text_groups": duplicate_count,
            "primary_rows_with_duplicate_review_id": duplicate_ids}


def cohorts(db, stage, groups, paths, lock, seed, batch_size, q1_sizes, q2_sizes):
    if any(sha256_file(path) != lock["manifest_sha256"][split] for split, path in paths.items()):
        raise ValueError("Locked split manifest changed before cohort generation.")
    train = {key: groups[key] for (key,) in db.execute("SELECT business_id FROM assignment WHERE split='train'")}
    ranks = nested_ranks(sum(map(sum, train.values())), q1_sizes, seed + 1)
    offsets = diverse_offsets(train, max(q2_sizes), seed + 2)
    splits = {split: Distribution() for split in SPLITS}
    q1_reports = {size: Distribution() for size in q1_sizes}
    q2_reports = {size: Distribution() for size in q2_sizes}
    q1_rows, q2_rows = [], []
    seen_by_business = Counter()
    ordinal = 0
    manifest = {key: manifest_rows(path, batch_size) for key, path in paths.items()}
    for source, review, business, stars, words, year, split in db.execute("""
        SELECT r.source_row, review_id, business_id, stars, words, year, split
        FROM records r JOIN assignment USING (business_id)
        LEFT JOIN quarantine q ON q.source_row = r.source_row WHERE q.source_row IS NULL ORDER BY r.source_row
    """):
        if next(manifest[split], None) != (source, review):
            raise ValueError("Split manifest row does not match the source index.")
        splits[split].add(business, stars, words, year)
        if split != "train":
            continue
        if rank := ranks.get(ordinal):
            q1_rows.append((source, review, rank))
            for size, report in q1_reports.items():
                if rank <= size:
                    report.add(business, stars, words, year)
        ordinal += 1
        if business in offsets:
            rank, offset = offsets[business]
            if seen_by_business[business] == offset:
                q2_rows.append((source, review, rank))
                for size, report in q2_reports.items():
                    if rank <= size:
                        report.add(business, stars, words, year)
            seen_by_business[business] += 1
    if any(next(rows, None) is not None for rows in manifest.values()):
        raise ValueError("Extra split manifest rows.")
    for rows, name, capacity in ((q1_rows, "q1_train_candidates", len(ranks)),
                                 (q2_rows, "q2_development_candidates", len(offsets))):
        rows.sort(key=lambda row: row[2])
        if len(rows) != capacity or any(rank != i for i, (_, _, rank) in enumerate(rows, 1)):
            raise ValueError("Candidate ranks are incomplete or repeated.")
        path = stage / "development" / f"{name}.parquet"
        with pq.ParquetWriter(path, RANKED, compression="zstd") as writer:
            for start in range(0, len(rows), batch_size):
                write_rows(writer, RANKED, rows[start:start + batch_size])
        if pq.ParquetFile(path).metadata.num_rows != capacity:
            raise ValueError("Candidate manifest row count mismatch.")
    return {"splits": {k: v.summary() for k, v in splits.items()},
            "q1": {str(k): v.summary() for k, v in q1_reports.items()},
            "q2": {str(k): v.summary() for k, v in q2_reports.items()}}


def write_quarantine(db, stage, batch_size):
    with pq.ParquetWriter(stage / "quarantine.parquet", QUARANTINE, compression="zstd") as writer:
        cursor = db.execute("SELECT q.source_row, r.review_id, reason FROM quarantine q JOIN records r USING (source_row) ORDER BY q.source_row")
        while rows := cursor.fetchmany(batch_size):
            write_rows(writer, QUARANTINE, rows)


def run(archive, profile_path, lookup_path, output, *, pilot_lines=None, batch_size=20_000,
        max_bytes=16 * 1024**3, seed=42, uniform=1500, targeted=200,
        q1_sizes=(10_000, 25_000, 50_000, 100_000, 200_000), q2_sizes=(3000, 5000, 10_000)):
    if min(batch_size, max_bytes, *q1_sizes, *q2_sizes) < 1 or min(uniform, targeted) < 0 or (
            pilot_lines is not None and pilot_lines < 1):
        raise ValueError("Invalid batch, pilot, traversal or sample bounds.")
    started = time.perf_counter()
    profile, lookup, fingerprints = inputs(archive, profile_path, lookup_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new output path: {output}")
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temporary:
        work = Path(temporary)
        stage = work / "result"
        stage.mkdir(mode=0o700)
        master = stage / "restaurant_master.parquet"
        db_path = work / "index.sqlite"
        with closing(sqlite3.connect(db_path)) as db:
            db.executescript("""
                PRAGMA cache_size=-32768;
                PRAGMA temp_store=FILE;
                CREATE TABLE records (source_row INTEGER PRIMARY KEY, review_id TEXT NOT NULL, user_id TEXT,
                    business_id TEXT NOT NULL, stars INTEGER NOT NULL, digest BLOB NOT NULL,
                    words INTEGER NOT NULL, year INTEGER);
            """)
            audit = LanguageAudit(seed + 3, uniform, targeted) if pilot_lines is None else LanguageAudit(seed + 3, 0, 0)
            counts, quality, source_hash, traversed, compression = ingest(
                archive, lookup, master, stage / "source_exclusions.csv", db, audit, batch_size, pilot_lines, max_bytes
            )
            scan_seconds = time.perf_counter() - started
            linked = counts.get("restaurant_linked", 0)
            master_rows = counts.get("master_rows", 0)
            if (counts["source_lines"] != linked + counts.get("outside_restaurant_scope", 0)
                    + counts.get("source_unlinked_or_invalid", 0)
                    or linked != master_rows + counts.get("restaurant_excluded_before_master", 0)):
                raise ValueError("Source or restaurant attrition counts do not reconcile.")
            if pilot_lines is None and (counts["source_lines"], linked) != (
                    profile["review"]["counts"]["records"], profile["review"]["join_counts"]["restaurant"]):
                raise ValueError("Complete scan does not match Phase 1B source and restaurant totals.")
            print("Verifying the Parquet round-trip", file=sys.stderr, flush=True)
            if verify_master(master, db, source_hash, batch_size, lookup) != master_rows:
                raise ValueError("Master row count mismatch.")
            results = {
                "scope": "pilot_prefix" if pilot_lines is not None else "complete_review_member",
                "fingerprints": {**fingerprints, "ordered_source_text_digests_sha256": source_hash,
                                 "pipeline_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in
                                                     ("prepare_archive.py", "prepare_splits.py", "prepare_language.py")}},
                "configuration": {"seed": seed, "batch_size": batch_size, "max_bytes": max_bytes,
                                  "pilot_lines": pilot_lines, "q1_sizes": list(q1_sizes), "q2_sizes": list(q2_sizes),
                                  "language_uniform": uniform, "language_targeted_per_frame": targeted,
                                  "archive_compression": compression, "parquet_compression": "zstd"},
                "environment": {"python": sys.version.split()[0],
                                "packages": {name: importlib.metadata.version(name)
                                             for name in ("pyarrow", "langdetect")}},
                "counts": counts, "quality_findings": quality,
                "checks": {"source_attrition_reconciled": True, "master_round_trip": True,
                           "phase1b_population_reconciled": pilot_lines is None},
            }
            if pilot_lines is None:
                print("Auditing duplicates and preparing the language worksheet", file=sys.stderr, flush=True)
                duplicates = duplicate_audit(db)
                write_quarantine(db, stage, batch_size)
                excluded = sum(duplicates["quarantine_reasons"].values())
                if master_rows >= 10_000 and excluded / master_rows > 0.01:
                    raise ValueError("Modelling quarantine exceeds one percent; review the policy before locking.")
                results["duplicates"] = duplicates
                counts["modelling_quarantine"] = excluded
                groups = eligible_groups(db)
                paths, lock = lock_splits(db, stage, groups, seed, batch_size)
                results["split_lock"] = lock
                train_businesses = {key for (key,) in db.execute("SELECT business_id FROM assignment WHERE split='train'")}
                results["language"] = audit.write(stage / "language_annotation_worksheet.csv", train_businesses)
                print("Sampling from locked training data and checking manifests", file=sys.stderr, flush=True)
                results.update(cohorts(db, stage, groups, paths, lock, seed, batch_size, q1_sizes, q2_sizes))
                results["reviewer_overlap_exclusive"] = reviewer_overlap(db)
                results["checks"].update(check_leakage(db))
                counts["primary_split_rows"] = sum(item["reviews"] for item in results["splits"].values())
                if counts["primary_split_rows"] + excluded != master_rows:
                    raise ValueError("Modelling split and quarantine counts do not reconcile.")
            if archive_identity(archive) != fingerprints["archive_metadata"]:
                raise ValueError("Source archive changed during preparation.")
            results["execution"] = {
                "scan_seconds": scan_seconds, "elapsed_seconds": time.perf_counter() - started,
                "source_lines_per_scan_second": counts["source_lines"] / scan_seconds,
                "peak_process_rss_bytes": peak_bytes(), "master_bytes": master.stat().st_size,
                "source_decompressed_bytes_read": traversed, "temporary_index_bytes": db_path.stat().st_size,
                "projected_complete_master_bytes": (
                    round(master.stat().st_size / master_rows * profile["review"]["join_counts"]["restaurant"])
                    if master_rows and pilot_lines is not None else None
                ),
                "published_payload_bytes": sum(path.stat().st_size for path in stage.rglob("*") if path.is_file()),
            }
        (stage / "preparation_report.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Choose a new output path: {output}")
        stage.rename(output)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--profile", type=Path, default=Path("reports/results/phase1b-profile.json"))
    parser.add_argument("--lookup", type=Path, default=Path("data/interim/phase1b-business-lookup.parquet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-lines", type=int)
    parser.add_argument("--max-bytes", type=int, default=16 * 1024**3)
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run(args.archive, args.profile, args.lookup, args.output, pilot_lines=args.pilot_lines,
                 max_bytes=args.max_bytes, batch_size=args.batch_size, seed=args.seed)
    print(json.dumps({"scope": result["scope"], "counts": result["counts"], "execution": result["execution"]}, indent=2))


if __name__ == "__main__":
    main()
