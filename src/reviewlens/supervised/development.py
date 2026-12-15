"""Verify Phase 2 and expose only authorised development rows."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
from heapq import merge
import json
from pathlib import Path, PurePosixPath
import tempfile
import time

import pyarrow as pa
import pyarrow.parquet as pq

from reviewlens.data.inspect_archive import DEFAULT_MAX_RECORD_BYTES, REVIEW
from reviewlens.data.prepare_archive import (
    MASTER,
    MANIFEST,
    QUARANTINE,
    RANKED,
    sha256_file,
    write_rows,
)
from reviewlens.data.prepare_splits import nested_ranks
from reviewlens.data.profile_archive import archive_identity, open_archive, rating

TRAIN = pa.schema([("rank", pa.int32()), ("text", pa.string()), ("stars", pa.int8())])
VALIDATION = pa.schema(
    [
        ("text", pa.string()),
        ("stars", pa.int8()),
        ("business_id", pa.string()),
        ("word_count", pa.uint32()),
    ]
)


class GateError(ValueError):
    """A mandatory integrity assertion failed."""


class TestAccessError(PermissionError):
    """Development does not provide held-out evaluation."""


def require(condition, message):
    if not condition:
        raise GateError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_parquet(path, schema):
    file = pq.ParquetFile(path)
    require(file.schema_arrow == schema, f"Unexpected schema for {path.name}.")
    return file


def rows(file, columns=None, batch_size=20_000):
    for batch in file.iter_batches(columns=columns, batch_size=batch_size):
        yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)


def ordered(file, columns=None):
    previous = 0
    for row in rows(file, columns):
        require(type(row[0]) is int and row[0] > previous, "Unsorted or repeated source row.")
        previous = row[0]
        yield row


def check_master_hash(master, expected):
    digest = hashlib.sha256()
    # The held-out text and rating columns are never requested from the master.
    for batch in master.iter_batches(columns=["text_hash"]):
        hashes = batch.column(0)
        require(hashes.null_count == 0, "Master contains a null text digest.")
        digest.update(
            memoryview(hashes.buffers()[1])[hashes.offset * 32 : (hashes.offset + len(hashes)) * 32]
        )
    require(digest.hexdigest() == expected, "Master ordered text digest differs from Phase 2.")


def candidate_map(file, reported, seed, train_count):
    sizes = sorted(map(int, reported))
    expected = nested_ranks(train_count, sizes, seed + 1)
    require(
        len(expected) == max(sizes), "Candidate capacity differs from the recorded cohort sizes."
    )
    result = {}
    ids = set()
    for source, review, rank in rows(file):
        require(
            type(source) is int
            and source > 0
            and isinstance(review, str)
            and review
            and type(rank) is int
            and source not in result
            and review not in ids,
            "Invalid or duplicate candidate selector.",
        )
        result[source] = (review, rank)
        ids.add(review)
    require(
        sorted(rank for _, rank in result.values()) == list(range(1, max(sizes) + 1))
        and all(reported[str(size)]["reviews"] == size for size in sizes),
        "Ranks do not define the recorded nested cohorts.",
    )
    return result, expected


def verify_selectors(master, train, validation, quarantine, candidates, expected_ranks):
    selected = {}
    master_rows = ordered(
        master, ["source_row", "review_id", "business_id", "text_hash", "word_count"]
    )
    current = next(master_rows, None)
    businesses = {"train": set(), "validation": set()}
    validation_ids = set()
    excluded_ids = set()
    train_rank = 0
    previous = 0
    for source, review, scope in merge(
        ((x, y, "train") for x, y in ordered(train)),
        ((x, y, "validation") for x, y in ordered(validation)),
        ((x, y, "quarantine") for x, y, _ in ordered(quarantine)),
    ):
        require(source > previous, "A source row occurs in multiple selectors.")
        previous = source
        while current is not None and current[0] < source:
            current = next(master_rows, None)
        require(
            current is not None and current[:2] == (source, review),
            "Unknown or mismatched source row/review ID.",
        )
        _, _, business, digest, words = current
        candidate = candidates.get(source)
        if scope == "quarantine":
            excluded_ids.add(review)
            require(candidate is None, "A quarantined row entered the candidates.")
            continue
        businesses[scope].add(business)
        if scope == "train":
            expected = expected_ranks.get(train_rank)
            require(
                candidate == ((review, expected) if expected is not None else None),
                "Candidate does not match the deterministic training-only draw.",
            )
            train_rank += 1
            if candidate:
                selected[source] = (review, business, digest, words, candidate[1])
        else:
            require(
                candidate is None and review not in validation_ids,
                "Candidate overlap or repeated validation ID.",
            )
            validation_ids.add(review)
            selected[source] = (review, business, digest, words, None)
    candidate_ids = {review for review, _ in candidates.values()}
    require(
        not (candidate_ids & validation_ids or excluded_ids & (candidate_ids | validation_ids)),
        "A quarantined or held-back review ID entered development.",
    )
    require(
        len(selected) == len(candidates) + len(validation_ids),
        "Selector references absent from development.",
    )
    require(
        not businesses["train"] & businesses["validation"],
        "Training and validation share a business.",
    )
    return selected, {scope: len(keys) for scope, keys in businesses.items()}


def materialise(archive, stage, selected, batch_size):
    pending = iter(selected.items())
    target = next(pending, None)
    counts = {"train": Counter(), "validation": Counter()}
    volume = Counter()
    with ExitStack() as stack:
        writers = {
            scope: stack.enter_context(
                pq.ParquetWriter(stage / f"{scope}.parquet", schema, compression="zstd")
            )
            for scope, schema in (("train", TRAIN), ("validation", VALIDATION))
        }
        buffers = {"train": [], "validation": []}
        tar, _, _ = stack.enter_context(open_archive(archive, 16 * 1024**3))
        for member in tar:
            if PurePosixPath(member.name).name != REVIEW or not member.isfile():
                continue
            with tar.extractfile(member) as stream:
                ordinal = 0
                while target is not None:
                    raw = stream.readline(DEFAULT_MAX_RECORD_BYTES + 1)
                    require(
                        raw and len(raw) <= DEFAULT_MAX_RECORD_BYTES,
                        "Premature end or oversized source line.",
                    )
                    ordinal += 1
                    if ordinal != target[0]:
                        continue
                    review, business, digest, words, rank = target[1]
                    row = json.loads(raw)
                    text = row.get("text")
                    stars = rating(row.get("stars"))
                    require(
                        row.get("review_id") == review
                        and row.get("business_id") == business
                        and isinstance(text, str)
                        and hashlib.sha256(text.encode("utf-8")).digest() == digest
                        and len(text.split()) == words
                        and stars is not None,
                        "Authorised source row does not match the master text, identity, or schema.",
                    )
                    if rank is None:
                        scope, schema, record = (
                            "validation",
                            VALIDATION,
                            (text, stars, business, words),
                        )
                        volume[business] += 1
                    else:
                        scope, schema, record = "train", TRAIN, (rank, text, stars)
                    counts[scope][stars] += 1
                    buffers[scope].append(record)
                    if len(buffers[scope]) >= batch_size:
                        write_rows(writers[scope], schema, buffers[scope])
                        buffers[scope].clear()
                    target = next(pending, None)
            break
        require(target is None, "Some authorised rows were not found in the review member.")
        for scope, schema in (("train", TRAIN), ("validation", VALIDATION)):
            write_rows(writers[scope], schema, buffers[scope])
    return {
        scope: {str(k): values[k] for k in range(1, 6)} for scope, values in counts.items()
    }, volume


def verify(root, archive, trust, output, *, batch_size=10_000):
    started = time.perf_counter()
    require(batch_size > 0, "Batch size must be positive.")
    report_path = root / "preparation_report.json"
    lock_path = root / "split-lock.json"
    trust_record = read_json(trust)
    report_sha, lock_sha = sha256_file(report_path), sha256_file(lock_path)
    require(
        report_sha == trust_record["phase2_report_sha256"]
        and lock_sha == trust_record["split_lock_sha256"],
        "Phase 2 report or split lock differs from the trusted fingerprint.",
    )
    report, lock = read_json(report_path), read_json(lock_path)
    require(
        report["split_lock"] == lock and report["scope"] == "complete_review_member",
        "Split lock does not match the complete Phase 2 report.",
    )
    for field in (
        "master_round_trip",
        "phase1b_population_reconciled",
        "source_attrition_reconciled",
    ):
        require(report["checks"][field] is True, f"Phase 2 check did not pass: {field}.")
    for field in (
        "cross_split_businesses",
        "cross_split_exact_text_groups",
        "primary_rows_with_duplicate_review_id",
    ):
        require(report["checks"][field] == 0, f"Phase 2 leakage check failed: {field}.")
    require(
        archive_identity(archive) == report["fingerprints"]["archive_metadata"],
        "Archive fingerprint mismatch.",
    )
    locations = {
        "train": root / "development/train.parquet",
        "validation": root / "development/validation.parquet",
        "test": root / "heldout/test.parquet",
    }
    for scope, path in locations.items():
        require(
            sha256_file(path) == lock["manifest_sha256"][scope],
            f"Locked {scope} selector hash mismatch.",
        )
    # The test selector has been hashed as opaque bytes only.
    master = checked_parquet(root / "restaurant_master.parquet", MASTER)
    train = checked_parquet(locations["train"], MANIFEST)
    validation = checked_parquet(locations["validation"], MANIFEST)
    quarantine_path = root / "quarantine.parquet"
    candidate_path = root / "development/q1_train_candidates.parquet"
    quarantine = checked_parquet(quarantine_path, QUARANTINE)
    candidate = checked_parquet(candidate_path, RANKED)
    for file, count in (
        (master, report["counts"]["master_rows"]),
        (train, report["splits"]["train"]["reviews"]),
        (validation, report["splits"]["validation"]["reviews"]),
        (quarantine, report["counts"]["modelling_quarantine"]),
    ):
        require(file.metadata.num_rows == count, "Parquet metadata count differs from Phase 2.")
    check_master_hash(master, report["fingerprints"]["ordered_source_text_digests_sha256"])
    candidates, expected = candidate_map(
        candidate, report["q1"], lock["seed"], train.metadata.num_rows
    )
    selected, businesses = verify_selectors(
        master, train, validation, quarantine, candidates, expected
    )
    require(
        all(businesses[k] == report["splits"][k]["businesses"] for k in businesses),
        "Development business counts differ from Phase 2.",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    print(
        "Verified selector integrity and isolation. Building the development-only cache.",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix=".phase3a-gate-", dir=output.parent) as temporary:
        stage = Path(temporary) / "development"
        stage.mkdir(mode=0o700)
        ratings, volumes = materialise(archive, stage, selected, batch_size)
        require(
            ratings["train"] == report["q1"][str(len(candidates))]["ratings"]
            and ratings["validation"] == report["splits"]["validation"]["ratings"],
            "Retrieved labels differ from Phase 2 distributions.",
        )
        require(
            archive_identity(archive) == report["fingerprints"]["archive_metadata"],
            "Archive changed during verification.",
        )
        (stage / "validation_volumes.json").write_text(
            json.dumps(volumes, sort_keys=True), encoding="utf-8"
        )
        evidence = {
            "status": "passed",
            "phase2_report_sha256": report_sha,
            "split_lock_sha256": lock_sha,
            "selector_sha256": {
                **lock["manifest_sha256"],
                "candidate": sha256_file(candidate_path),
                "quarantine": sha256_file(quarantine_path),
            },
            "checks": {
                "schemas_and_counts": "matched Phase 2 schemas and Parquet footer counts",
                "split_integrity": "pinned Phase 2 report and lock; all selector hashes verified",
                "memberships": "source-row and review-ID joins; deterministic training rank replay; quarantine disjoint",
                "text_integrity": "master ordered digest matched; every retrieved development text rehashed from its source",
                "leakage": "replayed development business isolation and reused verified Phase 2 full-split invariants",
                "test_isolation": "test selector hashed as opaque bytes; only authorised development JSON rows decoded",
            },
            "counts": {
                "candidate_rows": len(candidates),
                "validation_rows": validation.metadata.num_rows,
                "training_selector_rows": train.metadata.num_rows,
                "quarantine_rows": quarantine.metadata.num_rows,
                "test_selector_rows_reported_by_phase2": report["splits"]["test"]["reviews"],
                "test_rows_decoded": 0,
                "development_businesses": businesses,
            },
            "q1_sizes": sorted(map(int, report["q1"])),
            "ratings": ratings,
            "cache_sha256": {
                name: sha256_file(stage / name)
                for name in ("train.parquet", "validation.parquet", "validation_volumes.json")
            },
            "limitations": [
                "The compressed archive is sequential; skipped source bytes are traversed as opaque lines.",
                "Cross-test invariants rely on Phase 2 evidence and locked manifest hashes.",
            ],
            "elapsed_seconds": time.perf_counter() - started,
        }
        (stage / "gate.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return evidence


class DevelopmentData:
    def __init__(self, path, trust):
        self.path = path
        self.gate = read_json(path / "gate.json")
        anchors = read_json(trust)
        require(
            self.gate["status"] == "passed"
            and all(self.gate[key] == value for key, value in anchors.items()),
            "A valid verification gate is required before development access.",
        )
        for name in ("train.parquet", "validation.parquet", "validation_volumes.json"):
            require(
                sha256_file(path / name) == self.gate["cache_sha256"][name],
                "Development cache changed.",
            )

    def training(self, size):
        require(size in self.gate["q1_sizes"], "Unknown locked candidate size.")
        file = checked_parquet(self.path / "train.parquet", TRAIN)
        selected = sorted((rank, text, stars) for rank, text, stars in rows(file) if rank <= size)
        require(
            [item[0] for item in selected] == list(range(1, size + 1)),
            "Training ranks are incomplete.",
        )
        return [text for _, text, _ in selected], [stars for _, _, stars in selected]

    def validation(self, batch_size):
        yield from checked_parquet(self.path / "validation.parquet", VALIDATION).iter_batches(
            batch_size=batch_size
        )

    def validation_volumes(self):
        return read_json(self.path / "validation_volumes.json")

    def test(self):
        raise TestAccessError(
            "Held-out access requires a separately authorised final-evaluation workflow."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/interim/phase2"))
    parser.add_argument("--archive", type=Path, default=Path("yelp_dataset.tar"))
    parser.add_argument("--trust", type=Path, default=Path("configs/phase3a-gate.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        evidence = verify(args.root, args.archive, args.trust, args.output)
    except (GateError, OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Verification gate failed: {exc}\n")
    print(json.dumps({"status": evidence["status"], **evidence["counts"]}, indent=2))


if __name__ == "__main__":
    main()
