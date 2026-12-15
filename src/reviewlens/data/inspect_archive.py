"""Inspect selected TAR members without extracting files or exposing record values."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import gzip
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import tarfile
import time
import zlib

BUSINESS = "yelp_academic_dataset_business.json"
REVIEW = "yelp_academic_dataset_review.json"
DEFAULT_MEMBERS = (BUSINESS, REVIEW)
DEFAULT_MAX_BYTES = 512 * 1024**2
DEFAULT_MAX_RECORD_BYTES = 1024**2
READ_CHUNK = 64 * 1024
REVIEW_FIELDS = {"review_id", "user_id", "business_id", "stars", "text", "date"}
BUSINESS_FIELDS = {"business_id", "categories"}


class BudgetReached(Exception):
    """A configured traversal or runtime bound was reached."""


class BoundedReader:
    def __init__(self, stream, max_bytes, deadline):
        self.stream = stream
        self.max_bytes = max_bytes
        self.deadline = deadline
        self.bytes_read = 0

    def check_time(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise BudgetReached("runtime_limit")

    def read(self, size):
        if size == 0:
            return b""
        self.check_time()
        remaining = self.max_bytes - self.bytes_read
        if not remaining:
            raise BudgetReached("traversal_limit")
        data = self.stream.read(min(size, remaining))
        self.bytes_read += len(data)
        return data


class InspectedTarInfo(tarfile.TarInfo):
    @classmethod
    def fromtarfile(cls, archive):
        try:
            return super().fromtarfile(archive)
        except tarfile.EOFHeaderError:
            archive.saw_end_marker = True
            raise

    def _proc_member(self, archive):
        extension_types = (
            tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE,
            tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK,
        )
        if self.type in extension_types and self.size > DEFAULT_MAX_RECORD_BYTES:
            raise BudgetReached("tar_metadata_limit")
        return super()._proc_member(archive)


def reject_constant(_value):
    raise ValueError("Non-standard JSON constant")


class Sample:
    def __init__(self, name):
        self.is_review = name == REVIEW
        self.is_business = name == BUSINESS
        self.expected = REVIEW_FIELDS if self.is_review else BUSINESS_FIELDS if self.is_business else set()
        self.count = 0
        self.valid = 0
        self.invalid = Counter()
        self.types = defaultdict(set)
        self.present = Counter()
        self.null = Counter()
        self.blank = Counter()
        self.stars = Counter()
        self.invalid_stars = 0
        self.lengths = []
        self.category_count = 0
        self.restaurant_count = 0

    def read(self, source, max_records, max_record_bytes, reader):
        while self.count < max_records:
            reader.check_time()
            line = source.readline(max_record_bytes + 1)
            if not line:
                return "member_end"
            self.count += 1
            if len(line) > max_record_bytes:
                self.invalid["oversized"] += 1
                if self.count < max_records:
                    while line and not line.endswith(b"\n"):
                        reader.check_time()
                        line = source.readline(READ_CHUNK)
                continue
            self.add(line)
        return "record_limit"

    def add(self, line):
        try:
            row = json.loads(line.decode("utf-8"), parse_constant=reject_constant)
        except (ValueError, RecursionError):
            self.invalid["malformed_json"] += 1
            return
        if not isinstance(row, dict):
            self.invalid["non_object_json"] += 1
            return
        self.valid += 1
        for key, value in row.items():
            self.types[key].add(type(value).__name__)
            self.present[key] += 1
            self.null[key] += value is None
            self.blank[key] += isinstance(value, str) and not value.strip()

        if self.is_review:
            stars = row.get("stars")
            if type(stars) in (int, float) and stars in (1, 2, 3, 4, 5):
                self.stars[int(stars)] += 1
            elif stars is not None:
                self.invalid_stars += 1
            if isinstance(row.get("text"), str) and row["text"].strip():
                self.lengths.append(len(row["text"].split()))

        if self.is_business:
            categories = row.get("categories")
            if isinstance(categories, str):
                tags = {tag.strip().casefold() for tag in categories.split(",")} - {""}
                if tags:
                    self.category_count += 1
                    self.restaurant_count += "restaurants" in tags

    def summary(self, stop_reason):
        fields = sorted(self.expected | self.types.keys())
        summary = {
            "statistics_scope": "whole_member" if stop_reason == "member_end" else "sample",
            "stop_reason": stop_reason,
            "records_seen": self.count,
            "valid_json_objects": self.valid,
            "invalid_records": dict(self.invalid),
            "invalid_record_count": sum(self.invalid.values()),
            "schema": {key: sorted(self.types[key]) for key in fields},
            "missing_values": {
                key: {"absent": self.valid - self.present[key], "null": self.null[key],
                      "blank": self.blank[key]}
                for key in fields
            },
        }
        if self.is_review:
            lengths = sorted(self.lengths)
            summary["rating_counts"] = {str(star): self.stars[star] for star in range(1, 6)}
            summary["invalid_ratings"] = self.invalid_stars
            summary["review_length_words"] = {
                "count": len(lengths),
                "min": lengths[0] if lengths else None,
                "median": statistics.median(lengths) if lengths else None,
                "p95": lengths[math.ceil(0.95 * len(lengths)) - 1] if lengths else None,
                "max": lengths[-1] if lengths else None,
            }
        if self.is_business:
            summary["restaurant_categories"] = {
                "restaurant_count": self.restaurant_count,
                "business_objects": self.valid,
                "with_categories": self.category_count,
                "share_of_categorised": (
                    self.restaurant_count / self.category_count if self.category_count else None
                ),
            }
        return summary


def inspect_archive(path, *, members=DEFAULT_MEMBERS, max_records=200,
                    max_bytes=DEFAULT_MAX_BYTES, max_seconds=30,
                    max_record_bytes=DEFAULT_MAX_RECORD_BYTES):
    """Inspect the first regular file matching each selected path or basename."""
    selected = tuple(dict.fromkeys(members))
    if not selected or min(max_records, max_bytes, max_record_bytes) <= 0:
        raise ValueError("Select members and specify positive record and byte limits.")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("Runtime limit must be positive and finite.")

    started = time.monotonic()
    deadline = None if max_seconds is None else started + max_seconds
    inventory = []
    samples = {}
    stop_reason = "archive_end"
    error = None
    with Path(path).open("rb") as raw:
        compression = "gzip" if raw.read(2) == b"\x1f\x8b" else "none"
        raw.seek(0)
        stream = gzip.GzipFile(fileobj=raw) if compression == "gzip" else nullcontext(raw)
        with stream as decompressed:
            reader = BoundedReader(decompressed, max_bytes, deadline)
            try:
                with tarfile.open(fileobj=reader, mode="r|", bufsize=READ_CHUNK,
                                  tarinfo=InspectedTarInfo) as archive:
                    for member in archive:
                        reader.check_time()
                        inventory.append({"name": member.name, "size_bytes": member.size})
                        basename = PurePosixPath(member.name).name
                        matches = [name for name in selected if name not in samples
                                   and name in (basename, member.name)]
                        if not matches or not member.isfile() or member.issparse():
                            continue
                        sample = Sample(basename)
                        member_stop = "read_error"
                        try:
                            with archive.extractfile(member) as source:
                                member_stop = sample.read(source, max_records, max_record_bytes, reader)
                        except BudgetReached as exc:
                            member_stop = str(exc)
                            raise
                        finally:
                            for name in matches:
                                samples[name] = sample.summary(member_stop)
                        if len(samples) == len(selected):
                            stop_reason = "selected_members_inspected"
                            break
                    else:
                        if not getattr(archive, "saw_end_marker", False) or (
                            archive.fileobj.read(tarfile.BLOCKSIZE) != bytes(tarfile.BLOCKSIZE)
                        ):
                            raise tarfile.ReadError("Missing valid TAR end markers.")
            except BudgetReached as exc:
                stop_reason = str(exc)
            except (tarfile.TarError, EOFError, OSError, zlib.error) as exc:
                stop_reason = "archive_error"
                error = f"{type(exc).__name__}: {exc}"

    uninspected = [name for name in selected if name not in samples]
    return {
        "compression": compression,
        "inventory_scope": "complete" if stop_reason == "archive_end" else "partial",
        "stop_reason": stop_reason,
        "error": error,
        "decompressed_bytes_read": reader.bytes_read,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "limits": {"records_per_member": max_records, "decompressed_bytes": max_bytes,
                   "seconds": max_seconds, "record_bytes": max_record_bytes},
        "members": inventory,
        "member_statistics": samples,
        "uninspected_members": uninspected,
        "missing_members": uninspected if stop_reason == "archive_end" else [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--member", action="append", help="Repeat to select paths or basenames.")
    parser.add_argument("--max-records", type=int, default=200, help="JSONL lines per selected member.")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES,
                        help="Maximum decompressed TAR bytes read, including read-ahead.")
    parser.add_argument("--max-seconds", type=float, default=30,
                        help="Cooperative runtime limit, checked between reads and records.")
    parser.add_argument("--max-record-bytes", type=int, default=DEFAULT_MAX_RECORD_BYTES,
                        help="Maximum bytes per JSONL line, including its newline.")
    args = parser.parse_args()
    try:
        report = inspect_archive(
            args.archive, members=args.member or DEFAULT_MEMBERS,
            max_records=args.max_records, max_bytes=args.max_bytes,
            max_seconds=args.max_seconds, max_record_bytes=args.max_record_bytes,
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(bool(report["error"] or report["uninspected_members"] or
                    any(item["stop_reason"] not in {"member_end", "record_limit"}
                        for item in report["member_statistics"].values())))


if __name__ == "__main__":
    raise SystemExit(main())
