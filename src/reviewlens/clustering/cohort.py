"""Prepare a bounded Q2 cohort from fingerprinted training selectors."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import tempfile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from reviewlens.data.inspect_archive import DEFAULT_MAX_RECORD_BYTES, REVIEW
from reviewlens.data.prepare_archive import sha256_file
from reviewlens.data.profile_archive import open_archive, rating

LOCK = "7f83e1c27ea1046f4aa9f17bd67ca5ab892078096db3a2b34564ea41178f079c"
Q2 = "16f375248118b3f71f67b0f447da84c2fbe1e211065f026cf7ec2dbef8bff431"
ALLOCATION = {"calibration": 50, "development": 100, "evaluation": 200, "pilot": 100}
SCHEMA = pa.schema([
    ("rank", pa.int32()), ("source_row", pa.int64()), ("review_id", pa.string()),
    ("business_id", pa.string()), ("words", pa.int32()), ("stars", pa.int8()),
    ("text_sha256", pa.string()), ("text", pa.string()),
])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def selected_rows(path, selectors, columns):
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        yield from batch.filter(pc.is_in(batch["source_row"], value_set=selectors)).to_pylist()


def source_metadata(root, size, prefix, seed):
    lock = root / "split-lock.json"
    selector = root / "development/q2_development_candidates.parquet"
    training = root / "development/train.parquet"
    require(sha256_file(lock) == LOCK and sha256_file(selector) == Q2, "Phase 2 selector changed")
    require(sha256_file(training) == json.loads(lock.read_text())["manifest_sha256"]["train"],
            "Locked training manifest changed")
    rows = pq.read_table(selector).sort_by("rank").slice(0, prefix).to_pylist()
    require(size <= prefix <= 10000 and len(rows) == prefix, "Invalid sample size or rank prefix")
    chosen = random.Random(seed).sample(rows, size)
    identities = {row["source_row"]: row for row in chosen}
    keys = pa.array(list(identities), type=pa.int64())
    train = list(selected_rows(training, keys, ["source_row", "review_id"]))
    require(len(train) == size and all(row["review_id"] == identities[row["source_row"]]["review_id"]
                                      for row in train), "Q2 row outside locked training")
    fields = ["source_row", "review_id", "business_id", "word_count", "text_hash"]
    master = list(selected_rows(root / "restaurant_master.parquet", keys, fields))
    require(len(master) == len({row["source_row"] for row in master})
            == len({row["business_id"] for row in master}) == size, "Repeated or missing Q2 identity")
    for row in master:
        identity = identities[row["source_row"]]
        require(identity["review_id"] == row["review_id"], "Master identity mismatch")
        row["rank"] = identity["rank"]
    return sorted(master, key=lambda row: row["source_row"])


def materialise(archive, metadata):
    wanted = iter(metadata)
    target = next(wanted, None)
    with open_archive(archive, 16 * 1024**3) as (tar, _, _):
        for member in tar:
            if PurePosixPath(member.name).name != REVIEW or not member.isfile():
                continue
            with tar.extractfile(member) as stream:
                ordinal = 0
                while target is not None:
                    raw = stream.readline(DEFAULT_MAX_RECORD_BYTES + 1)
                    require(raw and len(raw) <= DEFAULT_MAX_RECORD_BYTES, "Invalid review member line")
                    ordinal += 1
                    if ordinal != target["source_row"]:
                        continue
                    row = json.loads(raw)
                    stars = rating(row["stars"])
                    digest = text_hash(row["text"])
                    require(row["review_id"] == target["review_id"]
                            and row["business_id"] == target["business_id"]
                            and digest == target["text_hash"].hex()
                            and len(row["text"].split()) == target["word_count"] and stars is not None,
                            "Authorised review differs from Phase 2 metadata")
                    yield {"rank": target["rank"], "source_row": ordinal, "review_id": row["review_id"],
                           "business_id": row["business_id"], "words": target["word_count"],
                           "stars": stars, "text_sha256": digest, "text": row["text"]}
                    target = next(wanted, None)
            break
    require(target is None, "Authorised review missing from source")


def length_band(words):
    return "1–49" if words < 50 else "50–99" if words < 100 else "100+"


def allocate(rows, allocation, seed):
    """Allocate exact quotas, balancing composition across joint rating/length strata."""
    rng = random.Random(seed)
    require(sum(allocation.values()) == len(rows), "Quotas must cover the sample")
    strata = {}
    for row in rows:
        strata.setdefault((row["stars"], length_band(row["words"])), []).append(row)
    groups = {name: [] for name in allocation}
    for key in sorted(strata):
        stratum = strata[key]
        rng.shuffle(stratum)
        local = Counter()
        for index, row in enumerate(stratum, 1):
            eligible = [name for name in groups if len(groups[name]) < allocation[name]]
            rng.shuffle(eligible)
            name = max(eligible, key=lambda label: (
                index * allocation[label] / len(rows) - local[label],
                (allocation[label] - len(groups[label])) / allocation[label],
            ))
            groups[name].append(row)
            local[name] += 1
    for group in groups.values():
        rng.shuffle(group)
    return groups


def prepare(root, archive, output, seed=42):
    require(not output.exists(), "Cohort already exists")
    metadata = source_metadata(root, sum(ALLOCATION.values()), 10000, seed)
    rows = list(materialise(archive, metadata))
    groups = allocate(rows, ALLOCATION, seed + 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        stage = Path(staging) / "cohort"
        stage.mkdir(mode=0o700)
        manifest = {"seed": seed, "allocation_seed": seed + 1, "rank_prefix": 10000,
                    "phase2_lock_sha256": LOCK, "q2_sha256": Q2, "subsets": {}}
        for name, subset in groups.items():
            path = stage / f"{name}.parquet"
            pq.write_table(pa.Table.from_pylist(subset, schema=SCHEMA), path, compression="zstd")
            path.chmod(0o400)
            manifest["subsets"][name] = {
                "count": len(subset), "sha256": sha256_file(path),
                "ratings": dict(Counter(row["stars"] for row in subset)),
                "length_bands": dict(Counter(length_band(row["words"]) for row in subset)),
                "members": [{key: row[key] for key in ("rank", "source_row", "review_id", "business_id",
                                                       "text_sha256")} for row in subset],
            }
        lock = stage / "manifest.json"
        lock.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        lock.chmod(0o400)
        stage.rename(output)


def open_subset(root, name, expected_manifest):
    lock = root / "manifest.json"
    require(sha256_file(lock) == expected_manifest, "Annotation manifest fingerprint mismatch")
    subsets = json.loads(lock.read_text())["subsets"]
    all_members = [row for subset in subsets.values() for row in subset["members"]]
    for key in ("review_id", "business_id", "source_row"):
        require(len({row[key] for row in all_members}) == len(all_members), "Cohorts overlap")
    subset = subsets[name]
    path = root / f"{name}.parquet"
    require(sha256_file(path) == subset["sha256"], "Subset fingerprint mismatch")
    return pq.ParquetFile(path), subset["count"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2", type=Path, default=Path("data/interim/phase2"))
    parser.add_argument("--archive", type=Path, default=Path("yelp_dataset.tar"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.phase2, args.archive, args.output)
    print(sha256_file(args.output / "manifest.json"))
