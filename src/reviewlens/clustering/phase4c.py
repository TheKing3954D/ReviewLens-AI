"""Build and process the exact ranked, training-only Q2 prefixes."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from .cohort import LOCK, Q2, SCHEMA, materialise, require, sha256_file, source_metadata
from .pilot import run_batches

COHORTS = (3000, 5000, 10000)


def prepare(phase2, archive, target):
    require(not target.exists(), "Prepared cohort already exists")
    metadata = source_metadata(phase2, 10000, 10000, 42)
    rows = sorted(materialise(archive, metadata), key=lambda row: row["rank"])
    require([row["rank"] for row in rows] == list(range(1, 10001)), "Q2 order differs")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "commit"
        stage.mkdir(mode=0o700)
        path = stage / "reviews.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path, compression="zstd")
        report = {"phase2_lock": LOCK, "selector_sha256": Q2, "reviews_sha256": sha256_file(path),
                  "prefixes": {}}
        for n in COHORTS:
            prefix = rows[:n]
            report["prefixes"][n] = {"ratings": dict(Counter(row["stars"] for row in prefix)),
                                      "businesses": len({row["business_id"] for row in prefix})}
        (stage / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("prepare", "instruct", "spacy", "embedding"))
    parser.add_argument("--input", type=Path, default=Path("artifacts/task10/input"))
    parser.add_argument("--phase2", type=Path, default=Path("data/interim/phase2"))
    parser.add_argument("--archive", type=Path, default=Path("yelp_dataset.tar"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--source-kind", choices=("instruct", "spacy"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int, choices=COHORTS, default=10000)
    parser.add_argument("--available", action="store_true", help="Embed only the contiguous committed extraction prefix")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.kind == "prepare":
        prepare(args.phase2, args.archive, args.input)
        return
    require(args.output is not None, "Specify output")
    lock = args.input / "manifest.json"
    manifest = json.loads(lock.read_text())
    data = args.input / "reviews.parquet"
    require((manifest["phase2_lock"], manifest["selector_sha256"]) == (LOCK, Q2)
            and sha256_file(data) == manifest["reviews_sha256"], "Cohort fingerprint differs")
    if args.available:
        require(args.kind == "embedding" and args.source is not None and args.batch == 10,
                "Available mode is for an aligned embedding source")
        ready = 0
        while ready < args.limit and (args.source / f"{ready // 10:07}" / "receipt.json").exists():
            ready += 10
        require(ready > 0, "No contiguous extraction batch is ready")
        args.limit = ready
    args.manifest = sha256_file(lock)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.output / ".writer.lock").open("ab") as writer_lock:
        fcntl.flock(writer_lock, fcntl.LOCK_EX)
        result = run_batches(args, pq.ParquetFile(data), 10000)
    result.update({"input_sha256": manifest["reviews_sha256"], "cohort_manifest_sha256": args.manifest})
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
