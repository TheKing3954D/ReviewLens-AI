"""Read back an artifact manifest and independently verify every listed file."""

import argparse
import json
from pathlib import Path

from reviewlens.clustering.cohort import require, sha256_file, text_hash


def verify(root, manifest, protocol):
    data = json.loads(manifest.read_text())
    require(data["protocol_sha256"] == sha256_file(protocol), "Protocol fingerprint mismatch")
    for rel, expected in data["files"].items():
        path = (root / rel).resolve()
        require(path.is_relative_to(root.resolve()), "Invalid artifact location")
        require(sha256_file(path) == expected, f"Artifact fingerprint mismatch for {rel}")
    return {"verified_files": len(data["files"]), "protocol_sha256": data["protocol_sha256"]}


def verify_source_alignment(root):
    final = {}
    import pyarrow.parquet as pq
    from reviewlens.clustering.compare4c import read_shards

    source = pq.ParquetFile(root / "input/reviews.parquet")
    for condition in ("instruct", "spacy"):
        n_reviews, n_spans = 0, 0
        for batch, (table, _) in zip(
            source.iter_batches(batch_size=10), read_shards(root / condition, 10000), strict=True
        ):
            for original, extracted in zip(batch.to_pylist(), table.to_pylist(), strict=True):
                require(
                    all(
                        original[key] == extracted[key]
                        for key in ("review_id", "business_id", "text_sha256", "text")
                    ),
                    "Extracted review differs from locked source",
                )
                text = original["text"]
                require(text_hash(text) == original["text_sha256"], "Source text hash differs")
                coordinates = []
                for span in extracted["spans"]:
                    a, b, ca, cb = (
                        span[key] for key in ("start", "end", "context_start", "context_end")
                    )
                    require(
                        0 <= ca <= a < b <= cb <= len(text)
                        and text[a:b] == span["aspect"]
                        and text[ca:cb] == span["context"],
                        "Extracted span or context differs from source",
                    )
                    coordinates.append((a, b))
                require(coordinates == sorted(set(coordinates)), "Duplicated or unordered span")
                n_reviews += 1
                n_spans += len(coordinates)
        require(n_reviews == 10000, "Extraction prefix incomplete")
        final[condition] = {
            "source_rows_verified": n_reviews,
            "span_and_context_coordinates_verified": n_spans,
        }
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/task10"))
    parser.add_argument("--protocol", type=Path, default=Path("reports/results/task10/protocol.md"))
    parser.add_argument("--source-alignment", action="store_true")
    args = parser.parse_args()
    result = (
        verify_source_alignment(args.root)
        if args.source_alignment
        else verify(args.root, args.root / "artifact-manifest.json", args.protocol)
    )
    print(json.dumps(result, indent=2))
