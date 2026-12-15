"""Authorised data and locked review identities for transformer development."""

import argparse
import json
from pathlib import Path

from reviewlens.data.prepare_archive import MANIFEST, sha256_file
from reviewlens.supervised.development import DevelopmentData, checked_parquet, ordered, require


def align_batches(batches, identities):
    seen_ids = set()
    for batch in batches:
        keys = []
        for _ in range(batch.num_rows):
            row = next(identities, None)
            require(
                row is not None and isinstance(row[1], str) and row[1] and row[1] not in seen_ids,
                "Missing or repeated validation review ID.",
            )
            keys.append(row[1])
            seen_ids.add(row[1])
        yield keys, batch
    require(next(identities, None) is None, "Validation selector has extra identities.")


class TransformerData(DevelopmentData):
    def __init__(self, cache, trust, phase2):
        super().__init__(cache, trust)
        self.selector = phase2 / "development/validation.parquet"
        require(
            sha256_file(self.selector) == self.gate["selector_sha256"]["validation"],
            "Locked validation identity hash mismatch.",
        )
        require(
            sha256_file(phase2 / "split-lock.json") == self.gate["split_lock_sha256"],
            "Locked split hash mismatch.",
        )
        for name, path in (
            ("candidate", phase2 / "development/q1_train_candidates.parquet"),
            ("quarantine", phase2 / "quarantine.parquet"),
        ):
            require(
                sha256_file(path) == self.gate["selector_sha256"][name],
                f"Verified {name} selector changed.",
            )
        self.identity_count = checked_parquet(self.selector, MANIFEST).metadata.num_rows
        require(
            self.identity_count == self.gate["counts"]["validation_rows"],
            "Validation selector and cache counts differ.",
        )

    def aligned_validation(self, batch_size):
        selectors = ordered(checked_parquet(self.selector, MANIFEST))
        yield from align_batches(self.validation(batch_size), selectors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = TransformerData(
        Path("data/interim/phase3a-development"),
        Path("configs/phase3a-gate.json"),
        Path("data/interim/phase2"),
    )
    record = {
        "status": "passed",
        "training_candidates": data.gate["q1_sizes"],
        "validation_rows": data.identity_count,
        "quarantine_rows": data.gate["counts"]["quarantine_rows"],
        "split_lock_sha256": data.gate["split_lock_sha256"],
        "selector_sha256": data.gate["selector_sha256"],
        "development_gate_sha256": sha256_file(data.path / "gate.json"),
        "test_reviews_decoded": 0,
    }
    with args.output.open("x") as out:
        json.dump(record, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
