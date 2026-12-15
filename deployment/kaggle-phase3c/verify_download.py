"""Independently verify a downloaded native or live recovery store on the Mac."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from kaggle_runner import parquet_batches, training_complete, verified_predictions, verify
from rating_metrics import confusion, scores
from recovery import Store, require, sha


def metrics_match(calculated, recorded):
    if isinstance(calculated, dict):
        return calculated.keys() == recorded.keys() and all(
            metrics_match(value, recorded[key]) for key, value in calculated.items()
        )
    if isinstance(calculated, float):
        return isinstance(recorded, (int, float)) and math.isclose(
            calculated, recorded, rel_tol=1e-12, abs_tol=1e-12
        )
    return calculated == recorded


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", type=Path, required=True)
    cli.add_argument("--snapshot-sha256", required=True)
    cli.add_argument("--restore", type=Path, required=True)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--manifest-sha256")
    args = cli.parse_args()
    store = Store(args.store, read_only=True)
    require(
        sha(store.path / "latest.json") == args.snapshot_sha256,
        "Downloaded manifest fingerprint differs.",
    )
    identity = store.read()["identity"]
    store.restore(args.restore, identity)
    print("Snapshot manifest and all file checksums verified.")
    if args.data is None:
        return
    require(
        args.manifest_sha256 and identity["manifest_sha256"] == args.manifest_sha256,
        "Snapshot payload identity differs.",
    )
    manifest = verify(args.data, args.manifest_sha256)
    training = training_complete(args.restore / "training.json", identity)
    end = json.loads((args.restore / "comparison.json").read_text())
    marker = json.loads((args.restore / "predictions/identity.json").read_text())
    expected_eval = {
        "training_sha256": sha(args.restore / "training.json"),
        "validation_sha256": manifest["files"]["validation.parquet"]["sha256"],
    }
    require(
        end["identity"] == identity
        and end["validation_identity"] == marker == expected_eval
        and end["test_accessed"] is False,
        "Evaluation provenance differs.",
    )
    selected = training["selected"]["checkpoint"]
    from recovery import relative

    require(
        all(
            sha(args.restore / relative(selected["directory"]) / relative(name)) == digest
            for name, digest in selected["files"].items()
        ),
        "Selected weight fingerprints differ.",
    )
    neural = np.zeros((5, 5), dtype=np.int64)
    reference = neural.copy()
    expected = {"identity.json"}
    for i, batch in enumerate(parquet_batches(args.data / "validation.parquet")):
        shard = args.restore / "predictions" / f"{i:05d}.parquet"
        proof = shard.with_suffix(".json")
        result = verified_predictions(shard, proof, batch)
        expected.update((shard.name, proof.name))
        neural += confusion(result["stars"], result["distilbert"])
        reference += confusion(result["stars"], result["logistic"])
    require(
        {p.name for p in (args.restore / "predictions").iterdir()} == expected
        and int(neural.sum()) == end["reviews"] == 708_045
        and end["review_ids_sha256"] == manifest["validation_ids_sha256"]
        and metrics_match(scores(neural), end["distilbert"])
        and metrics_match(scores(reference), end["logistic"])
        and metrics_match(scores(reference), manifest["logistic"]),
        "Prediction completeness or metric reconciliation failed.",
    )
    for name in ("macro_f1", "accuracy", "ordinal_mae"):
        require(
            metrics_match(end["distilbert"][name] - end["logistic"][name], end[f"{name}_delta"]),
            "Reported model difference does not reconcile.",
        )
    print("Verified selected checkpoint, 708,045 aligned predictions, and both sets of metrics.")


if __name__ == "__main__":
    main()
