"""Build a restricted local payload from already verified development artifacts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile

import joblib
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from reviewlens.data.prepare_archive import RANKED, sha256_file
from reviewlens.evaluation.rating_metrics import confusion, scores
from reviewlens.supervised.development import checked_parquet, read_json, require, rows
from reviewlens.supervised.distilbert_pilot import CONFIG_PATH, WEIGHTS, data

TRAIN = pa.schema([("review_id", pa.string()), ("text", pa.string()), ("stars", pa.int8())])
VAL = TRAIN.append(pa.field("logistic_prediction", pa.int8()))


def digest_ids(ids):
    digest = hashlib.sha256()
    for key in ids:
        digest.update(key.encode("utf-8") + b"\0")
    return digest.hexdigest()


def export(output):
    require(not output.exists(), "Choose a new payload directory.")
    dev = data()
    prior = read_json(Path("runs/phase3c/verification.json"))
    baseline_dir = Path("runs/phase3a/200000")
    baseline = read_json(baseline_dir / "metrics.json")
    prior_val = read_json(Path("runs/phase3b/validation/comparison.json"))
    prior_train = read_json(Path("runs/phase3b/distilbert-10000/training.json"))
    require(
        prior["gate_a"] == prior["gate_b"] == "passed"
        and prior["selector_sha256"] == baseline["selector_sha256"] == dev.gate["selector_sha256"]
        and baseline["gate_sha256"] == sha256_file(dev.path / "gate.json")
        and baseline["training_rows"] == 200_000
        and sha256_file(baseline_dir / "pipeline.joblib") == baseline["pipeline_sha256"],
        "Locked data or baseline provenance mismatch.",
    )
    rank_rows = sorted(
        (rank, key)
        for _, key, rank in rows(
            checked_parquet(
                Path("data/interim/phase2/development/q1_train_candidates.parquet"), RANKED
            )
        )
    )
    ids = [key for _, key in rank_rows]
    require(
        [rank for rank, _ in rank_rows] == list(range(1, 200_001))
        and len(set(ids)) == 200_000
        and digest_ids(ids) == prior["ordered_training_ids_sha256"],
        "Training identity order differs from the verified cohort.",
    )
    config = read_json(CONFIG_PATH)
    positions = sorted(random.Random(config["seed"] + 501).sample(range(dev.identity_count), 8192))
    import numpy as np

    require(
        hashlib.sha256(np.array(positions, dtype="<i8").tobytes()).hexdigest()
        == prior_train["selection_ordinals_sha256"],
        "Checkpoint selection subset changed.",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".kaggle-") as tmp:
        payload = Path(tmp) / "payload"
        payload.mkdir(mode=0o700)
        texts, labels = dev.training(200_000)
        require(
            {str(k): v for k, v in Counter(labels).items()} == baseline["training_ratings"],
            "Training label distribution drift.",
        )
        with pq.ParquetWriter(payload / "train.parquet", TRAIN, compression="zstd") as writer:
            for start in range(0, len(ids), 4096):
                end = start + 4096
                writer.write_table(
                    pa.Table.from_arrays(
                        [ids[start:end], texts[start:end], labels[start:end]], schema=TRAIN
                    )
                )
        del texts, labels
        model = joblib.load(baseline_dir / "pipeline.joblib")
        matrix = np.zeros((5, 5), dtype=np.int64)
        ordered_val = []
        cursor = offset = 0
        with (
            pq.ParquetWriter(payload / "validation.parquet", VAL, compression="zstd") as writer,
            pq.ParquetWriter(payload / "selection.parquet", VAL, compression="zstd") as subset,
            threadpool_limits(limits=2),
        ):
            for keys, batch in dev.aligned_validation(4096):
                texts, labels = (batch.column(i).to_pylist() for i in (0, 1))
                prediction = model.predict(texts)
                matrix += confusion(labels, prediction)
                table = pa.Table.from_arrays([keys, texts, labels, prediction], schema=VAL)
                writer.write_table(table)
                indexes = []
                while cursor < len(positions) and positions[cursor] < offset + len(keys):
                    indexes.append(positions[cursor] - offset)
                    cursor += 1
                if indexes:
                    subset.write_table(table.take(indexes))
                offset += len(keys)
                ordered_val.extend(keys)
        require(
            offset == 708_045
            and cursor == 8192
            and not set(ids).intersection(ordered_val)
            and digest_ids(ordered_val) == prior_val["first_to_last_review_ids_sha256"]
            and matrix.tolist()
            == baseline["validation"]["confusion_matrix_true_rows_predicted_columns"],
            "Validation alignment or reference predictions differ.",
        )
        (payload / "pretrained").mkdir()
        for name, digest in prior["pretrained_files_sha256"].items():
            require(sha256_file(WEIGHTS / name) == digest, "Pretrained artifact changed.")
            shutil.copyfile(WEIGHTS / name, payload / "pretrained" / name)
        manifest = {
            "configuration": config,
            "training_rows": 200000,
            "validation_rows": 708045,
            "selection_rows": 8192,
            "selection_positions": positions,
            "train_ids_sha256": digest_ids(ids),
            "validation_ids_sha256": digest_ids(ordered_val),
            "selection_ids_sha256": digest_ids(ordered_val[i] for i in positions),
            "training_ratings": baseline["training_ratings"],
            "logistic": scores(matrix),
            "split_lock_sha256": prior["split_lock_sha256"],
            "candidate_selector_sha256": prior["selector_sha256"]["candidate"],
            "validation_selector_sha256": prior["selector_sha256"]["validation"],
            "baseline_model_sha256": baseline["pipeline_sha256"],
            "files": {
                p.relative_to(payload).as_posix(): {
                    "sha256": sha256_file(p),
                    "bytes": p.stat().st_size,
                }
                for p in sorted(payload.rglob("*"))
                if p.is_file()
            },
        }
        (payload / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        require(not output.exists(), "Output appeared during export.")
        payload.rename(output)
    print(f"Local payload: {output}; manifest SHA-256: {sha256_file(output / 'manifest.json')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
