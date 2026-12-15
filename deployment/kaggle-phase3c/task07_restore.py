"""Offline, fail-closed restoration of the pinned Phase 3C publication."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import stat
import tarfile
import tempfile
import zipfile

from kaggle_runner import training_complete, verify
from recovery import Store, atomic_json, fingerprint, relative, require, sha

EXPECTED = {
    "best_sha256": "31ae97251e0fc9f012bfeed4f2b0cf01e7d34fb36d7d3d4561ad71d5db83d317",
    "recovery_sha256": "ee23d93208177371b201c5aa844498bb4de493f7c0d29e85dcd78484f4c3dde9",
    "snapshot_sha256": "1e883d68fe2e297c4619926b8114ce0fa6b17e6e8f6c0b67712c2315a3ff8325",
}
PUBLICATION = "392a6e3e16f36ac3c885a152b9d257541824acb153cfd00e22a770983f60f75f"
PAYLOAD = "72e1c9df5aea49ce7b7c3f4612024282477c0f2f555c686b88192bbf79290450"
CHECKPOINT_FILES = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}


def members(tar):
    result = {}
    for item in tar:
        require(
            item.isfile()
            and relative(item.name).as_posix() == item.name
            and item.name not in result
            and item.size >= 0,
            "Unsafe or repeated TAR member.",
        )
        result[item.name] = item
    return result


def stream_hash(stream):
    with stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_member(tar, items, name):
    require(name in items and items[name].size <= 2**20, "Missing or oversized metadata member.")
    with tar.extractfile(items[name]) as stream:
        return json.load(stream)


def check_config(config):
    require(
        config["model_type"] == "distilbert"
        and config["architectures"] == ["DistilBertForSequenceClassification"]
        and config["id2label"] == {str(i): str(i + 1) for i in range(5)}
        and config["label2id"] == {str(i + 1): i for i in range(5)}
        and config["max_position_embeddings"] == 512
        and (config["dim"], config["hidden_dim"], config["n_layers"], config["n_heads"])
        == (768, 3072, 6, 12),
        "Unexpected DistilBERT architecture or rating mapping.",
    )


def verify_publication(metadata, expected):
    require(
        metadata == expected, "Publication metadata does not match the independently pinned hashes."
    )


def inspect_download(models, stack, expected=EXPECTED, publication=PUBLICATION):
    files = {
        "best-model.bin": expected["best_sha256"],
        "recovery.bin": expected["recovery_sha256"],
        "publication.json": publication,
    }
    originals = {}
    for name, digest in files.items():
        path = models / "archive" / name
        require(
            path.is_file() and not path.is_symlink() and sha(path) == digest,
            f"Checksum failure: {name}",
        )
        originals[name] = {"bytes": path.stat().st_size, "sha256": digest}
    verify_publication(json.loads((models / "archive/publication.json").read_text()), expected)
    zip_path = models / "archive.zip"
    require(zip_path.is_file() and not zip_path.is_symlink(), "ZIP is missing or is a link.")
    with zipfile.ZipFile(zip_path) as z:
        entries = z.infolist()
        require(
            len(entries) == len(files) and {e.filename for e in entries} == set(files),
            "Unexpected ZIP members.",
        )
        for e in entries:
            require(
                stat.S_IFMT(e.external_attr >> 16) in (0, stat.S_IFREG)
                and e.file_size == originals[e.filename]["bytes"],
                "Unsafe ZIP entry or size mismatch.",
            )
            require(
                stream_hash(z.open(e)) == files[e.filename], "ZIP member CRC or checksum mismatch."
            )
    originals["archive.zip"] = {"bytes": zip_path.stat().st_size, "sha256": sha(zip_path)}
    recovery = stack.enter_context(tarfile.open(models / "archive/recovery.bin", "r:"))
    best = stack.enter_context(tarfile.open(models / "archive/best-model.bin", "r:"))
    recovery_items, best_items = members(recovery), members(best)
    require(
        "latest.json" in recovery_items
        and stream_hash(recovery.extractfile(recovery_items["latest.json"]))
        == expected["snapshot_sha256"],
        "Recovery snapshot digest mismatch.",
    )
    manifest = read_member(recovery, recovery_items, "latest.json")
    require(
        manifest["format"] == 1 and manifest["identity"]["manifest_sha256"] == PAYLOAD,
        "Snapshot protocol or payload mismatch.",
    )
    logical = manifest["files"]
    allowed = re.compile(
        r"(?:identity\.json|latest\.json|best\.json|training\.json|comparison\.json|confusion\.csv|state-[a-z0-9_]+/checkpoint\.pt|epoch-[12]-[a-f0-9]{64}/(?:config\.json|model\.safetensors|tokenizer\.json|tokenizer_config\.json)|predictions/(?:identity\.json|[0-9]{5}\.(?:json|parquet)))"
    )
    require(all(allowed.fullmatch(name) for name in logical), "Unexpected logical recovery path.")
    names = {"blobs/" + fingerprint(value) for value in logical.values()}
    require(set(recovery_items) == names | {"latest.json"}, "Missing or extra recovery blobs.")
    for name in names:
        require(
            stream_hash(recovery.extractfile(recovery_items[name])) == name.split("/")[1],
            "Recovery blob checksum mismatch.",
        )
    require(set(best_items) == CHECKPOINT_FILES | {"best.json"}, "Unexpected best-model files.")
    selected = read_member(best, best_items, "best.json")
    directory = relative(selected["checkpoint"]["directory"]).as_posix()
    expected_files = selected["checkpoint"]["files"]
    require(set(expected_files) == CHECKPOINT_FILES, "Best-model manifest incomplete.")
    for name, digest in expected_files.items():
        require(
            stream_hash(best.extractfile(best_items[name]))
            == digest
            == logical[f"{directory}/{name}"],
            "Best weights do not match the recovery model.",
        )
    require(
        stream_hash(best.extractfile(best_items["best.json"])) == logical["best.json"],
        "Selection record differs.",
    )
    check_config(read_member(best, best_items, "config.json"))
    return originals, manifest, selected, [(recovery, recovery_items), (best, best_items)]


def restore(models, artifacts, report, data):
    destinations = [
        artifacts / "recovery-store",
        models / "distilbert-200k",
        artifacts / "restored",
    ]
    require(
        not any(path.exists() for path in destinations)
        and not (report / "inventory.json").exists(),
        "Existing restoration outputs must be preserved. Choose unused destinations.",
    )
    with ExitStack() as stack:
        originals, manifest, selected, archives = inspect_download(models, stack)
        verify(data, PAYLOAD)
        print(
            "Gate A passed: ZIP, extracted archives, payload, member paths and all snapshot hashes verified.",
            flush=True,
        )
        for path, (tar, items) in zip(destinations[:2], archives, strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as temp:
                stage = Path(temp) / "private"
                stage.mkdir(mode=0o700)
                tar.extractall(stage, members=items.values(), filter="data")
                stage.rename(path)
        Store(destinations[0], read_only=True).restore(destinations[2], manifest["identity"])
        training = training_complete(destinations[2] / "training.json", manifest["identity"])
        require(training["selected"] == selected, "Selected epoch differs from training history.")
        report.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_json(
            report / "inventory.json",
            {
                "gate_a": "passed",
                "gate_b": "passed",
                "originals": originals,
                "snapshot_sha256": EXPECTED["snapshot_sha256"],
                "payload_sha256": PAYLOAD,
                "restored": {
                    str(path): {"bytes": path.stat().st_size, "sha256": sha(path)}
                    for base in destinations
                    for path in sorted(base.rglob("*"))
                    if path.is_file()
                },
                "best_epoch": selected["epoch"],
            },
        )
        print("Gate B passed: private inference model and full recovery state restored.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts/phase3c"))
    p.add_argument("--report", type=Path, default=Path("reports/results/task07"))
    p.add_argument("--data", type=Path, default=Path("data/interim/phase3c-kaggle-private"))
    a = p.parse_args()
    restore(a.models, a.artifacts, a.report, a.data)
