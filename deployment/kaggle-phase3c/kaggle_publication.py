"""Publish a verified private Kaggle Dataset version, with no blind upload retries."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from recovery import (
    Store,
    atomic_json,
    distinct_context,
    fingerprint,
    relative,
    require,
    session_context,
    sha,
)

SLUG = re.compile(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+")
API_PIN = "2.2.5"


class PublicationError(RuntimeError):
    pass


class KaggleTransport:
    def __init__(self, dataset, timeout=480):
        require(SLUG.fullmatch(dataset), "Use an existing owner/dataset slug.")
        require(
            os.environ.get("KAGGLE_API_TOKEN"),
            "Expose the Kaggle Secret only to the subprocess environment.",
        )
        self.dataset, self.timeout = dataset, timeout

    def _call(self, cmd, timeout):
        try:
            return subprocess.run(
                cmd, check=True, capture_output=True, text=True, timeout=max(1, timeout)
            ).stdout
        except (subprocess.SubprocessError, OSError):
            raise PublicationError(
                "Kaggle request failed or timed out. Check private dataset status."
            ) from None

    def status(self, timeout):
        result = self._call([sys.executable, __file__, "status-worker", self.dataset], timeout)
        try:
            status = json.loads(result.splitlines()[-1])
            if (
                status["private"] is not True
                or type(status["version"]) is not int
                or status["version"] < 1
            ):
                raise ValueError
        except (IndexError, KeyError, ValueError):
            raise PublicationError(
                "Unable to verify private dataset visibility or version."
            ) from None
        return status["version"]

    def upload(self, folder, message, timeout):
        self._call(
            [
                sys.executable,
                "-c",
                "from kaggle.cli import main; main()",
                "datasets",
                "version",
                "-p",
                str(folder),
                "-m",
                message,
                "-t",
                "-q",
            ],
            timeout,
        )

    def fetch(self, version, name, folder, timeout):
        self._call(
            [
                sys.executable,
                "-c",
                "from kaggle.cli import main; main()",
                "datasets",
                "download",
                f"{self.dataset}/{version}",
                "-f",
                name,
                "--unzip",
                "-p",
                str(folder),
                "-q",
                "-o",
            ],
            timeout,
        )
        file = folder / name
        if not file.is_file():
            raise PublicationError("Version readback did not return the requested file.")
        return file


def status_worker(dataset):
    from importlib.metadata import version
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest

    require(
        version("kaggle") == API_PIN and SLUG.fullmatch(dataset),
        "Unexpected CLI version or dataset.",
    )
    api = KaggleApi()
    api.authenticate()
    owner, slug = dataset.split("/")
    with api.build_kaggle_client() as client:
        request = ApiGetDatasetRequest()
        request.owner_slug, request.dataset_slug = owner, slug
        result = client.datasets.dataset_api_client.get_dataset(request)
    print(json.dumps({"private": result.is_private, "version": result.current_version_number}))


def bundle(store, path, record):
    with tarfile.open(path, "w") as archive:
        archive.add(store.path / "latest.json", arcname="latest.json")
        for digest in sorted(set(record["files"].values())):
            archive.add(store.blobs / fingerprint(digest), arcname=f"blobs/{digest}")


def unpack(path, target):
    with tarfile.open(path, "r:") as archive:
        members = archive.getmembers()
        names = set()
        for item in members:
            name = relative(item.name).as_posix()
            allowed = name == "latest.json" or (
                name.startswith("blobs/") and fingerprint(name.removeprefix("blobs/"))
            )
            require(
                allowed and item.isfile() and name not in names, "Invalid recovery bundle member."
            )
            names.add(name)
        require("latest.json" in names, "Recovery manifest is missing.")
        archive.extractall(target, filter="data")
    store = Store(target, read_only=True)
    record = store.read()
    require(
        names == {"latest.json"} | {f"blobs/{value}" for value in record["files"].values()},
        "Recovery bundle contains extra or missing objects.",
    )
    return store


def best_bundle(store, path, record):
    if "best.json" not in record["files"]:
        return None
    selection = json.loads((store.blobs / record["files"]["best.json"]).read_text())
    checkpoint = selection["checkpoint"]
    directory = relative(checkpoint["directory"]).as_posix()
    with tarfile.open(path, "w") as tar:
        tar.add(store.blobs / record["files"]["best.json"], arcname="best.json")
        for name, digest in sorted(checkpoint["files"].items()):
            require(
                Path(name).name == name and record["files"].get(f"{directory}/{name}") == digest,
                "Best-model file differs from selected epoch.",
            )
            tar.add(store.blobs / fingerprint(digest), arcname=name)
    return sha(path)


class Publisher:
    def __init__(self, transport, previous, deadline, *, sleep=time.sleep, clock=time.time):
        self.transport, self.previous, self.deadline = transport, previous, deadline
        self.sleep, self.clock = sleep, clock

    def remaining(self, end):
        left = end - self.clock()
        if left <= 0:
            raise PublicationError(
                "Publication time budget exhausted. Prior verified version retained."
            )
        return left

    def publish(self, store, identity):
        end = min(self.deadline, self.clock() + self.transport.timeout)
        record = store.verify(identity)
        current = self.transport.status(min(30, self.remaining(end)))
        if current != self.previous:
            raise PublicationError(
                "Remote version differs from the verified anchor. Reconcile manually before resuming."
            )
        blob_bytes = sum(
            (store.blobs / fingerprint(key)).stat().st_size for key in set(record["files"].values())
        )
        require(
            shutil.disk_usage(store.path).free >= 4 * blob_bytes + 128 * 2**20,
            "Insufficient temporary space for publication and independent readback.",
        )
        with tempfile.TemporaryDirectory(
            dir=store.path.parent, prefix=".phase3c-publication-"
        ) as tmp:
            root = Path(tmp)
            stage = root / "upload"
            stage.mkdir(mode=0o700)
            # .bin deliberately avoids server-side tabular conversion or archive extraction.
            recovery = stage / "recovery.bin"
            bundle(store, recovery, record)
            best_hash = best_bundle(store, stage / "best-model.bin", record)
            marker = {
                "recovery_sha256": sha(recovery),
                "best_sha256": best_hash,
                "snapshot_sha256": sha(store.path / "latest.json"),
            }
            atomic_json(stage / "publication.json", marker)
            atomic_json(
                stage / "dataset-metadata.json",
                {
                    "id": self.transport.dataset,
                    "title": self.transport.dataset.split("/")[1],
                    "licenses": [{"name": "other"}],
                },
            )
            expected = current + 1
            print(
                f"Publishing candidate version {expected}, snapshot {marker['snapshot_sha256']}",
                flush=True,
            )
            try:
                self.transport.upload(
                    stage,
                    f"ReviewLens checkpoint {marker['snapshot_sha256'][:16]}",
                    min(self.remaining(end), self.transport.timeout * 0.60),
                )
            except PublicationError:
                # The server may already have accepted a timed-out write. Only read and reconcile.
                pass
            for attempt in range(8):
                try:
                    latest = self.transport.status(min(30, self.remaining(end)))
                    if latest > expected:
                        raise ValueError("Unexpected concurrent dataset writer.")
                    if latest == expected:
                        with tempfile.TemporaryDirectory(dir=root, prefix="readback-") as received:
                            dest = Path(received)
                            for name in (
                                "publication.json",
                                "recovery.bin",
                                *(("best-model.bin",) if best_hash else ()),
                            ):
                                self.transport.fetch(expected, name, dest, self.remaining(end))
                            require(
                                json.loads((dest / "publication.json").read_text()) == marker
                                and sha(dest / "recovery.bin") == marker["recovery_sha256"]
                                and (not best_hash or sha(dest / "best-model.bin") == best_hash),
                                "Published version checksum mismatch. Prior version retained.",
                            )
                            readback = unpack(dest / "recovery.bin", dest / "verified")
                            require(
                                readback.verify(identity) == record, "Published snapshot differs."
                            )
                        self.previous = expected
                        return {"dataset": self.transport.dataset, "version": expected, **marker}
                except PublicationError:
                    pass
                if attempt < 7:
                    self.sleep(min(2**attempt, 30, self.remaining(end)))
        raise PublicationError(
            "No verified successor. Stop and inspect the dataset before retrying."
        )


def download(transport, version, snapshot, output, *, deadline):
    require(not output.exists(), "Use a new recovery destination.")
    output.parent.mkdir(parents=True, exist_ok=True)
    fingerprint(snapshot)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".remote-") as folder:
        stage = Path(folder)
        transport.status(min(30, deadline - time.time()))
        transport.fetch(version, "publication.json", stage, deadline - time.time())
        marker = json.loads((stage / "publication.json").read_text())
        require(marker["snapshot_sha256"] == snapshot, "Version differs from pinned manifest.")
        transport.fetch(version, "recovery.bin", stage, deadline - time.time())
        require(
            sha(stage / "recovery.bin") == marker["recovery_sha256"],
            "Remote bundle checksum failed.",
        )
        store = unpack(stage / "recovery.bin", stage / "verified")
        require(sha(store.path / "latest.json") == snapshot, "Restored manifest checksum failed.")
        store.verify(store.read()["identity"])
        store.path.rename(output)
    return marker


def download_best(transport, version, expected_hash, output, *, deadline):
    require(not output.exists(), "Use a new best-model destination.")
    fingerprint(expected_hash)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        root = Path(folder)
        transport.status(min(30, deadline - time.time()))
        transport.fetch(version, "best-model.bin", root, deadline - time.time())
        require(
            sha(root / "best-model.bin") == expected_hash, "Best-model archive checksum differs."
        )
        stage = root / "best"
        with tarfile.open(root / "best-model.bin", "r:") as tar:
            members = tar.getmembers()
            names = {m.name for m in members}
            require(
                len(names) == len(members)
                and "best.json" in names
                and all(m.isfile() and Path(m.name).name == m.name for m in members),
                "Invalid best-model archive.",
            )
            tar.extractall(stage, filter="data")
        selection = json.loads((stage / "best.json").read_text())
        hashes = selection["checkpoint"]["files"]
        require(
            names == {"best.json"} | set(hashes)
            and {"model.safetensors", "tokenizer.json", "config.json"} <= names
            and all(sha(stage / name) == digest for name, digest in hashes.items()),
            "Best-model manifest or weights failed verification.",
        )
        stage.rename(output)
    return selection


def drill_receipt(path, research):
    record = json.loads(path.read_text())
    require(
        record["research"] == research
        and record["drill_dataset"] != research
        and record["verified_context"] is not None
        and record["verified_context"] == session_context(),
        "Verify the synthetic publication drill from this fresh session first.",
    )
    return record


def seed_drill(transport, base, research, output, deadline):
    import secrets

    require(
        transport.dataset != research and SLUG.fullmatch(research),
        "Use a separate synthetic dataset.",
    )
    require(session_context() is not None, "Linux session identity unavailable.")
    nonce = secrets.token_hex(16)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    atomic_json(
        output / "synthetic.json",
        {"challenge": nonce, "context": session_context(), "research": research, "step": 500},
    )
    identity = {"synthetic": nonce}
    store = Store(output / "store")
    store.publish(output, ["synthetic.json"], identity)
    record = Publisher(transport, base, deadline).publish(store, identity)
    print(json.dumps({"challenge": nonce, **record}))


def confirm_drill(transport, version, snapshot, challenge, research, receipt, deadline):
    require(transport.dataset != research, "Use a separate synthetic dataset.")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        download(transport, version, snapshot, root / "store", deadline=deadline)
        Store(root / "store").restore(root / "restored", {"synthetic": challenge})
        saved = json.loads((root / "restored/synthetic.json").read_text())
        require(
            saved["challenge"] == challenge
            and saved["research"] == research
            and saved["step"] == 500
            and distinct_context(saved["context"]),
            "Synthetic recovery requires a new Kaggle session.",
        )
    atomic_json(
        receipt,
        {
            "research": research,
            "drill_dataset": transport.dataset,
            "version": version,
            "snapshot_sha256": snapshot,
            "challenge": challenge,
            "verified_context": session_context(),
        },
    )
    print("Synthetic private version restored and checksum verified.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "status-worker":
        status_worker(sys.argv[2])
        sys.exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("download", "best"))
    parser.add_argument("dataset")
    parser.add_argument("version", type=int)
    parser.add_argument("snapshot")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    action = download if args.mode == "download" else download_best
    action(
        KaggleTransport(args.dataset),
        args.version,
        args.snapshot,
        args.output,
        deadline=time.time() + 900,
    )
    print("Verified version downloaded.")
