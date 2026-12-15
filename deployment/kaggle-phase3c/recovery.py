"""Content-addressed backups to a user-authorised private filesystem."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import shutil
import tempfile
import time


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, record):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        json.dump(record, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    sync_directory(path.parent)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cutoff(deadline, reserve, now=None):
    return bool(deadline and (time.time() if now is None else now) >= deadline - reserve)


def relative(name):
    path = PurePosixPath(name)
    require(not path.is_absolute() and path.parts and ".." not in path.parts, "Invalid backup member.")
    return Path(*path.parts)


def fingerprint(value):
    require(len(value) == 64 and all(ch in "0123456789abcdef" for ch in value), "Invalid checksum.")
    return value


class Store:
    def __init__(self, path, *, read_only=False):
        self.path = path
        self.blobs = path / "blobs"
        if not read_only:
            self.blobs.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cache = {}

    def transfer(self, source, destination, expected):
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".transfer-") as folder:
            temp = Path(folder) / "file"
            shutil.copyfile(source, temp)
            with temp.open("rb") as stream:
                os.fsync(stream.fileno())
            require(sha(temp) == expected, "Copied file failed checksum.")
            os.replace(temp, destination)
            sync_directory(destination.parent)

    def publish(self, root, members, identity):
        start = time.perf_counter()
        checksums = {}
        for name in sorted(set(members)):
            source = root / relative(name)
            require(source.is_file() and not source.is_symlink(), "Backup member missing or not regular.")
            stat = source.stat()
            stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            cached = self.cache.get(name)
            if cached and cached[0] == stamp:
                digest = cached[1]
            else:
                digest = sha(source)
                self.cache[name] = (stamp, digest)
            blob = self.blobs / digest
            if not blob.exists():
                self.transfer(source, blob, digest)
            elif not cached or cached != (stamp, digest) or self.cache.get(("blob", name)) != blob.stat():
                require(sha(blob) == digest, "Existing backup blob failed checksum.")
            self.cache[("blob", name)] = blob.stat()
            checksums[name] = digest
        record = {"format": 1, "identity": identity, "files": checksums}
        atomic_json(self.path / "latest.json", record)
        require(self.read() == record, "Backup pointer readback failed.")
        # A single writer owns this run store. Reclaim blobs only after committing the pointer.
        for blob in self.blobs.iterdir():
            if (blob.is_file() and len(blob.name) == 64 and
                    all(ch in "0123456789abcdef" for ch in blob.name)
                    and blob.name not in checksums.values()):
                blob.unlink()
        return time.perf_counter() - start

    def read(self):
        record = json.loads((self.path / "latest.json").read_text())
        require(record["format"] == 1 and record["files"], "Invalid backup manifest.")
        return record

    def verify(self, identity):
        record = self.read()
        require(record["identity"] == identity, "Backup identity mismatch.")
        for name, digest in record["files"].items():
            relative(name)
            blob = self.blobs / fingerprint(digest)
            require(blob.is_file() and sha(blob) == digest, "Corrupt or missing backup blob.")
        return record

    def restore(self, output, identity):
        require(not output.exists(), "Restore requires an unused destination.")
        record = self.verify(identity)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".restore-") as folder:
            stage = Path(folder) / "run"
            stage.mkdir(mode=0o700)
            for name, digest in record["files"].items():
                target = stage / relative(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                self.transfer(self.blobs / digest, target, digest)
            stage.rename(output)


def persistent_location(path, work):
    destination = path.resolve()
    volatile = (Path("/tmp").resolve(), Path("/kaggle/working"), Path("/kaggle/input"), work.resolve())
    require(not any(destination == root or root in destination.parents for root in volatile),
            "Choose a separately mounted writable private destination.")
    require(not work.resolve().is_relative_to(destination), "Work and persistent destination must be separate.")
    return destination


def session_context():
    ns = Path("/proc/self/ns/mnt")
    boot = Path("/proc/sys/kernel/random/boot_id")
    if not (ns.exists() and boot.exists()):
        return None
    return f"{boot.read_text().strip()}:{os.readlink(ns)}"


def distinct_context(first):
    current = session_context()
    return first is not None and current is not None and first != current


def store_identity(path):
    return {"path": str(path.resolve()), "inode": path.stat().st_ino}


def verify_live_receipt(path, challenge):
    receipt = json.loads((path/"recovery-receipt.json").read_text())
    evidence = Store(path/"synthetic-drill", read_only=True)
    record = evidence.verify({"drill": challenge})
    synthetic = json.loads((evidence.blobs/record["files"]["synthetic.json"]).read_text())
    require(receipt["challenge"] == challenge == synthetic["challenge"]
            and receipt["seed_context"] == synthetic["context"]
            and bool(receipt["seed_context"]) and bool(receipt["confirm_context"])
            and receipt["seed_context"] != receipt["confirm_context"]
            and receipt["seed_session"] == synthetic["session"] != receipt["confirm_session"]
            and receipt["store_identity"] == store_identity(path), "Live recovery receipt is invalid for this store.")


def kaggle_input(path):
    path = path.resolve()
    require(path.is_relative_to("/kaggle/input") and path.is_dir()
            and bool(os.statvfs(path).f_flag & os.ST_RDONLY),
            "Attach the exact saved private Notebook Version under a read-only Kaggle input.")
    return path


def drill(action, destination, session, challenge=None, *, version_only=False):
    root = destination / "synthetic-drill"
    store = Store(root, read_only=action == "confirm")
    if action == "seed":
        require(not (root / "latest.json").exists(), "Use a fresh drill destination.")
        nonce = secrets.token_hex(16)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            atomic_json(source / "synthetic.json", {"challenge": nonce, "session": session, "context": session_context(), "step": 500})
            store.publish(source, ["synthetic.json"], {"drill": nonce})
        print(f"Challenge: {nonce}. End this session before confirming.")
    else:
        require(challenge, "Supply the challenge printed by the first session.")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "fresh"
            store.restore(target, {"drill": challenge})
            original = json.loads((target / "synthetic.json").read_text())
        require(original["challenge"] == challenge and original["step"] == 500
                and original["session"] != session and distinct_context(original["context"]), "Wrong challenge, state, or session label.")
        if not version_only:
            atomic_json(destination / "recovery-receipt.json",
                        {"challenge": challenge, "seed_session": original["session"], "confirm_session": session,
                         "seed_context": original["context"], "confirm_context": session_context(),
                         "store_identity": store_identity(destination)})
        print("Synthetic backup restored and checksum verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seed", "confirm"))
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--challenge")
    parser.add_argument("--version-only", action="store_true")
    args = parser.parse_args()
    if args.version_only:
        path = kaggle_input(args.store) if args.action == "confirm" else args.store
    else:
        path = persistent_location(args.store, Path("/kaggle/working/phase3c"))
    drill(args.action, path, args.session, args.challenge, version_only=args.version_only)
