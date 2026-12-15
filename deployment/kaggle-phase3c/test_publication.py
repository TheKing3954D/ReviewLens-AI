import json
import shutil

import pytest

from kaggle_publication import PublicationError, Publisher, download, download_best
from recovery import Store, atomic_json, sha


class FakeKaggle:
    dataset = "owner/private-run"
    timeout = 480

    def __init__(self, root, mode="normal"):
        self.root, self.mode, self.version, self.writes = root, mode, 1, 0

    def status(self, timeout):
        return self.version

    def upload(self, folder, message, timeout):
        self.writes += 1
        if self.mode == "no_commit":
            raise PublicationError("upload interrupted before commit")
        self.version += 1
        dest = self.root / str(self.version)
        shutil.copytree(folder, dest)
        if self.mode == "corrupt":
            (dest / "recovery.bin").write_bytes(b"damaged")
        if self.mode == "lost_reply":
            raise PublicationError("upload reply timed out")

    def fetch(self, version, name, folder, timeout):
        dest = folder / name
        shutil.copyfile(self.root / str(version) / name, dest)
        return dest


def snapshot(tmp):
    run = tmp / "run"
    run.mkdir()
    (run / "checkpoint.pt").write_bytes(b"optimizer and model")
    store = Store(tmp / "store")
    store.publish(run, ["checkpoint.pt"], {"cohort": "fixed"})
    return store, run


@pytest.mark.parametrize("mode", ["no_commit", "corrupt"])
def test_failed_publication_keeps_verified_version(tmp_path, mode):
    store, _ = snapshot(tmp_path)
    client = FakeKaggle(tmp_path / "remote")
    writer = Publisher(client, 1, float("inf"), sleep=lambda _: None)
    assert writer.publish(store, {"cohort": "fixed"})["version"] == 2
    client.mode = mode
    with pytest.raises((PublicationError, ValueError)):
        writer.publish(store, {"cohort": "fixed"})
    assert writer.previous == 2 and client.writes == 2
    assert (client.root / "2/recovery.bin").exists()


def test_interrupted_reply_is_reconciled_without_reupload_and_can_resume(tmp_path):
    store, _ = snapshot(tmp_path)
    client = FakeKaggle(tmp_path / "remote", "lost_reply")
    writer = Publisher(client, 1, float("inf"), sleep=lambda _: None)
    receipt = writer.publish(store, {"cohort": "fixed"})
    assert client.writes == 1 and receipt["version"] == 2
    restored = tmp_path / "restored-store"
    download(client, 2, receipt["snapshot_sha256"], restored, deadline=float("inf"))
    Store(restored).restore(tmp_path / "run-resumed", {"cohort": "fixed"})
    assert (tmp_path / "run-resumed/checkpoint.pt").read_bytes() == b"optimizer and model"
    with pytest.raises(PublicationError, match="anchor"):
        Publisher(client, 1, float("inf")).publish(store, {"cohort": "fixed"})


def test_best_only_bundle_retains_selection_when_latest_epoch_is_worse(tmp_path):
    store, run = snapshot(tmp_path)
    for epoch in (1, 2):
        path = run / f"epoch-{epoch}"
        path.mkdir()
        for name in ("model.safetensors", "tokenizer.json", "config.json"):
            (path / name).write_text(f"{name} for epoch {epoch}")
    best = run / "epoch-1"
    atomic_json(
        run / "best.json",
        {
            "epoch": 1,
            "selection": {"macro_f1": 0.6},
            "checkpoint": {
                "directory": "epoch-1",
                "files": {x.name: sha(x) for x in best.iterdir()},
            },
        },
    )
    store.publish(
        run,
        [p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file()],
        {"cohort": "fixed"},
    )
    client = FakeKaggle(tmp_path / "remote")
    rec = Publisher(client, 1, float("inf")).publish(store, {"cohort": "fixed"})
    out = tmp_path / "best"
    assert download_best(client, 2, rec["best_sha256"], out, deadline=float("inf"))["epoch"] == 1
    assert (out / "model.safetensors").read_text() == "model.safetensors for epoch 1"
    with pytest.raises(ValueError, match="checksum"):
        download_best(client, 2, "0" * 64, tmp_path / "wrong", deadline=float("inf"))


def test_synthetic_remote_drill_requires_different_session(tmp_path, monkeypatch, capsys):
    from kaggle_publication import seed_drill, confirm_drill, drill_receipt

    client = FakeKaggle(tmp_path / "remote")
    target = "owner/research"
    monkeypatch.setattr("kaggle_publication.session_context", lambda: "container-a")
    monkeypatch.setattr("recovery.session_context", lambda: "container-a")
    seed_drill(client, 1, target, tmp_path / "seed", float("inf"))
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    args = (
        client,
        result["version"],
        result["snapshot_sha256"],
        result["challenge"],
        target,
        tmp_path / "receipt.json",
        float("inf"),
    )
    with pytest.raises(ValueError, match="new Kaggle session"):
        confirm_drill(*args)
    monkeypatch.setattr("kaggle_publication.session_context", lambda: "container-b")
    monkeypatch.setattr("recovery.session_context", lambda: "container-b")
    confirm_drill(*args)
    assert drill_receipt(tmp_path / "receipt.json", target)["version"] == 2
    with pytest.raises(ValueError, match="drill"):
        drill_receipt(tmp_path / "receipt.json", "owner/wrong")


def test_transport_verifies_private_and_uses_exact_version_without_visible_token(
    tmp_path, monkeypatch
):
    from kaggle_publication import KaggleTransport

    monkeypatch.setenv("KAGGLE_API_TOKEN", "synthetic-secret")

    def failed_public(*_args):
        return '{"private": false, "version": 2}'

    client = KaggleTransport("owner/private-run")
    monkeypatch.setattr(client, "_call", failed_public)
    with pytest.raises(PublicationError, match="visibility"):
        client.status(30)

    def fake_download(args, timeout):
        assert "owner/private-run/2" in args and "--unzip" in args
        assert all("synthetic-secret" not in token for token in args)
        (tmp_path / "recovery.bin").write_bytes(b"archive")

    monkeypatch.setattr(client, "_call", fake_download)
    assert client.fetch(2, "recovery.bin", tmp_path, 10).read_bytes() == b"archive"
