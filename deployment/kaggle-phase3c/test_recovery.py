import json
from pathlib import Path
from types import SimpleNamespace
import time

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from kaggle_runner import digest, persist, restore, training_complete, verified_predictions
from orchestrate import execute
from recovery import Store, atomic_json, cutoff, drill


def test_failed_backup_leaves_prior_snapshot(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "step"
    file.write_text("verified step 500")
    store = Store(tmp_path / "disk")
    store.publish(source, ["step"], "run")
    file.write_text("step 1000")

    def fail(*args):
        raise OSError("interrupted persistent write")

    with monkeypatch.context() as patch:
        patch.setattr(store, "transfer", fail)
        with pytest.raises(OSError, match="interrupted"):
            store.publish(source, ["step"], "run")
    restored = tmp_path / "new"
    Store(store.path).restore(restored, "run")
    assert (restored / "step").read_text() == "verified step 500"
    with pytest.raises(ValueError, match="identity"):
        store.verify("different run")
    (store.blobs / store.read()["files"]["step"]).write_text("corrupted")
    with pytest.raises(ValueError, match="Corrupt"):
        store.verify("run")


def test_optimizer_continues_exactly_after_fresh_restore(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda _: torch.get_rng_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *_args, **_kwargs: None)
    torch.manual_seed(42)

    def objects():
        model = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(2, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        sch = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.9)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        return model, opt, sch, scaler

    def step(model, opt, sch, scaler):
        opt.zero_grad(set_to_none=True)
        model(torch.ones(2, 2)).square().mean().backward()
        opt.step()
        sch.step()

    source = tmp_path / "source"
    source.mkdir()
    uninterrupted = objects()
    step(*uninterrupted)
    identity = {"model": "synthetic"}
    persist(torch, source, identity, {"epoch": 0, "step": 1}, *uninterrupted)
    previous = (source / "latest.json").read_bytes()
    with monkeypatch.context() as patch:

        def interrupt(*args):
            raise RuntimeError("interrupted serialization")

        patch.setattr(torch, "save", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            persist(torch, source, identity, {"epoch": 0, "step": 2}, *uninterrupted)
    assert (source / "latest.json").read_bytes() == previous
    directory = json.loads(previous)["directory"]
    store = Store(tmp_path / "persistent")
    store.publish(source, ["latest.json", f"{directory}/checkpoint.pt"], identity)
    step(*uninterrupted)
    new = objects()
    restored = tmp_path / "next-session"
    Store(store.path).restore(restored, identity)
    assert restore(torch, restored, identity, *new) == {"epoch": 0, "step": 1}
    step(*new)
    for actual, expected in zip(new[0].parameters(), uninterrupted[0].parameters(), strict=True):
        assert torch.equal(actual, expected)
    assert new[2].state_dict() == uninterrupted[2].state_dict()


def test_shard_recovery_checks_identity_and_integrity(tmp_path):
    file = tmp_path / "00000.parquet"
    proof = file.with_suffix(".json")
    pq.write_table(
        pa.table({"review_id": ["a"], "stars": [2], "distilbert": [3], "logistic": [2]}), file
    )
    atomic_json(proof, {"sha256": digest(file)})
    batch = {"review_id": ["a"], "stars": [2], "logistic_prediction": [2]}
    assert verified_predictions(file, proof, batch)["distilbert"] == [3]
    with pytest.raises(ValueError, match="alignment"):
        verified_predictions(file, proof, {**batch, "review_id": ["x"]})
    atomic_json(proof, {"sha256": "0" * 64})
    with pytest.raises(ValueError, match="integrity"):
        verified_predictions(file, proof, batch)


def test_training_completion_and_shared_deadline(tmp_path):
    p = tmp_path / "training.json"
    atomic_json(p, {"identity": "a", "epochs": [], "selected": None})
    with pytest.raises(ValueError, match="incomplete"):
        training_complete(p, "a")
    assert not cutoff(1000, 900, now=99)
    assert cutoff(1000, 900, now=100)


@pytest.mark.parametrize("complete", [False, True])
def test_orchestration_transition_and_final_integrity(tmp_path, monkeypatch, capsys, complete):
    store = tmp_path / "persistent"
    monkeypatch.setattr("recovery.session_context", lambda: "linux-session-a")
    drill("seed", store, "first")
    nonce = capsys.readouterr().out.split()[1].rstrip(".")
    monkeypatch.setattr("recovery.session_context", lambda: "linux-session-b")
    drill("confirm", store, "second", nonce)
    monkeypatch.setattr("orchestrate.persistent_location", lambda _path, _work: store)
    inputs = SimpleNamespace(
        approve=True,
        session_hours=6,
        reserve_seconds=900,
        deadline=time.time() + 7200,
        store=store,
        work=tmp_path / "work",
        challenge=nonce,
    )
    calls = []

    def invoke(mode, path, *args):
        calls.append(mode)
        if mode == "train" and complete:
            path.mkdir(parents=True)
            atomic_json(path / "identity.json", "id")
            atomic_json(path / "training.json", {"epochs": 2})
        if mode == "evaluate":
            atomic_json(path / "comparison.json", {"validation": 708045})
            Store(store / "research").publish(path, ["training.json", "comparison.json"], "id")

    assert execute(inputs, invoke) == ("complete" if complete else "paused")
    assert calls == ["verify", "smoke", "benchmark", "train"] + (["evaluate"] if complete else [])


def test_same_namespace_and_copied_receipts_are_rejected(tmp_path, monkeypatch, capsys):
    import shutil
    from recovery import verify_live_receipt

    source = tmp_path / "original"
    monkeypatch.setattr("recovery.session_context", lambda: "a")
    drill("seed", source, "first")
    challenge = capsys.readouterr().out.split()[1].rstrip(".")
    with pytest.raises(ValueError, match="session"):
        drill("confirm", source, "different label", challenge)
    monkeypatch.setattr("recovery.session_context", lambda: "b")
    drill("confirm", source, "second", challenge)
    copy = tmp_path / "copy"
    shutil.copytree(source, copy)
    with pytest.raises(ValueError, match="receipt"):
        verify_live_receipt(copy, challenge)
    verify_live_receipt(source, challenge)


def test_read_only_version_drill_cannot_issue_live_receipt(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("recovery.session_context", lambda: "first")
    drill("seed", tmp_path, "A", version_only=True)
    challenge = capsys.readouterr().out.split()[1].rstrip(".")
    monkeypatch.setattr("recovery.session_context", lambda: "second")
    drill("confirm", tmp_path, "B", challenge, version_only=True)
    assert not (tmp_path / "recovery-receipt.json").exists()


def test_native_restore_requires_pinned_manifest_before_running(tmp_path, monkeypatch, capsys):
    proof = tmp_path / "version-a"
    monkeypatch.setattr("recovery.session_context", lambda: "linux-a")
    drill("seed", proof, "session-a", version_only=True)
    nonce = capsys.readouterr().out.split()[1].rstrip(".")
    monkeypatch.setattr("recovery.session_context", lambda: "linux-b")
    monkeypatch.setattr("orchestrate.kaggle_input", lambda p: p)
    resume = tmp_path / "version-run"
    resume.mkdir()
    atomic_json(resume / "latest.json", {})
    args = SimpleNamespace(
        approve=True,
        session_hours=0.75,
        reserve_seconds=900,
        deadline=time.time() + 2700,
        work=Path("/kaggle/working") / "phase3c-test",
        native_drill_input=proof,
        resume_store=resume,
        resume_sha256="0" * 64,
        fresh=False,
        challenge=nonce,
    )
    # Read-only provenance is stubbed. Ensure the test doesn't write to real Kaggle paths.
    monkeypatch.setattr(Path, "mkdir", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(Store, "restore", lambda *_args: None)
    # The drill uses tempfile for verification; use its already tested native output proof here.
    monkeypatch.setattr("recovery.drill", lambda *_args, **_kwargs: None)
    with pytest.raises(ValueError, match="fingerprint"):
        execute(args, lambda *_: pytest.fail("A task started before restore verification."))
