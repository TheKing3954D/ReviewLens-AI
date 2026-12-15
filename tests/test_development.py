import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from reviewlens.data.prepare_archive import run, sha256_file
from reviewlens.supervised import development as dev
from test_prepare_archive import inputs  # pytest fixture


@pytest.fixture
def gate_fixture(inputs, tmp_path):
    archive, profile, lookup, _ = inputs
    root = tmp_path / "phase2"
    run(archive, profile, lookup, root, uniform=0, targeted=0, q1_sizes=(1, 2), q2_sizes=(1,))
    trust = tmp_path / "trust.json"
    trust.write_text(
        json.dumps(
            {
                name: sha256_file(root / filename)
                for name, filename in (
                    ("phase2_report_sha256", "preparation_report.json"),
                    ("split_lock_sha256", "split-lock.json"),
                )
            }
        )
    )
    return root, archive, trust, tmp_path / "cache"


def test_authorised_data_and_test_block(gate_fixture, monkeypatch):
    root, archive, trust, cache = gate_fixture
    heldout = set(pq.read_table(root / "heldout/test.parquet")["review_id"].to_pylist())
    original = json.loads

    def guarded(record, *args, **kwargs):
        row = original(record, *args, **kwargs)
        if isinstance(record, bytes):
            assert row["review_id"] not in heldout
        return row

    monkeypatch.setattr(dev.json, "loads", guarded)
    evidence = dev.verify(root, archive, trust, cache, batch_size=1)
    assert evidence["counts"]["test_rows_decoded"] == 0
    loader = dev.DevelopmentData(cache, trust)
    assert len(loader.training(1)[0]) == 1
    assert all(batch.num_rows <= 1 for batch in loader.validation(1))
    with pytest.raises(dev.TestAccessError):
        loader.test()
    (cache / "train.parquet").write_bytes(b"manipulated")
    with pytest.raises(dev.GateError, match="cache changed"):
        dev.DevelopmentData(cache, trust)


@pytest.mark.parametrize(
    "kind", ["validation", "test", "quarantine", "mismatch", "duplicate", "malformed", "missing"]
)
def test_rejects_unauthorised_candidate(kind, gate_fixture):
    root, archive, trust, cache = gate_fixture
    path = root / "development/q1_train_candidates.parquet"
    table = pq.read_table(path)
    rows = table.to_pylist()
    if kind in {"validation", "test", "quarantine"}:
        location = {
            "validation": "development/validation.parquet",
            "test": "heldout/test.parquet",
            "quarantine": "quarantine.parquet",
        }[kind]
        row = pq.read_table(root / location).to_pylist()[0]
        rows[0].update(source_row=row["source_row"], review_id=row["review_id"])
    elif kind == "mismatch":
        rows[0]["review_id"] = "unknown"
    elif kind == "duplicate":
        rows[1] = rows[0]
    elif kind == "malformed":
        rows[0]["rank"] = 99
    else:
        path.unlink()
        with pytest.raises(FileNotFoundError):
            dev.verify(root, archive, trust, cache)
        assert not cache.exists()
        return
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    with pytest.raises(dev.GateError):
        dev.verify(root, archive, trust, cache)
    assert not cache.exists()


@pytest.mark.parametrize("change", ["validation_to_test", "split_lock"])
def test_rejects_manipulated_locked_input(change, gate_fixture):
    root, archive, trust, cache = gate_fixture
    if change == "validation_to_test":
        path = root / "development/validation.parquet"
        path.write_bytes((root / "heldout/test.parquet").read_bytes())
    else:
        with (root / "split-lock.json").open("a") as stream:
            stream.write(" ")
    with pytest.raises(dev.GateError, match="mismatch|fingerprint"):
        dev.verify(root, archive, trust, cache)
    assert not cache.exists()
