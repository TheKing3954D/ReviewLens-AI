import pyarrow as pa
import pytest

from reviewlens.supervised import development
from reviewlens.supervised.transformer_data import TransformerData, align_batches
from test_development import gate_fixture
from test_prepare_archive import inputs


def test_transformer_isolation(gate_fixture):
    root, archive, trust, cache = gate_fixture
    development.verify(root, archive, trust, cache)
    data = TransformerData(cache, trust, root)
    with pytest.raises(development.TestAccessError):
        data.test()
    with pytest.raises(development.GateError):
        data.training(9000)
    assert sum(batch.num_rows for _, batch in data.aligned_validation(1)) == data.identity_count


@pytest.mark.parametrize(
    "path",
    [
        "development/validation.parquet",
        "quarantine.parquet",
        "development/q1_train_candidates.parquet",
    ],
)
def test_manipulated_selectors(gate_fixture, path):
    root, archive, trust, cache = gate_fixture
    development.verify(root, archive, trust, cache)
    (root / path).write_bytes(b"manipulated")
    with pytest.raises(development.GateError, match="changed|mismatch"):
        TransformerData(cache, trust, root)


@pytest.mark.parametrize("ids", [[(1, "a")], [(1, "a"), (2, "a")], [(1, "a"), (2, "b"), (3, "c")]])
def test_alignment_rejects_short_duplicate_or_extra(ids):
    batch = pa.record_batch([pa.array([1, 2])], names=["stars"])
    with pytest.raises(development.GateError):
        list(align_batches([batch], iter(ids)))
