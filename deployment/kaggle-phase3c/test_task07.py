from contextlib import ExitStack
import hashlib
import io
import json
import tarfile

import numpy as np
import pytest

from task07_audit import full_metrics, observe_ids, require_coverage
from task07_restore import check_config, inspect_download, members, restore, verify_publication
from reviewlens.supervised.distilbert_evaluate import paired_intervals


def test_checksum_mismatch_stops_before_extract(tmp_path):
    folder = tmp_path / "archive"
    folder.mkdir()
    (folder / "best-model.bin").write_bytes(b"modified")
    with ExitStack() as stack, pytest.raises(ValueError, match="Checksum failure"):
        inspect_download(tmp_path, stack)


@pytest.mark.parametrize(
    "name,kind",
    [("../escape", tarfile.REGTYPE), ("/absolute", tarfile.REGTYPE), ("safe", tarfile.SYMTYPE)],
)
def test_unsafe_tar_rejected(name, kind):
    f = io.BytesIO()
    with tarfile.open(fileobj=f, mode="w") as tar:
        m = tarfile.TarInfo(name)
        m.type = kind
        m.linkname = "outside"
        tar.addfile(m)
    f.seek(0)
    with tarfile.open(fileobj=f, mode="r:") as tar, pytest.raises(ValueError):
        members(tar)


def test_publication_separates_snapshot_and_file_hash():
    expected = {"snapshot_sha256": "snapshot", "best_sha256": "best", "recovery_sha256": "recovery"}
    verify_publication(expected, expected)
    with pytest.raises(ValueError, match="metadata"):
        verify_publication({**expected, "snapshot_sha256": "publication file"}, expected)


def test_configuration_and_mapping():
    config = {
        "model_type": "distilbert",
        "architectures": ["DistilBertForSequenceClassification"],
        "id2label": {str(i): str(i + 1) for i in range(5)},
        "label2id": {str(i + 1): i for i in range(5)},
        "max_position_embeddings": 512,
        "dim": 768,
        "hidden_dim": 3072,
        "n_layers": 6,
        "n_heads": 12,
    }
    check_config(config)
    with pytest.raises(ValueError, match="mapping"):
        check_config({**config, "id2label": {"0": "0"}})


def test_id_order_duplicates_and_missing():
    h = hashlib.sha256()
    seen = set()
    observe_ids(["first", "second"], seen, h)
    require_coverage(seen, 2, h.hexdigest(), hashlib.sha256(b"first\0second\0").hexdigest())
    with pytest.raises(ValueError, match="duplicate"):
        observe_ids(["first"], seen, h)
    with pytest.raises(ValueError, match="Missing"):
        require_coverage(seen, 3, h.hexdigest(), h.hexdigest())
    with pytest.raises(ValueError, match="misordered"):
        require_coverage(seen, 2, h.hexdigest(), hashlib.sha256(b"second\0first\0").hexdigest())


def test_metrics_and_bootstrap():
    matrix = np.eye(5, dtype=int)
    matrix[0, 1] = 1
    matrix[0, 4] = 1
    output = full_metrics(matrix)
    assert output["rating_error_distance_counts"] == [5, 1, 0, 0, 1]
    assert output["within_one_star_accuracy"] == 6 / 7
    assert output["ordinal_mae"] == 5 / 7
    assert output["row_normalised_confusion"][0][0] == 1 / 3
    pairs = np.array([[[[1] * 5] * 5] * 2] * 3)
    assert paired_intervals(pairs, 742) == paired_intervals(pairs, 742)
    assert paired_intervals(pairs, 742)[0]["percentile_95"] == [0, 0]


def test_existing_restoration_is_preserved(tmp_path):
    models = tmp_path / "models"
    best = models / "distilbert-200k"
    best.mkdir(parents=True)
    keep = best / "config.json"
    keep.write_text(json.dumps({"original": True}))
    with pytest.raises(ValueError, match="preserved"):
        restore(models, tmp_path / "artifacts", tmp_path / "report", tmp_path / "data")
    assert json.loads(keep.read_text()) == {"original": True}
