from pathlib import Path
import time

import joblib
import numpy as np
import pyarrow as pa
import pytest

from reviewlens.evaluation.rating_metrics import confusion, length_band, scores, volume_band
from reviewlens.supervised.baseline import evaluate, make_pipeline
from reviewlens.supervised.development import VALIDATION, read_json


@pytest.fixture
def config():
    return {**read_json(Path("configs/phase3a-baseline.json")), "min_df": 1, "max_df": 1.0}


def test_text_only_pipeline_training_and_reload(config, tmp_path):
    docs = [
        "terrible not good",
        "slow not ideal",
        "ordinary average",
        "great friendly",
        "excellent amazing",
    ] * 4
    stars = list(range(1, 6)) * 4
    model = make_pipeline(config).fit(docs, stars)
    tfidf = model.named_steps["tfidf"]
    assert "not good" in tfidf.vocabulary_
    assert tuple(model.named_steps["rating"].classes_) == (1, 2, 3, 4, 5)
    idf = tfidf.idf_.copy()
    predictions = model.predict(["validationonly token", *docs])
    assert set(predictions) == {1, 2, 3, 4, 5}
    assert "validationonly" not in tfidf.vocabulary_
    np.testing.assert_array_equal(tfidf.idf_, idf)
    other = make_pipeline(config).fit(docs, stars)
    np.testing.assert_array_equal(other.predict(docs), model.predict(docs))
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(docs), model.predict(docs))


def test_metrics_orientation_and_ordinal_error():
    matrix = confusion([1, 1, 2, 4, 5], [1, 2, 5, 4, 1])
    assert matrix[0, 1] == matrix[1, 4] == matrix[4, 0] == 1
    assert matrix[1, 0] == 0
    result = scores(matrix)
    assert result["ordinal_mae"] == 8 / 5
    assert result["accuracy"] == 2 / 5
    assert result["macro_f1"] == 0.3
    assert result["weighted_f1"] == 0.4
    assert result["adjacent_errors"] == 1 and result["larger_errors"] == 2
    assert result["per_class"]["3"]["precision"] == 0


def test_bounded_inference_and_slices(config):
    assert [length_band(n) for n in (1, 10, 50, 100, 200)] == [
        "1–9",
        "10–49",
        "50–99",
        "100–199",
        "200+",
    ]
    assert [volume_band(n) for n in (1, 20, 50, 100, 200)] == [
        "1–19",
        "20–49",
        "50–99",
        "100–199",
        "200+",
    ]
    batch = pa.RecordBatch.from_arrays(
        [["a", "b"], [1, 2], ["x", "y"], [1, 200]], schema=VALIDATION
    )

    class Stub:
        def predict(self, texts):
            assert len(texts) <= 2
            return np.ones(len(texts), dtype=int)

    def guarded():
        yield batch
        pytest.fail("Inference read beyond its row limit.")

    sample, _ = evaluate(Stub(), guarded(), {}, config, time.perf_counter(), limit=1)
    assert sample["reviews"] == 1
    result, _ = evaluate(
        Stub(), [batch, batch], {"x": 4, "y": 200}, config, time.perf_counter(), capture=True
    )
    assert result["length_bands"]["1–9"]["reviews"] == 2
    assert result["business_volume_bands"]["200+"]["businesses"] == 1
    assert result["business_volume_bands"]["200+"]["accuracy"] == 0


def test_volume_report_pools_sparse_highest_band():
    from reviewlens.supervised.compare_baseline import combine_volume

    bands = {
        label: {**scores(confusion([1], [1])), "businesses": 1}
        for label in ("1–19", "20–49", "50–99", "100–199", "200+")
    }
    bands["200+"] = {**scores(confusion([1], [2])), "businesses": 1}
    pooled = combine_volume(bands)
    assert list(pooled) == ["1–19", "20–49", "50–99", "100+"]
    assert pooled["100+"]["reviews"] == 2
    assert pooled["100+"]["businesses"] == 2
    assert pooled["100+"]["accuracy"] == 0.5
