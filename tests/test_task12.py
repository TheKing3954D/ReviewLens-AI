from collections import Counter
import json

import numpy as np
import pytest

from reviewlens.explain.phase5 import groups, lime, perturb, shap_permutations
from reviewlens.explain.human_analysis import checked
from reviewlens.explain.study import Sessions, schedule


class SyntheticInstance:
    n = 4

    def predict(self, model, masks, probabilities):
        base = np.array([0.08, 0.1, 0.12, 0.15, 0.11])
        values = masks.astype(float) @ base[:4]
        if probabilities:
            return np.column_stack(
                (
                    0.1 + values / 2,
                    0.4 - values / 2,
                    values * 0 + 0.1,
                    values * 0 + 0.1,
                    values * 0 + 0.3,
                )
            )
        return np.column_stack((values, -values, values * 2, values * 0, values))


def test_exact_synthetic_permutation_additivity():
    instance = SyntheticInstance()
    r = shap_permutations(instance, "bert", 7, 6)
    assert np.allclose(np.sum(r["weights"], axis=0) + r["baseline"], r["full"])
    assert np.allclose(np.asarray(r["weights"])[:, 0], [0.08, 0.1, 0.12, 0.15])
    assert lime(instance, "lr", 7, 160) == lime(instance, "lr", 7, 160)
    assert lime(instance, "lr", 7, 160)["full"] == pytest.approx([0.325, 0.175, 0.1, 0.1, 0.3])


def test_source_offsets():
    s = "🍛 tofu was cold"
    p = groups(s, len(s), 3)
    assert s[slice(*p[0])] == "🍛 tofu"
    assert perturb(s, p, [False, True, True]).strip() == "was cold"


def test_counterbalance_and_anonymous_resume(tmp_path):
    blocks = [[str(i + 10 * j) for i in range(10)] for j in range(3)]
    exposures = Counter()
    for slot in range(18):
        trials = schedule(slot, blocks)
        assert len({x["id"] for x in trials}) == 30
        for index, row in enumerate(trials):
            exposures[(row["id"], row["condition"], index // 10)] += 1
    assert set(exposures.values()) == {2}
    visible = {
        key: {
            "text": "Synthetic",
            "prediction": 3,
            "confidence": 0.4,
            "alternate": "Synthetic",
            "truncated": False,
            "visible_end": 9,
            "highlights": {"shap": [], "lime": []},
            "never_send": "truth",
        }
        for members in blocks
        for key in members
    }
    path = tmp_path / "synthetic.sqlite"
    db = Sessions(path, "synthetic", "fixture")
    code = db.codes(1)[0]
    with pytest.raises(ValueError, match="Consent"):
        db.page(code, blocks, visible)
    page = db.page(code, blocks, visible, True)
    assert page["index"] == 0 and "never_send" not in page and page["condition"] == "control"
    body = {
        "code": code,
        "index": 0,
        "triage": 0,
        "understanding": 3,
        "confidence": 65,
        "usefulness": None,
    }
    assert db.answer(body, blocks, visible)["index"] == 1
    db.conn.close()
    db = Sessions(path, "synthetic", "fixture")
    assert db.page(code, blocks, visible)["index"] == 1
    assert (
        json.loads(db.conn.execute("SELECT data FROM response").fetchone()[0])["source"]
        == "synthetic"
    )
    with pytest.raises(ValueError, match="Stale"):
        db.answer(body, blocks, visible)
    with pytest.raises(ValueError, match="Isolate"):
        Sessions(path, "genuine", "fixture")


def test_analysis_rejects_synthetic_provenance(tmp_path):
    (tmp_path / "manifest.json").write_text('{"files":{}}')
    p = tmp_path / "synthetic.json"
    p.write_text('{"source":"synthetic","rows":[]}')
    with pytest.raises(ValueError, match="genuine-only"):
        checked(p, tmp_path)


def test_explanation_checkpoint_resume_and_corruption(tmp_path, monkeypatch):
    from reviewlens.explain import phase5

    calls = []

    def fake(*_):
        calls.append(1)
        return {"record": 1}

    monkeypatch.setattr(phase5, "explain", fake)
    rows = [{"review_id": "synthetic"}]
    phase5.execute(None, rows, tmp_path, {"device": "cpu"}, [0])
    phase5.execute(None, rows, tmp_path, {"device": "cpu"}, [0])
    assert len(calls) == 1
    path = tmp_path / "0000.json"
    data = json.loads(path.read_text())
    data["data"]["record"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Checkpoint fingerprint"):
        phase5.execute(None, rows, tmp_path, {"device": "cpu"}, [0])
