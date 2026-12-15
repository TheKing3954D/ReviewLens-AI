import csv
import io
import json
import zipfile

import pytest

from reviewlens.explain.explorer import markup, parse_batch, summary
from reviewlens.explain.explorer_export import complete_batch, exports, resume_batch


def test_escaping_unicode_and_truncated_tail():
    text = "🍛 <fish> and <tail>"
    a, b = 2, 8
    values = [{"start": a, "end": b, "phrase": text[a:b], "attribution": -1.0}]
    result = markup(text, values, 12, True)
    assert 'class="oppose">&lt;fish&gt;' in result
    assert 'class="tail"' in result and "<tail>" not in result
    assert "opposes" in summary([], values, 1) and "“<fish>”" in summary([], values, 1)
    with pytest.raises(ValueError, match="highlight"):
        markup(text, [{**values[0], "end": 16}], 12, True)


def test_batch_validation():
    assert parse_batch('id,text\nréview,"Very טוב, 🍛"\n'.encode()) == [("réview", "Very טוב, 🍛")]
    for raw in (
        b"id,text\na,\n",
        b"id,text\na,one\na,two\n",
        b"text,id\none,1\n",
        b"id,text\na,x,extra\n",
    ):
        with pytest.raises(ValueError):
            parse_batch(raw)


def test_checkpoint_interrupt_resume_exports(tmp_path):
    rows = [("=ID", "Good"), ("next", "Bad")]

    def predict(text):
        attr = {"start": 0, "end": len(text), "phrase": text, "attribution": 0.25}
        return {
            "text": text,
            "model": "lr",
            "rating": 2,
            "predicted_probability": 0.5,
            "inference_seconds": 0.02,
            "probabilities": [0.125, 0.5, 0.125, 0.125, 0.125],
            "visible_end": len(text),
            "truncated": False,
            "methods": {
                "shap": {
                    "output_space": "logit",
                    "support": [attr],
                    "oppose": [],
                    "source_groups": [attr],
                }
            },
        }

    run = complete_batch(tmp_path, rows, "lr", predict)
    next(run)
    run.close()
    assert len(resume_batch(tmp_path, rows, "lr")) == 1
    assert len(list(complete_batch(tmp_path, rows, "lr", predict))) == 1
    saved = list(resume_batch(tmp_path, rows, "lr").values())
    artifacts = exports(saved)
    assert len(json.loads(artifacts["Explanations JSON"][1])) == 2
    assert (
        list(csv.DictReader(io.StringIO(artifacts["Predictions CSV"][1].decode())))[0]["id"]
        == "'=ID"
    )
    assert (
        len(zipfile.ZipFile(io.BytesIO(artifacts["Review visualisations ZIP"][1])).namelist()) == 2
    )
    p = tmp_path / "000.json"
    data = json.loads(p.read_text())
    data["result"]["model"] = "bert"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        resume_batch(tmp_path, rows, "lr")
