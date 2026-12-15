import json
import random

import numpy as np
import pytest
import torch

from kaggle_runner import (
    assert_feasible,
    batches_for,
    digest,
    pack,
    persist,
    restore,
    verify,
)


def test_external_manifest_pin_is_required(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Manifest fingerprint"):
        verify(tmp_path, "0" * 64)


def test_epoch_bucketing_covers_exact_rows_reproducibly():
    lengths = np.arange(99)
    first = batches_for(lengths, 8, 42)
    second = batches_for(lengths, 8, 42, 1)
    assert first != second and second == batches_for(lengths, 8, 42, 1)
    for epoch in (first, second):
        assert sorted(x for group in epoch for x in group) == list(range(99))


def test_compact_tokenization_preserves_separator_and_labels():
    class Tokenizer:
        pad_token_id = 0

        def __call__(self, texts, **kwargs):
            assert kwargs["truncation"] is False and texts == ["a", "b"]
            return {"input_ids": [[1, 5, 9, 2], [1, 2]]}

    tokens, lengths, labels = pack(Tokenizer(), [{"text": ["a", "b"], "stars": [5, 1]}], 2, 3)
    assert tokens.tolist() == [[1, 5, 2], [1, 2, 0]]
    assert lengths.tolist() == [4, 2] and labels.tolist() == [4, 0]


def test_checkpoint_roundtrip_restores_state_and_detects_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda _: torch.get_rng_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *_args, **_kwargs: None)
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    ident = {"protocol": 42}
    progress = {"epoch": 0, "step": 250}
    expected = model.weight.detach().clone()
    persist(torch, tmp_path, ident, progress, model, opt, scheduler, scaler)
    expected_random = (random.random(), np.random.random(), torch.rand(1).item())
    with torch.no_grad():
        model.weight.zero_()
    assert restore(torch, tmp_path, ident, model, opt, scheduler, scaler) == progress
    assert torch.equal(expected, model.weight)
    assert (random.random(), np.random.random(), torch.rand(1).item()) == expected_random
    with pytest.raises(ValueError, match="protocol"):
        restore(torch, tmp_path, {"protocol": 43}, model, opt, scheduler, scaler)
    pointer = json.loads((tmp_path / "latest.json").read_text())
    checkpoint = tmp_path / pointer["directory"] / "checkpoint.pt"
    assert digest(checkpoint) == pointer["sha256"]
    with checkpoint.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="fingerprint"):
        restore(torch, tmp_path, ident, model, opt, scheduler, scaler)


@pytest.mark.parametrize("bad", ["memory", "identity", "runtime"])
def test_full_run_gate_rejects_failed_probe(bad):
    ident = {"id": 1}
    report = {
        "status": "measured",
        "memory_ok": bad != "memory",
        "identity": {"id": 2} if bad == "identity" else ident,
        "budgeted_seconds_with_margin": 7200 if bad == "runtime" else 2000,
    }
    with pytest.raises(ValueError, match="full-run gate"):
        assert_feasible(report, ident, 1)
