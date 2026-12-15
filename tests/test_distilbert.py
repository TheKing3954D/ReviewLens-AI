import numpy as np
import pytest
import torch
from transformers import BertTokenizer, DistilBertConfig, DistilBertForSequenceClassification

from reviewlens.supervised.development import GateError
from reviewlens.supervised.distilbert_evaluate import paired_intervals
from reviewlens.supervised.distilbert_pilot import decode, encode, labels, truncated
from reviewlens.supervised.distilbert_train import (
    choose_checkpoint,
    save_checkpoint,
    training_batches,
)


def tiny_tokenizer():
    return BertTokenizer(
        vocab={
            tok: i
            for i, tok in enumerate(
                ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "not", "good", "food", "cold")
            )
        }
    )


def test_label_mapping_decoding_and_truncation():
    tokenizer = tiny_tokenizer()
    text = "NOT good food cold."
    raw = encode(tokenizer, [text])[0]
    assert tokenizer.convert_ids_to_tokens(raw)[1:3] == ["not", "good"]
    assert truncated(raw, 4) == tokenizer(text, truncation=True, max_length=4)["input_ids"]
    assert truncated(raw, 128) == raw
    assert labels([1, 2, 3, 4, 5], device="cpu").tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_array_equal(decode(torch.eye(5)), [1, 2, 3, 4, 5])
    with pytest.raises(GateError):
        labels([0, 6], device="cpu")


def test_checkpoint_selected_by_macro_f1_and_reload(tmp_path):
    import random

    items = [[1] * n for n in range(1, 25)]
    groups = training_batches(items, len(items), 4, random.Random(42))
    assert sorted(key for group in groups for key in group) == list(range(len(items)))
    assert groups == training_batches(items, len(items), 4, random.Random(42))
    assert choose_checkpoint([{"macro_f1": 0.5}, {"macro_f1": 0.6}, {"macro_f1": 0.6}]) == 1

    tokenizer = tiny_tokenizer()
    model = DistilBertForSequenceClassification(
        DistilBertConfig(
            vocab_size=len(tokenizer),
            dim=16,
            hidden_dim=32,
            n_layers=1,
            n_heads=2,
            id2label={i: str(i + 1) for i in range(5)},
        )
    ).eval()
    inputs = tokenizer("not good", return_tensors="pt", return_token_type_ids=False)
    with torch.inference_mode():
        expected = model(**inputs).logits
    path = tmp_path / "trained"
    save_checkpoint(model, tokenizer, path)
    restored = DistilBertForSequenceClassification.from_pretrained(
        path, local_files_only=True
    ).eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(**inputs).logits, expected)


def test_paired_bootstrap_identical_models():
    matrix = np.zeros((3, 2, 5, 5), dtype=np.int64)
    for i in range(3):
        matrix[i, :, i, i] = 2
    result = paired_intervals(matrix, 5, replicates=20)[0]
    assert result["point_difference"] == 0
    assert result["percentile_95"] == [0, 0]


def test_dynamic_length_bucketing_restores_prediction_order(monkeypatch):
    from reviewlens.supervised import distilbert_train

    class Classifier:
        def eval(self):
            return self

        def __call__(self, ids):
            from types import SimpleNamespace

            return SimpleNamespace(logits=torch.nn.functional.one_hot(ids, num_classes=5).float())

    def collate(_tokenizer, rows, _maximum):
        return {"ids": torch.tensor([row[0] for row in rows], dtype=torch.long)}

    monkeypatch.setattr(distilbert_train, "collate", collate)
    tokens = [[4, 0, 0, 0], [1], [3, 0], [0, 0, 0], [2]]
    result = distilbert_train.predict(Classifier(), None, tokens, maximum=3, batch_size=2)
    np.testing.assert_array_equal(result, [5, 2, 4, 1, 3])
