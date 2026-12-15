import hashlib

import pytest

from reviewlens.data.prepare_splits import nested_ranks
from reviewlens.supervised.development import GateError
from reviewlens.supervised.phase3c_gate import prove_cohort


def fixture_rows():
    train = [(i + 1, f"source-{i}") for i in range(20)]
    ranks = nested_ranks(len(train), (8,), 43)
    candidate = [
        (source, key, ranks[ordinal])
        for ordinal, (source, key) in enumerate(train)
        if ordinal in ranks
    ]
    return train, candidate


def verify(train, candidate, excluded=()):
    return prove_cohort(candidate, train, excluded, size=8, train_count=len(train), seed=42)


def test_exact_ordered_cohort_fingerprint():
    train, candidate = fixture_rows()
    expected = hashlib.sha256(
        b"".join(key.encode() + b"\0" for _, key, _ in sorted(candidate, key=lambda row: row[2]))
    ).hexdigest()
    assert verify(train, list(reversed(candidate))) == expected


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "foreign", "excluded", "different_rank"]
)
def test_cohort_mismatch_is_rejected(change):
    train, candidate = fixture_rows()
    source, key, rank = candidate[0]
    excluded = [key] if change == "excluded" else []
    if change == "missing":
        candidate.pop()
    if change == "duplicate":
        candidate[-1] = candidate[0]
    if change == "foreign":
        candidate[0] = (source, "outside", rank)
    if change == "different_rank":
        candidate[0] = (source, key, rank + 1)
    with pytest.raises(GateError):
        verify(train, candidate, excluded)
