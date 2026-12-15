import numpy as np

from reviewlens.clustering.compare4c import ALGORITHMS, agreement, estimator, grids, metrics
from reviewlens.clustering.themes4c import themes


def test_frozen_grids_and_six_algorithms():
    rng = np.random.default_rng(42)
    x = np.vstack([rng.normal(mean, 0.1, (40, 8)) for mean in (-2, 0, 2)])
    options = list(grids(x))
    assert len(options) == 27
    assert {name for name, _ in options} == set(ALGORITHMS)
    for name in ALGORITHMS:
        params = next(p for n, p in options if n == name)
        assert estimator(name, params, 42).fit_predict(x).shape == (120,)


def test_noise_and_shared_observations():
    x = np.array([[0.0, 0.0], [0.1, 0.0], [4.0, 0.0], [4.1, 0.0], [2.0, 0.0]])
    labels = np.array([0, 0, 1, 1, -1])
    score = metrics(x, labels)
    assert score["assigned"] == 4
    assert score["adjusted_silhouette"] < score["silhouette"]
    assert metrics(x, np.full(5, -1))["adjusted_silhouette"] == -1
    stability = agreement(labels, [0, 0, 2, -1], np.array([0, 1, 2, 4]))
    assert stability["assigned_ari"] == 1
    assert stability["joint_coverage"] == 0.75
    assert stability["noise_jaccard"] == 1


def test_class_tfidf_uses_assigned_clusters_and_actual_representatives():
    rows = [
        {"id": str(i), "business_id": str(i), "aspect": phrase, "context": phrase}
        for i, phrase in enumerate(
            ["tomato soup", "tomato soup", "friendly waiter", "garden chairs"]
        )
    ]
    result = themes(rows, np.eye(4), np.array([0, 0, 1, -1]))
    assert [entry["aspects"] for entry in result] == [2, 1]
    assert [entry["prevalence"] for entry in result] == [0.5, 0.25]
    for entry in result:
        assert not entry["human_verified"] and entry["representatives"]
    assert result[0]["aspect_phrases"] == ["tomato soup"]
