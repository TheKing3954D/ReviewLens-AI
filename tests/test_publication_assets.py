"""Check public evidence without any research payload."""

import csv
import json
from pathlib import Path
import re
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def test_configuration_and_frozen_source():
    for path in (ROOT / "configs").glob("*.json"):
        assert isinstance(json.loads(path.read_text()), dict)
    for line in (ROOT / "docs/source.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected


def test_links():
    for path in [ROOT / "README.md", *ROOT.glob("research/*.md"), *ROOT.glob("docs/*.md")]:
        for link in re.findall(r"\]\(([^)#]+)\)", path.read_text()):
            if not link.startswith(("https://", "http://")):
                assert (path.parent / link).exists(), link


def test_aggregate_results():
    with (ROOT / "results/metrics/error-distance.csv").open() as stream:
        errors = list(csv.DictReader(stream))
    for model in ["DistilBERT 200k", "Logistic Regression 200k"]:
        assert sum(int(r["reviews"]) for r in errors if r["model"] == model) == 708045
    with (ROOT / "results/metrics/q3-technical-summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and all(int(r["reviews"]) == 300 for r in rows)
