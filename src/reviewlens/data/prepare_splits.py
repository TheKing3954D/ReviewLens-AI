"""Deterministic whole-business allocation and candidate sampling."""

from collections import Counter
from dataclasses import dataclass, field
import random

SPLITS = ("train", "validation", "test")
PROPORTIONS = (0.70, 0.15, 0.15)


def allocate(groups, seed):
    """Greedily minimise squared count and per-rating deviations, largest businesses first."""
    if len(groups) < len(SPLITS):
        raise ValueError("At least three eligible businesses are required.")
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda key: sum(groups[key]), reverse=True)
    totals = [sum(counts[i] for counts in groups.values()) for i in range(5)]
    targets = [[ratio * count for count in (sum(totals), *totals)] for ratio in PROPORTIONS]
    weights = [1 / max(sum(totals), 1) ** 2, *(0.2 / max(n, 1) ** 2 for n in totals)]
    assigned = [[0] * 6 for _ in SPLITS]
    result = {}
    for position, key in enumerate(order):
        values = (sum(groups[key]), *groups[key])
        empty = [i for i, counts in enumerate(assigned) if not counts[0]]
        choices = empty if len(order) - position == len(empty) else range(len(SPLITS))
        dest = min(choices, key=lambda i: sum(
            weight * value * (2 * (actual - target) + value)
            for weight, value, actual, target in zip(weights, values, assigned[i], targets[i])
        ))
        assigned[dest] = [actual + value for actual, value in zip(assigned[dest], values)]
        result[key] = SPLITS[dest]
    return result


@dataclass
class Distribution:
    ratings: Counter = field(default_factory=Counter)
    businesses: Counter = field(default_factory=Counter)
    lengths: Counter = field(default_factory=Counter)
    years: Counter = field(default_factory=Counter)

    def add(self, business, stars, words, year):
        self.ratings[stars] += 1
        self.businesses[business] += 1
        band = ("1–9" if words < 10 else "10–49" if words < 50 else "50–99"
                if words < 100 else "100–199" if words < 200 else "200+")
        self.lengths[band] += 1
        self.years[str(year) if year else "missing"] += 1

    def summary(self):
        total = sum(self.ratings.values())
        top = (len(self.businesses) + 99) // 100
        return {
            "reviews": total, "businesses": len(self.businesses),
            "ratings": {str(stars): self.ratings[stars] for stars in range(1, 6)},
            "length_bands": dict(self.lengths), "years": dict(self.years),
            "max_reviews_per_business": max(self.businesses.values(), default=0),
            "top_1_percent_business_review_share": (
                sum(n for _, n in self.businesses.most_common(top)) / total if total else None
            ),
        }


def nested_ranks(population, sizes, seed):
    """Return ordinal-to-rank mapping for one uniform ordered draw without replacement."""
    if not sizes or min(sizes) < 1:
        raise ValueError("Candidate sizes must be positive.")
    return {ordinal: rank for rank, ordinal in enumerate(
        random.Random(seed).sample(range(population), min(max(sizes), population)), 1
    )}


def diverse_offsets(groups, maximum, seed):
    """Randomise businesses and select one uniform eligible review per selected business."""
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    return {key: (rank, rng.randrange(sum(groups[key]))) for rank, key in enumerate(keys[:maximum], 1)}
