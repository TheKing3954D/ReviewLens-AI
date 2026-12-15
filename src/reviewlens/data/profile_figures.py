"""Create labelled EDA figures from aggregate profiles."""

from itertools import pairwise

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LENGTH_EDGES = (0, 10, 25, 50, 100, 200, 400, 800)


def save_figures(directory, report):
    review = report["review"]
    scope_label = "Complete review member" if report["population_scope"] == "complete_target_members" else "Partial archive prefix"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.text(0.01, 0.015, f"Yelp Open Dataset · {scope_label}", color="#445165", size=9)
        fig.savefig(directory / f"{name}.png", dpi=240)
        fig.savefig(directory / f"{name}.svg")
        plt.close(fig)

    for scope, title in (("overall", "Star ratings across Yelp reviews"),
                         ("restaurant", "Star ratings for restaurant-linked reviews")):
        values = review["ratings"][scope]
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        fig.set_layout_engine("constrained", h_pad=0.3)
        ax.bar([str(star) for star in values], list(values.values()), color="#22607b")
        ax.set(title=title, xlabel="Stars", ylabel="Reviews with valid ratings")
        ax.ticklabel_format(axis="y", style="plain")
        save(fig, f"ratings_{scope}")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    fig.set_layout_engine("constrained", h_pad=0.3)
    edges = (*LENGTH_EDGES, float("inf"))
    labels = [f"{lo}–{hi - 1}" if hi != float("inf") else f"{lo}+"
              for lo, hi in pairwise(edges)]
    for scope, label, color in (
        ("restaurant", "Restaurant", "#22607b"),
        ("known_non_restaurant", "Known non-restaurant", "#a64125"),
    ):
        lengths = review["length_words"][scope]
        totals = [sum(count for length, count in lengths["histogram"].items() if lo <= length < hi)
                  for lo, hi in pairwise(edges)]
        shares = [100 * count / lengths["count"] if lengths["count"] else 0 for count in totals]
        ax.plot(labels, shares, marker="o", linewidth=2, label=label, color=color)
    ax.set(title="Review length by business scope", xlabel="Whitespace-delimited words",
           ylabel="Reviews with usable text within scope (%)")
    ax.legend(frameon=False)
    save(fig, "review_lengths")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    fig.set_layout_engine("constrained", h_pad=0.3)
    joins = review["join_counts"]
    malformed = review["counts"].get("records", 0) - sum(joins.values())
    labels = ("Restaurant", "Known non-restaurant", "Unknown business ID", "Invalid business ID", "Invalid JSONL record")
    values = [*joins.values(), malformed]
    denominator = sum(values)
    shares = [value / denominator * 100 if denominator else 0 for value in values]
    bars = ax.barh(labels, shares, color=["#22607b", "#639390", "#a64125", "#a64125", "#a64125"])
    ax.bar_label(bars, labels=[f"{value:,}" for value in values], padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(shares) * 1.25, 1))
    ax.set(title="Review coverage under the exact Restaurants rule", xlabel="All review lines (%)")
    save(fig, "restaurant_coverage")
