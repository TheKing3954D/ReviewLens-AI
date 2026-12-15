"""Freeze authored examples and directions before model inference."""

from pathlib import Path
import json

from reviewlens.explain.phase5 import sha256_file

SCENARIOS = {
    "strong_positive": [
        "The lemon gnocchi arrived steaming, the server remembered every dietary request, and the whole table wanted to come back.",
        "We loved the crisp mushroom tart and the cheerful staff. Dinner felt unhurried even though the dining room was full.",
        "Our bowls were beautifully seasoned, the iced tea came quickly, and the bill was refreshingly reasonable.",
        "The host found a quiet table for my grandfather, and the chef sent out an outstanding roasted squash plate.",
        "The fresh bread, bright salads and attentive service made our anniversary dinner feel special.",
    ],
    "strong_negative": [
        "The noodles were cold, our server ignored three requests, and the manager refused to correct the bill.",
        "We waited an hour for a table and another forty minutes for burnt fish. Nobody explained the delay.",
        "My soup was lukewarm and the table was sticky. They charged for a side that never arrived.",
        "The cashier mocked our questions, and the dry sandwich was nowhere near worth the price.",
        "There were dirty glasses on the table, the rice tasted stale, and the staff walked away from our complaint.",
    ],
    "neutral": [
        "The restaurant has six tables, a counter and a chalkboard with two lunch specials. I ordered soup and paid at the door.",
        "We sat by the window. Our order was a side of rice, grilled vegetables and two cups of tea.",
        "The lunch menu lists small and large portions. I tried the small plate and left at one.",
        "They seat people in the front room at noon and serve drinks from the counter.",
        "We ordered at a screen and collected our plates when our number appeared.",
    ],
    "mixed": [
        "The rosemary potatoes were excellent, but we waited forty minutes for water and nobody checked on us.",
        "Our server was thoughtful and quick. The burger was dry and the final bill felt high.",
        "The patio was calm and the dessert was lovely, though the main course arrived cold.",
        "The salad tasted fresh and the portions were generous. I had to ask twice to have the sticky table cleaned.",
        "The ramen broth was outstanding, but the room was deafening and the chairs were uncomfortable.",
    ],
    "negation_contrast": [
        "The stew was not good. It was not worth the price, even though the menu sounded promising.",
        "I expected slow service, but we did not wait at all and the waiter was pleasantly attentive.",
        "I cannot say the pizza was fresh, although the person at the counter was friendly.",
        "The room was not noisy after all, but the pasta was not especially good.",
        "It wasn't the cheapest option, yet I wasn't disappointed by the meal or service.",
    ],
    "ambiguous": [
        "I suppose the soup was memorable. The server said everyone orders it twice; I wasn't sure what to make of that.",
        "The dumplings tasted exactly as they did at my childhood cafeteria. I have complicated feelings about that.",
        "The menu said the kitchen was adventurous. The chef certainly took that description seriously.",
        "At least the tiny slice of cake gave us plenty of room for a second dinner somewhere else.",
        "The table next to us loved the chili. I spent most of dinner thinking about the rain.",
    ],
}
CHANGES = [
    (
        "auth-01",
        "The lemon gnocchi arrived cold, the server ignored every dietary request, and none of us wanted to return.",
        -1,
        "positive_to_negative",
    ),
    (
        "auth-06",
        "The noodles were hot, our server answered every request, and the manager quickly corrected the bill.",
        1,
        "negative_to_positive",
    ),
    (
        "auth-16",
        "The rosemary potatoes were excellent, and water arrived immediately with friendly service.",
        1,
        "mixed_service_resolution",
    ),
    (
        "auth-20",
        "The ramen broth was outstanding, and the room was quiet with comfortable chairs.",
        1,
        "mixed_contrast_resolution",
    ),
    (
        "auth-21",
        "The stew was good. It was worth the price, and the menu sounded promising.",
        1,
        "remove_negation",
    ),
    (
        "auth-22",
        "I expected slow service, and we waited a long time. The waiter was not attentive.",
        -1,
        "negation_service",
    ),
]
out = Path("reports/results/task13b/unseen-review-cohort.json")
rows = [
    {"id": f"auth-{i:02}", "scenario": s, "text": t}
    for i, (s, t) in enumerate(((s, t) for s, items in SCENARIOS.items() for t in items), 1)
]
data = {
    "provenance": "Newly authored for Task 13B before model inference. Scenario labels are design intentions, not ratings.",
    "selection": "First fixed ID in each scenario; every predefined edit and every direction mismatch reported.",
    "reviews": rows,
    "edits": [{"id": i, "modified": t, "direction": d, "type": k} for i, t, d, k in CHANGES],
}
with out.open("x") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
out.with_suffix(".sha256").write_text(f"{sha256_file(out)}  {out}\n")
