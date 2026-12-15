# RQ3 · Explanation diagnostics

To what extent do Explainable AI (XAI) methods improve human reviewers’ understanding of model predictions and their ability to identify reviews requiring further examination?

The human question remains unanswered. The [proposed revision](../README.md#explain) follows the technical evaluation and awaits acceptance. The study implementation separates model simulation from flagging errors of at least two stars. Recruitment requires ethics and data clearance.

The [explanation engine](../src/reviewlens/explain/phase5.py) fixes 300 validation reviews from distinct businesses. Seed 4212 balances ratings, length, confidence and errors, excluding ten pilot businesses. Error enrichment prevents prevalence estimates. Up to 16 contiguous groups cover the visible encoder prefix. Removing groups replaces text with spaces for logistic regression and masks fixed token positions for DistilBERT. The former still sees the suffix.

[SHAP](../docs/references.md) explains predicted-class logits with an independent linear background of 512 training reviews or six transformer permutation paths. Projecting overlapping n-grams onto words is approximate. LIME fits weighted ridge to probabilities from 160 draws with cosine kernel width 25. Compare signs and ranks within shared groups. Raw magnitudes use incompatible scales.

| Model and method | Top 20% deletion minus random (pp) | Retention gap (pp) | Repeat top-five Jaccard | Mean seconds |
|---|---:|---:|---:|---:|
| Logistic SHAP | 33.39 | −15.78 | 1.000 | .027 |
| Logistic LIME | 37.44 | −18.23 | .740 | .006 |
| DistilBERT SHAP | 28.93 | 23.52 | .630 | .474 |
| DistilBERT LIME | 30.48 | 23.92 | .673 | .773 |

[Full aggregate table](../results/metrics/q3-technical-summary.csv). The drop in original-class probability is compared to three random orders. Negative retention gaps mean confidence increased after removing competing evidence. The DistilBERT LIME advantage of 1.56 points has an exploratory paired 95% interval of −0.14 to 3.17. Perturbations can create unnatural text. Two extra seeds on 30 reviews assess repeatability. Shared-group signs and rank overlap measure agreement, with cross-model comparisons restricted to matching classes.

The [authored cohort](../reports/results/task13b/unseen-review-cohort.json) covers six scenarios and six predeclared edits. Eleven argmax responses moved as expected across twelve model-edit pairs. All twelve expected-star values moved as predicted. This designed demonstration supplies neither independent labels nor usability evidence. [Reproduce RQ3](../docs/reproducibility.md)
