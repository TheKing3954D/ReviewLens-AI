# RQ1 · Rating prediction

How accurately can TF-IDF with logistic regression and DistilBERT predict five-star ratings from review text?

A sparse lexical baseline tests how far local word combinations go. [DistilBERT](../docs/references.md) adds contextual representations. [Preparation](../data/README.md) preserves natural class imbalance. Seed 42 and ranked training ordinals give nested 10k, 25k, 50k, 100k and 200k baseline cohorts. Only 10k and 200k transformer runs were measured.

The [baseline configuration](../configs/phase3a-baseline.json) uses lowercase unigrams and bigrams, sublinear frequencies, L2 normalisation and up to 80,000 features. LBFGS uses C=4 and a 250-iteration cap. The separate convergence check stays separate in the [comparison](../results/metrics/comparison.csv).

The [transformer configuration](../configs/phase3b-distilbert.json) pins the base revision. The scaled run used 256 tokens, batches of 16 with two accumulation steps, two epochs and a learning rate of 0.00002. Kaggle Version 39 was restored offline. Recovery and best-model archives were checked separately. The epoch-two safetensors checkpoint loaded on CPU and MPS. A full optimiser resume is unverified. The saved version alone cannot establish the count of successful cloud publications.

On 708,045 validation reviews, the 200k macro-F1 difference was +6.46 points (paired business bootstrap, 300 replicates, seed 742, percentile 95% interval +6.32 to +6.61). Macro-F1 weights each rating equally. [Two-star F1](../results/metrics/per-class.csv) rose from .431 to .524. The transformer made 510,903 exact predictions and [182,114 adjacent errors](../results/metrics/error-distance.csv). Truncation can hide a late qualification. Validation informed development, so final generalisation remains open.

[Reproduce RQ1](../docs/reproducibility.md) · [Kaggle implementation](../deployment/kaggle-phase3c)
