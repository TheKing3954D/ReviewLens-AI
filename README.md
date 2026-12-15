# ReviewLens AI · A Lens for Understanding Customer Reviews

**Predict | Discover | Explain**

How much can a restaurant review tell us about its star rating? ReviewLens compares two rating models, looks for recurring themes in the aspects people mention, and shows which words influence a particular prediction.

[Research guides](docs/architecture.md) · [Run locally](docs/reproducibility.md) · [Aggregate results](results/metrics) · [Explorer setup](models/README.md)

## Predict

**How accurately can TF-IDF with logistic regression and DistilBERT predict five-star ratings from review text?**

Of 6,990,280 Yelp reviews, 4,724,471 matched the restaurant scope. Quarantining 4,187 rows left **4,720,284 eligible reviews**. Both models below trained on the same 200,000 reviews. The 708,045 validation reviews come from different businesses.

| Validation metric | Logistic regression | DistilBERT |
|---|---:|---:|
| Macro-F1 | 59.67% | **66.13%** |
| Exact accuracy | 66.82% | **72.16%** |
| Within one star | 95.92% | **97.88%** |
| Mean absolute error | 0.387 stars | **0.307 stars** |

The 6.46 percentage point macro-F1 gain includes improvements across all five classes. Two-star reviews remain the hardest by F1. Final held-out evaluation is pending.

![Training sizes, matched validation metrics, absolute error counts and class F1](results/figures/ratings.png)

Blue shows logistic regression and green shows DistilBERT. Lines connect measured cohort sizes only. [Rating experiments and checkpoint recovery](research/rq1.md)

## Discover

**How effectively can K-Means, agglomerative clustering, DBSCAN, HDBSCAN, Gaussian mixtures, and spectral clustering group review embeddings by service issue and provide evidence about customer intent?**

On 10,000 reviews InstructABSA yielded **85,366** source-aligned aspects and spaCy yielded **168,992** candidate spans. The six-method comparison used 3,000 contextual aspect observations per extraction condition.

![Coverage and assigned-point silhouette for the InstructABSA comparison](results/figures/themes.png)

Eight-cluster K-Means with contextual MiniLM had the highest silhouette among full-coverage solutions, just **0.0197**. The themes overlap substantially. Coverage measures assignment, and human theme validation and Yelp extraction accuracy remain open. [Discovery design and limitations](research/rq2.md)

## Explain

**Original question** — To what extent do Explainable AI (XAI) methods improve human reviewers’ understanding of model predictions and their ability to identify reviews requiring further examination?

**Proposed revision, acceptance pending** — How effectively do SHAP and LIME explain rating predictions on unseen restaurant reviews in terms of faithfulness, stability, agreement and computational efficiency, and how can these explanations be presented in a practical review-analysis system?

The original human study is incomplete. Technical evidence spans **1,320 primary explanations** across two designs. Four combinations on 300 validation reviews supplied 1,200 explanations. Another 120 came from 30 newly authored reviews. In six controlled edits across two models, 11 of 12 predicted ratings moved in the expected direction. These cases have no independent rating labels.

![Probability drops above random deletion, repeat overlap and average computation time](results/figures/explanations.png)

Green indicates LIME. Deleting influential groups generally reduced predicted-class probability more than random deletion. The relative performance depends on the model and diagnostic. [Methods, uncertainty and study status](research/rq3.md)

## How the components connect

```mermaid
flowchart TD
  A[Yelp archive] --> B[Filter and quarantine duplicates]
  B --> C[Locked business-disjoint cohorts]
  C --> D[RQ1 · Five-class rating models]
  C --> E[RQ2 · Aspect extraction]
  E --> F[MiniLM embeddings and clustering]
  C --> G[RQ3 · Validation explanations]
  D --> G
  D --> H[Local XAI Explorer]
  I[Authored or user input] --> H
  H --> J[SHAP and LIME on demand]
  F -. Future theme browsing .-> H
```

The Explorer supports single reviews, controlled edits and resumable CSV batches. Theme browsing is future work.

### An edit from four stars to one

The screenshots show the running CPU logistic model on a synthetic pair. The first review praises the soup and staff but criticises the bread. The edit changes the first two details.

![Input and predicted ratings in the local Explorer](assets/screenshots/comparison.png)
![Five rating probabilities and signed SHAP and LIME contributions](assets/screenshots/explanations.png)

Green highlights support for the displayed prediction and red indicates opposing evidence. Each column explains its own predicted class. SHAP logits and LIME coefficients have different scales.

## Quick start

Use CPython 3.12 from the repository root. Access to the private repository is required.

```sh
git clone https://github.com/TheKing3954D/ReviewLens-AI.git
cd ReviewLens-AI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,eda,app]'
python -m pytest -q tests deployment/kaggle-phase3c
python scripts/figures.py
```

For authorised users with the [trusted research bundle](models/README.md), continue with

```sh
python scripts/configure_local.py "$HOME/Desktop/ReviewLense"
python app/launch_xai.py
```

Open [the local Explorer](http://127.0.0.1:8774). The repository excludes private data, model weights and experiment caches. See [data access](data/README.md) and [reproduction commands](docs/reproducibility.md) for hardware, dependencies, the 256-token encoder limit and private prerequisites.

## Credit and citation

[Vraj Thakkar](https://github.com/TheKing3954D) · Cite this software using [CITATION.cff](CITATION.cff) and identify the commit used. Thanks to Yelp for the research dataset and to the authors of [the underlying methods](docs/references.md). Licensing and institutional clearance for public release remain pending.
