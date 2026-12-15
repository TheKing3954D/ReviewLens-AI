# Architecture and publication map

The [system diagram](../README.md#how-the-components-connect) shows separate research and inference paths. Run modules from the checkout root. Original package paths stay stable for imports, notebook mounts, source hashes and checkpoint identities.

| Original location | Publication location and role |
|---|---|
| src/reviewlens/data | Same path for bounded inspection, profiling, eligibility, language metadata and business splits |
| src/reviewlens/supervised and evaluation | Same paths for [RQ1](../research/rq1.md), development gates, model training, validation and ordinal metrics |
| deployment/kaggle-phase3c | Same path for CUDA training, interactive cells, independent metrics copy, publication, recovery and restoration. Notebook outputs and metadata stripped |
| src/reviewlens/clustering | Same path for [RQ2](../research/rq2.md). cohort and phase4c prepare inputs, extraction aligns spans, pilot embeds, compare4c fits six methods, scale4c varies prefixes, themes4c selects representatives |
| src/reviewlens/explain and app | Same paths for [RQ3](../research/rq3.md). phase5 handles attribution and diagnostics, explorer handles inference, explorer_export handles batch recovery, study and human_analysis remain prospective |
| configs and tests | Same paths plus publication contract tests. Deployment tests remain beside the standalone runner |
| reports/results/task10, task11, task12 and task13b | Selected execution and rendering scripts remain at their path-dependent locations. Only approved authored cases, protocols and checksums accompany them |
| reports/results/task07, task11 and task13 | Aggregate CSVs in [results/metrics](../results/metrics). clustering.csv projects eight non-text columns from q2-final-metrics.csv |
| docs, historical reports and plots | Research summaries in research, charts from scripts/figures.py, live synthetic captures in assets/screenshots |
| data, models, runs, artifacts and archive | Private inputs, annotations, rows, vectors, weights, optimiser and session state excluded |
| Audit walkthroughs, one-off corrections, sealing scripts, logs, caches and generated package metadata | Historical or temporary material retained only in the original workspace |

The [source manifest](source.sha256) protects configurations, the exact attribution module, authored inputs and Kaggle identity files. Keep hash-bound sources outside automatic formatting. Other formatted utilities may produce different source fingerprints. Never resume historical checkpoints with changed code.

See the [local verification record](verification.md) for the scope of the checks.
