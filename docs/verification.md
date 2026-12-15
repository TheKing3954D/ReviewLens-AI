# Publication verification · 15 December 2026

The original workspace had no Git history. Publication began from an empty index. The six initial commits contain only additions from an allowlist. The review covered filenames, staged contents, notebook outputs, local paths, likely secrets, email addresses, identifier patterns, CSV schemas, plot inputs and synthetic browser images. A scan reduces risk and cannot prove that every possible secret is absent.

The before and after SHA-256 manifests covered 555 files across the original implementation, configuration, reports, selected model directories, explanation lock and background. Both sorted manifests had digest `44469bdbf7fa08f252ef82a802269d6831d4a17b60c82efd4e30f19bc4acffaf`. The detailed lists remain local. The original source archive and sealed evaluation data were outside this check.

| Local check | Result |
|---|---|
| Original tests including standalone deployment tests | 97 passed |
| Clean CPython 3.12 environment with dev, eda and app extras | Installed and pip check passed |
| Fresh local clone, full suite | 100 passed, three warnings |
| Lightweight CI selection | 15 passed |
| Package import walk | 37 submodules loaded |
| Ruff 0.17.7 | Lint and configured formatting passed |
| Frozen CPU models | Identical serialised five-class probabilities and signed support/opposition values for both explainers before and after |
| Streamlit AppTest | Both models, both explainers, edits and result clearing passed |

The CPU fixture was “Lovely soup but the bread was stale.” This is a bounded regression check. The warnings concerned CPU detection, a future HDBSCAN default and connectivity of the synthetic spectral graph. During browser capture a local static response generated an ASGI server error. The requested charts and highlights rendered and were visually inspected. AppTest passed independently.

No training runs, new research evaluation, human data collection or held-out access took place. Historical reproduction commands were documented without rerunning the experiments. GitHub visibility, rendering and hosted CI require separate remote verification.
