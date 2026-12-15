# Task 10 reproduction

Use the project-local Python 3.12 environment and the pinned Task 09 model assets. The official HDBSCAN 0.8.44 wheel is installed under `artifacts/task10/deps` for DBCV. Cluster fitting uses the existing scikit-learn 1.9.1 environment. Use a fresh output directory for a different experiment. Keep private review bodies, vectors, labels and example sentences local.

## Ranked input and processing

Run from the project root. The first command is for an unused output directory. The existing prepared input should be reused.

```sh
shasum -a 256 -c reports/results/task10/protocol.sha256
.venv/bin/python -m reviewlens.clustering.phase4c prepare
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m reviewlens.clustering.phase4c instruct --batch 10 \
  --device mps --assets artifacts/task09/assets/instruct --output artifacts/task10/instruct
PYTHONPATH=artifacts/task09/deps .venv/bin/python -m reviewlens.clustering.phase4c spacy \
  --batch 10 --output artifacts/task10/spacy
.venv/bin/python -m reviewlens.clustering.phase4c embedding --batch 10 \
  --source artifacts/task10/spacy --source-kind spacy --assets artifacts/task09/assets/minilm \
  --output artifacts/task10/spacy-embeddings
/bin/zsh reports/results/task10/run_principal.sh
```

The default full processing limit is 10,000. It can be set to 3,000 or 5,000 at a verified boundary. With batch size 10, prefixes extend in the same checkpoint directory. Use the same device and parameters when resuming extraction. The principal script waits for the next verified InstructABSA prefix before embedding it, reuses earlier verified work, and runs the controlled comparison after the first complete prefix. Run `monitor.py` in a separate local process with permission to inspect macOS resource counters.

## Controlled and scale comparisons

The following runs the separate linguistic comparator. The principal command is in `run_principal.sh`.

```sh
PYTHONPATH=artifacts/task10/deps .venv/bin/python -m reviewlens.clustering.compare4c \
  --input artifacts/task10/input --extraction artifacts/task10/spacy \
  --embedding artifacts/task10/spacy-embeddings \
  --annotation-manifest artifacts/task09/cohort-v2/manifest.json \
  --protocol reports/results/task10/protocol.md \
  --output artifacts/task10/compare-spacy-3000 --condition spacy --prefix 3000
/bin/zsh reports/results/task10/run_scale.sh spacy
/bin/zsh reports/results/task10/run_scale.sh instruct
MPLCONFIGDIR="$PWD/artifacts/task10/mpl" .venv/bin/python reports/results/task10/render.py
```

Each completed model configuration is reusable from a verified attempt envelope. A stopped or failed configuration is retained for analysis. Use a new output namespace when a failed run needs different execution parameters. Themes and representative text are kept in the private condition directory. The figure generator produces aggregate tables and figures separately from the raw representative contexts.


After the runs finish, regenerate results and independently verify the artifact manifest:

```sh
MPLCONFIGDIR="$PWD/artifacts/task10/mpl" .venv/bin/python reports/results/task10/build_report.py
.venv/bin/python reports/results/task10/verify_artifacts.py
.venv/bin/python reports/results/task10/verify_artifacts.py --source-alignment
```
