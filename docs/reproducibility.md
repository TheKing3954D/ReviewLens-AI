# Reproduction guide

Start with [installation](../README.md#quick-start). CPython 3.12 is the supported local interpreter. The [macOS ARM64 snapshot](../requirements-macos-arm64.txt) records the historical base environment. Streamlit and the separate clustering dependencies are extras. The package uses its own SHAP and LIME implementations. Installing external explainer packages would change the protocol.

## Checks without restricted assets

```sh
python -m pip check
ruff check
ruff format --check
python -m pytest -q tests deployment/kaggle-phase3c
python scripts/figures.py
```

The CI subset needs only pytest and Ruff. Full synthetic tests include tiny randomly initialised networks and six clustering algorithms. For private model checks use [local setup](../models/README.md), then run `python reports/results/task13b/smoke_app.py`. CPU is portable across tested Mac modes. Use MPS only when `python -m reviewlens.evaluation.check_device` confirms availability. For memory pressure close other model processes. A mismatched digest requires restoring the matching files. Never edit a lock to force a pass.

## Authorised research only

These commands describe separate historical stages. Use an isolated private checkout and unused outputs. They are outside the public smoke suite. Obtain data rights, the exact original payloads, pinned model assets and phase approvals first. The historical pipeline is tied to specific reports and split hashes. Regenerated metadata can differ. Keep original approved manifests for downstream gates.

### Preparation and rating models

Only with explicit permission for full archive processing, place the read-only archive at the root and run

```sh
python -m reviewlens.data.prepare_archive yelp_dataset.tar --output data/interim/phase2 --seed 42
python -m reviewlens.supervised.development --output data/interim/phase3a-development
for n in 10000 25000 50000 100000 200000; do
  python -m reviewlens.supervised.baseline --size "$n" --output "runs/phase3a/$n"
done
python -m reviewlens.supervised.compare_baseline runs/phase3a reports/results/phase3a-comparison.json
python -m reviewlens.supervised.transformer_data --output runs/phase3b/gate-b.json
python -m reviewlens.supervised.distilbert_pilot --fetch
python -m reviewlens.supervised.distilbert_train --size 10000 --maximum 256 --batch 16 --accumulation 2 --inference-batch 64 --output runs/phase3b/distilbert-10000
python -m reviewlens.supervised.distilbert_evaluate --training runs/phase3b/distilbert-10000 --output runs/phase3b/validation
```

The 200k transformer used a separate Tesla T4 environment (Python 3.13.16, CUDA 13.0). Retain the compatible CUDA Torch build and [runner requirements](../deployment/kaggle-phase3c/requirements.txt). The [interactive notebook](../deployment/kaggle-phase3c/phase3c-interactive-06e.ipynb) defaults to disabled. Configure private mounts and Kaggle secrets in the platform, run drill-seed and drill-confirm in separate sessions, and verify the numbered snapshot before enabling a separately approved private transfer or training. Never use public mounts. The local export and restoration commands below require separate prerequisites. Restoration needs the original verified archive and extracted publication files under models.

```sh
python deployment/kaggle-phase3c/export_local.py data/interim/phase3c-kaggle-private
export HF_HUB_OFFLINE=1
python deployment/kaggle-phase3c/task07_restore.py
python deployment/kaggle-phase3c/task07_inference.py --device cpu --output reports/results/task07/inference-cpu.json
python deployment/kaggle-phase3c/task07_audit.py
python deployment/kaggle-phase3c/task07_history.py
```

### Theme discovery

Install the separate environment with `python -m pip install -e '.[clustering,eda,transformer,mps]'` in a dedicated checkout. Restore the locked phase 2 selectors, task09 cohort-v2 annotation manifest and authorised model directories. Use en_core_web_sm 3.8.0 and the exact InstructABSA and MiniLM revisions in extraction.py and pilot.py. For authorised owners, `python scripts/configure_local.py "$HOME/Desktop/ReviewLense" --prompt` also extracts the original instruction locally and verifies its hash. This helper requires the trusted model bundle. See the [full ordered commands](../reports/results/task10/reproduce.md) for extraction, embeddings, controlled comparisons and scale runs. New source fingerprints require fresh output directories. Historical dependency overlays in these commands can be omitted when installed directly.

### Explanations

Use a separate private checkout with the complete development manifests, restored validation predictions and frozen model files. Do not prepare over a linked lock. The historical device was MPS. Preparation benchmarks and locks a new cohort. For exact replay start at run with the authorised original lock and background.

```sh
python -m reviewlens.explain.phase5 prepare --device mps
python -m reviewlens.explain.phase5 run --device mps
python reports/results/task12/technical.py
python reports/results/task13b/run_cases.py
```

Only publish reviewed aggregates. Private renderers can emit restricted text. The prospective human study requires independent permission and genuine participants.
