#!/bin/zsh
set -eu
condition=$1
if [[ "$condition" != instruct && "$condition" != spacy ]]; then exit 2; fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for prefix in 5000 10000; do
  printf -v last '%07d' $((prefix / 10 - 1))
  until [[ -f "artifacts/task10/compare-$condition-3000/comparison.json" &&
          -f "artifacts/task10/$condition-embeddings/$last/receipt.json" ]]; do sleep 20; done
  .venv/bin/python -m reviewlens.clustering.scale4c --input artifacts/task10/input \
    --extraction "artifacts/task10/$condition" --embedding "artifacts/task10/$condition-embeddings" \
    --annotation-manifest artifacts/task09/cohort-v2/manifest.json --protocol reports/results/task10/protocol.md \
    --output "artifacts/task10/scale-$condition-$prefix" --condition "$condition" --prefix "$prefix" \
    --control "artifacts/task10/compare-$condition-3000/comparison.json"
done
