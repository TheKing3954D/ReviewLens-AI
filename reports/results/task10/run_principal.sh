#!/bin/zsh
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for prefix in 3000 5000 10000; do
  printf -v last '%07d' $((prefix / 10 - 1))
  until [[ -f "artifacts/task10/instruct/$last/receipt.json" ]]; do
    if ! pgrep -f 'reviewlens.clustering.phase4c instruct' > /dev/null; then
      print -u2 "InstructABSA process ended before the ${prefix}-review checkpoint."
      exit 1
    fi
    sleep 10
  done
  .venv/bin/python -m reviewlens.clustering.phase4c embedding --batch 10 --limit "$prefix" \
    --source artifacts/task10/instruct --source-kind instruct --assets artifacts/task09/assets/minilm \
    --output artifacts/task10/instruct-embeddings > "reports/results/task10/instruct-embeddings-$prefix.json"
  if [[ "$prefix" == 3000 ]]; then
    PYTHONPATH=artifacts/task10/deps .venv/bin/python -m reviewlens.clustering.compare4c \
      --input artifacts/task10/input --extraction artifacts/task10/instruct \
      --embedding artifacts/task10/instruct-embeddings --annotation-manifest artifacts/task09/cohort-v2/manifest.json \
      --protocol reports/results/task10/protocol.md --output artifacts/task10/compare-instruct-3000 \
      --condition instruct --prefix 3000
  fi
done
