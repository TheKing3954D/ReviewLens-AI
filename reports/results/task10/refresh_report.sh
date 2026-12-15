#!/bin/zsh
set -eu
export MPLCONFIGDIR="$PWD/artifacts/task10/mpl" OMP_NUM_THREADS=1
previous=''
while true; do
  state=''
  for condition in instruct spacy; do
    for prefix in 3000 5000 10000; do
      printf -v last '%07d' $((prefix / 10 - 1))
      for stage in "$condition" "$condition-embeddings"; do
        if [[ -f "artifacts/task10/$stage/$last/receipt.json" ]]; then state+=" ${stage}-${prefix}"; fi
      done
    done
    for artifact_path in "compare-$condition-3000/themes-private.json" "scale-$condition-5000/scale.json" "scale-$condition-10000/scale.json"; do
      if [[ -f "artifacts/task10/$artifact_path" ]]; then state+=" $artifact_path"; fi
    done
  done
  if [[ "$state" != "$previous" ]]; then
    .venv/bin/python reports/results/task10/build_report.py
    previous="$state"
  fi
  if [[ "$state" == *"scale-instruct-10000/scale.json"* && "$state" == *"scale-spacy-10000/scale.json"* ]]; then
    exit 0
  fi
  sleep 30
done
