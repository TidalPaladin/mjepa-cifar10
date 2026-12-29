#!/bin/bash
set -euo pipefail
base=/mnt/data/compass-loop-v7
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1} TORCHDYNAMO_DISABLE=0
for name in "$@";do
 case "$name" in w-moderate|x-strong|y-anchor|z-rank|aa-staged|reference) ;; *) exit 1;; esac
 d=$base/$name
 export PYTHONPATH=$d:$PWD
 if [[ "$name" != reference ]]; then
  .venv/bin/python "$d/cache.py" > "$d/cache.log" 2>&1
  cmp "$d/indices.json" "$base/reference/indices.json"
  .venv/bin/python "$d/train.py" > "$d/train.log" 2>&1
 fi
 sha256sum "$d"/{thresholds.json,weights.pt,indices.json} > "$d/locked.sha256"
 .venv/bin/python "$base/compare.py" >"$d/compare.log" 2>&1
 sha256sum -c "$d/locked.sha256"
done
for name in "$@";do
 d=$base/$name
 PYTHONPATH=$d:$PWD .venv/bin/python "$base/fixed.py" >"$d/fixed.log" 2>&1
  PYTHONPATH=$d:$PWD .venv/bin/python "$base/grids.py" >"$d/grids.log" 2>&1
done
