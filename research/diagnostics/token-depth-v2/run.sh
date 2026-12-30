#!/bin/bash
set -eu
cd /home/tidal/Documents/cifar-loop-study/mjepa-cifar10
export CIFAR10_ROOT=/mnt/data/cifar10 OMP_NUM_THREADS=3 TORCHDYNAMO_DISABLE=0 PYTHONPATH=$PWD:$PWD/research/diagnostics/deploy-v1:$PWD/research/diagnostics/j-label-free-exits-v1
d=/mnt/data/token-depth-v2
check_limit() {
 test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=power.limit --format=csv,noheader,nounits)" = "250.00"
}
if [ "$1" = evaluation ]; then
 export CUDA_VISIBLE_DEVICES=1
 for i in {0..10}; do
  check_limit
  if [ ! -s "$d/group-$i/summary.json" ]; then
   echo "group $i $(date -u)"
   .venv/bin/python "$d/evaluate.py" J "$i" >"$d/eval-$i.log" 2>&1
  fi
 done
else
 export CUDA_VISIBLE_DEVICES=2
 check_limit
 .venv/bin/python "$d/timing.py" J
fi
date -u
