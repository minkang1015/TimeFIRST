#!/usr/bin/env bash
# RTF seed filling — one GPU handles one dataset, working through its queue in order (GPUs are independent).
#
#   bash run_seeds.sh <ds> <gpu> "<treatment:seed> ..."
#   e.g.: bash run_seeds.sh berka 1 "useg:2 useg:3 sreal:1 sreal:3"
#
# treatment useg uses --nmode gn (the skeleton also provides N = §5.2 skeleton),
# sreal is published as-is (§5.2 published). Output goes to --tag _s{seed}, separately per seed.
#
# Batch size is not set here — it comes only from the fixed table in core/hparams.py. To keep the value
# from varying per seed, the adapter's --gen-batch and RTF_USEG_CHUNK were removed entirely.
set -u
DS=$1; GPU=$2; QUEUE=$3
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for item in $QUEUE; do
  TR=${item%%:*}; SD=${item##*:}
  EXTRA=""; [ "$TR" = "useg" ] && EXTRA="--nmode gn"
  echo "=== [$DS gpu$GPU] $TR seed=$SD start $(date +%H:%M:%S) ==="
  CUDA_VISIBLE_DEVICES=$GPU venv/bin/python adapter.py generate \
      --ds "$DS" --treatment "$TR" --seed "$SD" --tag "_s$SD" $EXTRA
  echo "=== [$DS gpu$GPU] $TR seed=$SD end rc=$? $(date +%H:%M:%S) ==="
done
echo "=== [$DS gpu$GPU] queue complete $(date +%H:%M:%S) ==="
