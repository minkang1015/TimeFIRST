#!/usr/bin/env bash
# Several GPUs share one job list (work stealing).
#
#   bash run_queue.sh <jobs_file> <gpu>
#
# Datasets take anywhere from 3.6 hours to 25 minutes, so pre-assigning them to GPUs leaves one GPU
# running hours longer than the rest. Instead, keep a single list and let whichever GPU finishes first
# grab the next line. flock prevents one line from being taken twice.
#
# Job line format:  <ds> <treatment> <seed>
# Batch values come only from core/hparams.py — they are not set here.
set -u
JOBS=$1; GPU=$2
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOCK="$JOBS.lock"; DONE="$JOBS.taken"
touch "$LOCK" "$DONE"

while :; do
  # take the first line nobody has taken yet (record it in taken the moment it is taken)
  JOB=$(flock "$LOCK" bash -c "
    grep -vxF -f '$DONE' '$JOBS' 2>/dev/null | grep -v '^#' | grep -v '^\$' | head -1 |
    tee -a '$DONE'")
  [ -z "$JOB" ] && break

  set -- $JOB; DS=$1; TR=$2; SD=$3
  EXTRA=""; [ "$TR" = "useg" ] && EXTRA="--nmode gn"
  echo "=== [gpu$GPU] $DS $TR seed=$SD start $(date +%H:%M:%S) ==="
  CUDA_VISIBLE_DEVICES=$GPU venv/bin/python adapter.py generate \
      --ds "$DS" --treatment "$TR" --seed "$SD" --tag "_s$SD" $EXTRA
  echo "=== [gpu$GPU] $DS $TR seed=$SD end rc=$? $(date +%H:%M:%S) ==="
done
echo "=== [gpu$GPU] no jobs left — exiting $(date +%H:%M:%S) ==="
