#!/bin/bash
# RTF generation — one dataset per GPU, run independently. Feed in each as its training finishes.
#   sreal            → child_native_rtf.csv     (self-N, §5.2 left)
#   useg --nmode gn  → child_useg-ngn_rtf.csv   (g-N,    §5.2 right)
#   useg (matched)   → child_useg_rtf.csv       (real-N + skeleton, §5.3 right)
set -u
NEW="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd $NEW/baselines/rtf
GPU=$1; DS=$2
for spec in "sreal:" "useg:--nmode gn" "useg:"; do
  tr=${spec%%:*}; extra=${spec#*:}
  echo "[$DS/$tr $extra] start $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$GPU venv/bin/python adapter.py generate --ds "$DS" \
    --treatment "$tr" $extra >> "logs_gen_$DS.log" 2>&1
  echo "[$DS/$tr $extra] end $(date +%H:%M:%S) exit=$?"
done
