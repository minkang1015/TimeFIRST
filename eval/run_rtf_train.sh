#!/bin/bash
# RTF main training — on the new unified contract (min(500, eligible) · native time resolution · natural N).
# Length filter: disabled for three datasets (keep all), only coupon at 12000 (~93.5% kept) — value confirmed in trials.
# Checkpointing fits up to 12.7k sequences into 24GB.
set -u
NEW="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd $NEW/baselines/rtf
run() {
  echo "[$2] start $(date +%H:%M:%S) GPU $1 omax=$3"
  RTF_OMAX=$3 RTF_BS=1 RTF_CKPT=1 CUDA_VISIBLE_DEVICES=$1 \
    venv/bin/python adapter.py train --ds "$2" --epochs 50 > "logs_train_$2.log" 2>&1
  echo "[$2] end $(date +%H:%M:%S) exit=$?"
}
case "${1:-}" in
  a) run 0 online_retail none ;;
  b) run 1 sparkov none ;;
  c) run 2 coupon 12000 ;;
  d) run 3 berka none ;;
esac
