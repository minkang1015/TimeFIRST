#!/bin/bash
# 𝒞_R multi-seed: 5 models × {berka, online_retail} × seed {1,2,3} — retrain+sample per seed.
# Output tag: child_aprime-s{seed}_{method}.csv  (same -s{seed} convention as the 𝒞_E batch)
# Canonical CSVs and canonical checkpoints (retraining overwrites the canonical path for clavaddpm/rgcld/rctgan) are backed up then restored.
# reldiff separates run-id and output names via RELDIFF_TAG (no training-seed wiring → treated as repeated independent retrains),
# and rdbdiff uses a per-seed workspace, so it needs no checkpoint backup.
# GPU: reldiff=0, rdbdiff=2, {clavaddpm,rgcld,rctgan}=3 (GPU 1 forbidden — memory/gpu1-forbidden.md)
set -e
NEW="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd $NEW
DSS="berka online_retail"

backup() {
  for ds in $DSS; do
    gd=data/$ds/generating
    for m in clavaddpm rgcld rdbdiff rctgan; do
      for f in child_aprime_${m}.csv counts_aprime_${m}.csv; do
        [ -f $gd/$f ] && cp $gd/$f $gd/$f.crbak
      done
    done
    cp baselines/clavaddpm/work/$ds/workspace/${ds}_clava/models/account_trans_aprime_ckpt.pkl{,.crbak}
    rm -rf baselines/rgcld/repo/ckpt/$ds/trans/mlp_aprime.crbak
    cp -r baselines/rgcld/repo/ckpt/$ds/trans/mlp_aprime baselines/rgcld/repo/ckpt/$ds/trans/mlp_aprime.crbak
    cp models/$ds/rctgan/model_cr.pkl{,.crbak}
  done
}
restore() {
  cd $NEW
  for ds in $DSS; do
    gd=data/$ds/generating
    for m in clavaddpm rgcld rdbdiff rctgan; do
      for f in child_aprime_${m}.csv counts_aprime_${m}.csv; do
        [ -f $gd/$f.crbak ] && cp $gd/$f.crbak $gd/$f
      done
    done
    ck=baselines/clavaddpm/work/$ds/workspace/${ds}_clava/models/account_trans_aprime_ckpt.pkl
    [ -f $ck.crbak ] && cp $ck.crbak $ck
    if [ -d baselines/rgcld/repo/ckpt/$ds/trans/mlp_aprime.crbak ]; then
      rm -rf baselines/rgcld/repo/ckpt/$ds/trans/mlp_aprime
      cp -r baselines/rgcld/repo/ckpt/$ds/trans/mlp_aprime.crbak baselines/rgcld/repo/ckpt/$ds/trans/mlp_aprime
    fi
    [ -f models/$ds/rctgan/model_cr.pkl.crbak ] && cp models/$ds/rctgan/model_cr.pkl.crbak models/$ds/rctgan/model_cr.pkl
  done
  return 0
}
trap restore EXIT
backup

tagmv() { # $1=ds $2=method $3=seed
  local gd=$NEW/data/$1/generating
  mv $gd/child_aprime_$2.csv $gd/child_aprime-s$3_$2.csv
  mv $gd/counts_aprime_$2.csv $gd/counts_aprime-s$3_$2.csv
}

lane_reldiff() {
  cd $NEW/baselines/reldiff
  for seed in 1 2 3; do for ds in $DSS; do
    echo "[reldiff] ds=$ds s=$seed $(date +%H:%M)"
    RELDIFF_TAG=_s$seed CUDA_VISIBLE_DEVICES=0 venv/bin/python stx_treatment.py --ds $ds --treatment aprime \
      > logs_mscr_${ds}_s${seed}.log 2>&1
    gd=$NEW/data/$ds/generating
    mv $gd/child_aprime_s${seed}_reldiff.csv $gd/child_aprime-s${seed}_reldiff.csv
    mv $gd/counts_aprime_s${seed}_reldiff.csv $gd/counts_aprime-s${seed}_reldiff.csv
  done; done
}

lane_rdbdiff() {
  cd $NEW/baselines/rdbdiff
  for seed in 1 2 3; do for ds in $DSS; do
    echo "[rdbdiff] ds=$ds s=$seed $(date +%H:%M)"
    CUDA_VISIBLE_DEVICES=2 venv/bin/python stx_treatment.py --ds $ds --treatment aprime --seed $seed \
      > logs_mscr_${ds}_s${seed}.log 2>&1
    tagmv $ds rdbdiff $seed
  done; done
}

lane_light() {
  for seed in 1 2 3; do for ds in $DSS; do
    echo "[clavaddpm] ds=$ds s=$seed $(date +%H:%M)"
    (cd $NEW/baselines/clavaddpm \
      && CUDA_VISIBLE_DEVICES=3 venv/bin/python aprime_train.py --ds $ds --seed $seed > logs_mscr_train_${ds}_s${seed}.log 2>&1 \
      && CUDA_VISIBLE_DEVICES=3 venv/bin/python stx_treatment.py --ds $ds --treatment aprime --seed $seed > logs_mscr_${ds}_s${seed}.log 2>&1)
    tagmv $ds clavaddpm $seed
    echo "[rgcld] ds=$ds s=$seed $(date +%H:%M)"
    (cd $NEW/baselines/rgcld \
      && CUDA_VISIBLE_DEVICES=3 venv/bin/python aprime_train.py --ds $ds --seed $seed > logs_mscr_train_${ds}_s${seed}.log 2>&1 \
      && CUDA_VISIBLE_DEVICES=3 venv/bin/python stx_treatment.py --ds $ds --treatment aprime --seed $seed > logs_mscr_${ds}_s${seed}.log 2>&1)
    tagmv $ds rgcld $seed
    echo "[rctgan] ds=$ds s=$seed $(date +%H:%M)"
    (cd $NEW/baselines/rctgan \
      && CUDA_VISIBLE_DEVICES=3 venv/bin/python stx_treatment.py --ds $ds --treatment aprime --seed $seed > logs_mscr_${ds}_s${seed}.log 2>&1)
    tagmv $ds rctgan $seed
  done; done
}

FAIL=0
lane_reldiff & PA=$!
lane_rdbdiff & PB=$!
lane_light   & PC=$!
wait $PA || FAIL=1
wait $PB || FAIL=1
wait $PC || FAIL=1
if [ $FAIL -ne 0 ]; then echo "FAILED (some lanes failed — check logs)"; exit 1; fi
echo "ALL DONE (CR multi-seed)"
