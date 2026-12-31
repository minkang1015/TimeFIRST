#!/bin/bash
# oracle-T(RTF, berka) + multi-seed 𝒞_E: {tabularargn, rtf} × {berka, online_retail} × {sreal, useg} × seed {1,2,3}
# Canonical (seed 9) outputs and skeleton_useg.csv are backed up, then restored on exit.
# GPU assignment: rtf=2, tabularargn=3 (GPU 1 forbidden — memory/gpu1-forbidden.md)
set -e
NEW="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd $NEW
GB=data/berka/generating

restore_all() {
  cp $GB/skeleton_useg.csv.msbak $GB/skeleton_useg.csv 2>/dev/null || true
  for ds in berka online_retail; do
    gd=data/$ds/generating
    for m in tabularargn rtf; do for arm in sreal useg; do
      [ -f $gd/child_${arm}_${m}.csv.msbak ] && cp $gd/child_${arm}_${m}.csv.msbak $gd/child_${arm}_${m}.csv
      [ -f $gd/counts_${arm}_${m}.csv.msbak ] && cp $gd/counts_${arm}_${m}.csv.msbak $gd/counts_${arm}_${m}.csv
    done; done
  done
  return 0
}
trap restore_all EXIT

# ---- backup ----
cp $GB/skeleton_useg.csv $GB/skeleton_useg.csv.msbak
for ds in berka online_retail; do
  gd=data/$ds/generating
  for m in tabularargn rtf; do for arm in sreal useg; do
    cp $gd/child_${arm}_${m}.csv $gd/child_${arm}_${m}.csv.msbak
    cp $gd/counts_${arm}_${m}.csv $gd/counts_${arm}_${m}.csv.msbak
  done; done
done

# ---- 1) RTF oracle-T (berka): inject real-timestamp skeleton, sampling only ----
echo "[1/2] RTF oracle-T (berka)"
cp $GB/skeleton_g-oracle.csv $GB/skeleton_useg.csv
CUDA_VISIBLE_DEVICES=2 python3 main.py generate --method rtf --ds berka --treatment useg \
  > baselines/rtf/logs_oracle_berka.log 2>&1
mv $GB/child_useg_rtf.csv $GB/child_useg-oracle_rtf.csv
mv $GB/counts_useg_rtf.csv $GB/counts_useg-oracle_rtf.csv
cp $GB/skeleton_useg.csv.msbak $GB/skeleton_useg.csv   # restore canonical skeleton

# ---- 2) multi-seed (parallel per method, separate GPUs) ----
echo "[2/2] multi-seed"
run_ms() {  # $1=method $2=gpu
  local m=$1 gpu=$2
  for seed in 1 2 3; do
    for ds in berka online_retail; do
      local gd=data/$ds/generating
      for arm in sreal useg; do
        echo "  $m ds=$ds arm=$arm seed=$seed"
        CUDA_VISIBLE_DEVICES=$gpu python3 main.py generate --method $m --ds $ds --treatment $arm --seed $seed \
          > baselines/$m/logs_ms_${ds}_${arm}_s${seed}.log 2>&1
        mv $gd/child_${arm}_${m}.csv $gd/child_${arm}-s${seed}_${m}.csv
        mv $gd/counts_${arm}_${m}.csv $gd/counts_${arm}-s${seed}_${m}.csv
      done
    done
  done
}
run_ms rtf 2 &
P1=$!
run_ms tabularargn 3 &
P2=$!
wait $P1
wait $P2
echo "ALL DONE"
