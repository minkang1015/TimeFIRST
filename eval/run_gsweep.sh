#!/bin/bash
# g-axis sweep (§5.5) — swap the skeleton to substitute a time-placement formulation
# (lgcp/poisson/ipp/renewal) into tabularargn (a, useg matched) and reldiff (b, aprime, SKIP_TRAIN).
# N=real (matched) fixed; sweep only "how time is placed". Zero retraining.
#
# Output: data/{ds}/generating/child_skel-{g}_{model}.csv  (scored by eval/gsweep.py)
# Contract: both f default to nmode=matched, so they read skeleton_useg.csv and write child_skel_{model}.csv.
#       → for each g, copy (swap) skeleton_g-{g}.csv over skeleton_useg.csv, then rename the output to child_skel-{g}_.
# Preservation: back up and restore (trap) the canonical skeleton_useg.csv and reldiff's child_skel_reldiff.csv (shared with the main-table skel).
#
#   bash eval/run_gsweep.sh              # 4 datasets, distributed over GPU 0/1/3
#   then:  python3 eval/gsweep.py --models tabularargn reldiff
set -u
NEW="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED=7
GMETH="lgcp poisson ipp renewal"        # occupancy/copula excluded due to domain-of-definition issues (matches gsweep.py)
cd "$NEW"

one_ds() {   # $1=ds  $2=gpu
  local ds=$1 GPU=$2
  local G="$NEW/data/$ds/generating"
  local TA="$NEW/baselines/tabularargn" RD="$NEW/baselines/reldiff"
  (
    set -u
    # back up the canonical skeleton + reldiff shared output, restore on exit (success or failure).
    trap 'cp "$G/skeleton_useg.csv.gsbak" "$G/skeleton_useg.csv" 2>/dev/null || true;
          [ -f "$G/child_skel_reldiff.csv.gsbak" ] && cp "$G/child_skel_reldiff.csv.gsbak" "$G/child_skel_reldiff.csv";
          rm -f "$G/skeleton_useg.csv.gsbak" "$G/child_skel_reldiff.csv.gsbak"' EXIT

    # 0) generate swept skeletons (skeleton_g-{lgcp,poisson,ipp,renewal,...}.csv)
    python3 g/sweep_t.py "$ds" --g all > "$TA/logs_gsweep_${ds}_gen.log" 2>&1
    cp "$G/skeleton_useg.csv" "$G/skeleton_useg.csv.gsbak"
    [ -f "$G/child_skel_reldiff.csv" ] && cp "$G/child_skel_reldiff.csv" "$G/child_skel_reldiff.csv.gsbak"

    for g in $GMETH; do
      [ -f "$G/skeleton_g-$g.csv" ] || { echo "[gsweep:$ds] skeleton_g-$g missing — skipping"; continue; }
      cp "$G/skeleton_g-$g.csv" "$G/skeleton_useg.csv"          # swap skeleton
      # (a) tabularargn — useg matched
      if ( cd "$TA" && CUDA_VISIBLE_DEVICES=$GPU venv/bin/python adapter.py generate \
             --treatment useg --ds "$ds" --seed $SEED --device cuda:0 ) > "$TA/logs_gsweep_${ds}_$g.log" 2>&1; then
        mv "$G/child_skel_tabularargn.csv" "$G/child_skel-${g}_tabularargn.csv"
      else echo "[gsweep:$ds] $g tabularargn failed (log $TA/logs_gsweep_${ds}_$g.log)"; fi
      # (b) reldiff — aprime matched, sample only without retraining
      if ( cd "$RD" && RELDIFF_SKIP_TRAIN=1 CUDA_VISIBLE_DEVICES=$GPU venv/bin/python stx_treatment.py \
             --treatment aprime --ds "$ds" --seed $SEED ) > "$RD/logs_gsweep_${ds}_$g.log" 2>&1; then
        mv "$G/child_skel_reldiff.csv" "$G/child_skel-${g}_reldiff.csv"
      else echo "[gsweep:$ds] $g reldiff failed (log $RD/logs_gsweep_${ds}_$g.log)"; fi
      echo "[gsweep:$ds] $g done"
    done
    echo "[gsweep:$ds] all done"
  )
}

# distribute 4 datasets over GPU 0/1/3 (GPU2 forbidden). 3 in parallel + 1.
one_ds berka 0 &
one_ds coupon 1 &
one_ds online_retail 3 &
wait
one_ds sparkov 0
echo "=== g-sweep outputs done → python3 eval/gsweep.py --models tabularargn reldiff ==="
