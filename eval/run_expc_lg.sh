#!/bin/bash
SCR="${TMPDIR:-/tmp}/lg"
NEW="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd $NEW/eval/unified/seq2synth
declare -A NUM=( [berka]="log_amount log_balance" [coupon]="log_page log_cumpage" [online_retail]="log_amount log_cumamt" [sparkov]="log_amount log_cumamt" )
declare -A CAT=( [berka]="cat_code" [coupon]="cat_code" [online_retail]="" [sparkov]="cat_code" )
declare -A OP=( [tabularargn]=useg [rtf]=useg [clavaddpm]=aprime [rgcld]=aprime [rdbdiff]=aprime [reldiff]=aprime [rctgan]=aprime )
for ds in berka coupon online_retail sparkov; do
  for m in tabularargn rtf clavaddpm rgcld rdbdiff reldiff rctgan; do
    for arm in sreal ${OP[$m]}; do
      f=$NEW/data/$ds/generating/child_${arm}_${m}.csv
      out=$SCR/expc_${ds}_${arm}_${m}.json
      [ -f "$f" ] || continue
      [ -f "$out" ] && continue
      ../venv/bin/python seq2synth/metrics/longitudinal/longitudinal_metrics.py \
        --real $SCR/real_${ds}.csv --synth $f --key_col entity --time_col t_offset \
        --num_cols ${NUM[$ds]} $( [ -n "${CAT[$ds]}" ] && echo --cat_cols ${CAT[$ds]} ) \
        --output $out > /dev/null 2>&1
    done
  done
  echo "lg done $ds $(date +%H:%M)"
done
echo "EXPC LG DONE $(date +%H:%M)"
