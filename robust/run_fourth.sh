#!/bin/bash
# run_fourth.sh - run 4, after run_third.sh. The last run on VALIDATION landscapes.
#   A. tune a tougher simulator search (`race`), so our comparison is as fair as we can make it
#   B. give three versions with many fires 2 minutes per plan
#   C. does more planning time make the pure JEPA worse? (all 3 seeds, 5 seconds)
# Usage (from the robust folder, with the .venv active):   bash run_fourth.sh
# If it stops for any reason, run the same command again: finished parts are skipped.
set -eo pipefail
cd "$(dirname "$0")"
PLANS=${PLANS:-60} SLOW=${SLOW:-1}
S() { python -c "print($1 * $SLOW)"; }
[ -f runs/jepa_r2_s2/finished ] || { echo "STOP: run_third.sh has to finish first."; exit 1; }

race() {   # race <seconds> <fires> <quick> <pop> <keep>
  local n=f$2_q$3_p$4_k$5_$1s
  python evaluate.py --n $PLANS --methods race --seconds $(S $1) --fires $2 --quick $3 --pop $4 --keep $5 --name _$n --out results/fourth_race_$n.csv
}
echo "=== 1/3 tune the tougher simulator search, 1 and 5 seconds ==="
for t in 1 5; do
  python evaluate.py --n $PLANS --methods sim --seconds $(S $t) --name _old_${t}s --out results/fourth_old_$t.csv
  race $t 64 16 64 8;  race $t 64 8 64 4;  race $t 64 16 32 4
  race $t 128 16 64 8; race $t 128 32 64 8; race $t 256 32 64 8
done
echo "=== 2/3 pure JEPA with 5 seconds, 3 seeds ==="
for s in 0 1 2; do
  python evaluate.py --n $PLANS --methods model --seconds $(S 5) --model runs/jepa_r2_s$s/best.pt --name _jepa_5s_s$s --out results/fourth_jepa_$s.csv
done
echo "=== 3/3 two minutes per plan (the slow part) ==="
race 120 256 32 64 8; race 120 256 64 64 8; race 120 128 16 64 8
{ echo "--- RUN 4, tested against the JEPA (jepaval) with 1 second ---"
  python summary.py results/fourth_*.csv results/third_jepaval_[012].csv results/third_pixel_[012].csv results/third_jepa_[012].csv --vs model_jepaval
} | tee results/fourth_summary.txt
echo "=== DONE. Paste everything from '--- RUN 4' down to Claude. ==="
