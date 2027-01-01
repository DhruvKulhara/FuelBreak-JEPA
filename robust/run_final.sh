#!/bin/bash
# run_final.sh - the one-time FINAL TEST on 200 test landscapes no model or person has seen.
# Run it once, after run_third.sh and after copying FINAL_CLAIMS.md into the lab notebook.
# Usage:   bash run_final.sh YES
# If it stops for any reason, run the same command again: finished parts are skipped.
set -eo pipefail
cd "$(dirname "$0")"
[ "$1" = "YES" ] || { echo "First copy FINAL_CLAIMS.md into your lab notebook with today's date. Then: bash run_final.sh YES"; exit 1; }
for m in jepaval pixel direct jepa; do for s in 0 1 2; do
  [ -f runs/${m}_r2_s$s/finished ] || { echo "STOP: run_third.sh has to finish first."; exit 1; }
done; done
[ -f race_settings.txt ] || { echo "STOP: the tougher simulator search isn't settled yet. Send Claude the run 4 results first."; exit 1; }
source race_settings.txt       # SHORT and LONG: settings of the tougher simulator search
N=${N:-200} SLOW=${SLOW:-1}
S() { python -c "print($1 * $SLOW)"; }
python evaluate.py --split test --n $N --methods random,cross,two_lines,grid_2x1 --out results/final_rules.csv
for m in jepaval pixel direct jepa; do for s in 0 1 2; do
  python evaluate.py --split test --n $N --methods model --seconds $(S 1) --model runs/${m}_r2_s$s/best.pt --name _${m}_1s_s$s --out results/final_${m}_$s.csv
done; done
python evaluate.py --split test --n $N --methods race --seconds $(S 1) $SHORT --name _1s --out results/final_race_1.csv
python evaluate.py --split test --n $N --methods race --seconds $(S 5) $SHORT --name _5s --out results/final_race_5.csv
python evaluate.py --split test --n $N --methods race --seconds $(S 120) $LONG --name _120s --out results/final_race_120.csv
{ for v in race_120s race_1s model_pixel_1s model_jepaval_1s; do
    echo "--- FINAL TEST, tested against $v ---"; python summary.py results/final_*.csv --vs $v; done
} | tee results/final_summary.txt
echo "=== DONE. Paste everything from the first '--- FINAL TEST' down to Claude. ==="
