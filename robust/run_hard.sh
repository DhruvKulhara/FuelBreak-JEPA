#!/bin/bash
# run_hard.sh - the HARDER task: 16 breaks instead of 8, 4-hour fires instead of 2-hour ones.
# Same steps as run_first.sh + run_second.sh, one seed, scored on validation landscapes.
# Everything goes in its own folders (data_hard, runs_hard, results_hard); nothing old is touched.
# Usage (from the robust folder, with the .venv active):   bash run_hard.sh
# If it stops for any reason, run the same command again: finished parts are skipped.
set -eo pipefail
cd "$(dirname "$0")"
export FB_TASK=hard
CPUS=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 ))
D=../data_hard R=runs_hard O=results_hard
TRAIN=${TRAIN:-16000} VAL=${VAL:-300} PLANNED=${PLANNED:-5000} HOURS=${HOURS:-1.0} HOURS2=${HOURS2:-1.25} PLANS=${PLANS:-60} SLOW=${SLOW:-1}
S() { python -c "print($1 * $SLOW)"; }
mkdir -p $R $O
train() {   # train <model> <folder> <more options...>
  local m=$1 out=$R/$2; shift 2
  local extra=""; [ $m = jepaval ] && extra="--read-through"
  [ -f $out/finished ] || { python train.py --data $D --model ${m%val} $extra --out $out "$@"; touch $out/finished; }
}
echo "=== 1/5 make the data ($CPUS workers) ==="
[ -f $R/checked ] || { python check_world.py --n 4 --workers 4 | tee $R/check.txt
  grep -q ": 0 cells differ" $R/check.txt || { echo "STOP: fires differ from SimFire. Tell Claude."; exit 1; }
  touch $R/checked; }
python make_data.py --out $D --split val --n $VAL --workers $CPUS
python make_data.py --out $D --split train --n $TRAIN --workers $CPUS
echo "=== 2/5 first training: JEPA and pixel ==="
for m in jepaval pixel; do train $m ${m}_first --max-hours $HOURS; done
echo "=== 3/5 burn the layouts those two models like ==="
python add_planned.py --data $D --model $R/jepaval_first/best.pt,$R/pixel_first/best.pt --n $PLANNED --workers $CPUS --out planned
echo "=== 4/5 second training: JEPA, pixel and direct ==="
for m in jepaval pixel direct; do train $m ${m}_s0 --split train+planned --max-hours $HOURS2; done
echo "=== 5/5 plan for $PLANS validation landscapes ==="
python evaluate.py --n $PLANS --methods random,grid_2x2,grid_wide,grid_3x1,four_lines --out $O/rules.csv
for t in 1 5; do for m in jepaval pixel direct; do
  python evaluate.py --n $PLANS --methods model --seconds $(S $t) --model $R/${m}_s0/best.pt --name _${m}_${t}s --out $O/${m}_$t.csv
done; done
for t in 1 5 20 60; do
  python evaluate.py --n $PLANS --methods race --seconds $(S $t) --fires 128 --quick 16 --name _${t}s --out $O/race_$t.csv
done
{ echo "--- HARDER TASK, tested against the JEPA with 1 second ---"
  python summary.py $O/*.csv --vs model_jepaval_1s
  for m in jepaval pixel direct; do echo "$m: $(tail -1 $R/${m}_s0/log.csv)"; done
} | tee $O/summary.txt
echo "=== DONE. Paste everything from '--- HARDER TASK' down to Claude. ==="
