#!/bin/bash
# run_second.sh - overnight run 2, after run_first.sh. Everything is scored on VALIDATION landscapes.
#   A. burn fires for the layouts our own planners like, add them to the data, retrain (DAgger)
#   B. give every planner more or less time, to see how close we are to the ceiling
# Usage (from the robust folder, with the .venv active):   bash run_second.sh
# If it stops for any reason, run the same command again: finished parts are skipped.
set -eo pipefail
cd "$(dirname "$0")"
N=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 ))
PLANNED=${PLANNED:-6000} HOURS=${HOURS:-1.5} PLANS=${PLANS:-60} FEW=${FEW:-30} SLOW=${SLOW:-1}   # sizes (smaller for a test)
MODELS="jepa jepaval pixel direct"
[ -f runs/direct_s0/finished ] || { echo "STOP: run_first.sh has to finish first."; exit 1; }

echo "=== 1/4 burn $PLANNED landscapes of planner-chosen layouts ==="
python add_planned.py --model runs/jepa_s0/best.pt,runs/jepaval_s0/best.pt,runs/pixel_s0/best.pt,runs/direct_s0/best.pt \
  --n $PLANNED --workers $N --out planned

echo "=== 2/4 retrain the 4 models with those fires added (at most $HOURS hours each) ==="
for m in $MODELS; do
  EXTRA=""; [ $m = jepaval ] && EXTRA="--read-through"
  [ -f runs/${m}_r2_s0/finished ] || { python train.py --model ${m%val} $EXTRA --split train+planned \
      --out runs/${m}_r2_s0 --seed 0 --max-hours $HOURS; touch runs/${m}_r2_s0/finished; }
done

echo "=== 3/4 plan with the retrained models, same $PLANS landscapes and 5 seconds as before ==="
for m in $MODELS; do
  python evaluate.py --n $PLANS --methods model,model_check --model runs/${m}_r2_s0/best.pt --name _${m}_r2 --out results/second_$m.csv
done

echo "=== 4/4 less and more planning time, $FEW landscapes ==="
for t in 1 5 20 60; do
  S=$(python -c "print($t * $SLOW)")
  python evaluate.py --n $FEW --methods sim --seconds $S --name _${t}s --out results/time_sim_$t.csv
done
python evaluate.py --n $FEW --methods sim --fires 256 --seconds $(python -c "print(120 * $SLOW)") --name _120s_256fires --out results/time_sim_long.csv
for m in jepaval pixel; do for t in 1 20; do
  S=$(python -c "print($t * $SLOW)")
  python evaluate.py --n $FEW --methods model --seconds $S --model runs/${m}_r2_s0/best.pt --name _${m}_r2_${t}s --out results/time_${m}_$t.csv
done; done

{ echo "--- RUN 1 AND RUN 2, tested against the pixel model of run 2 ---"
  python summary.py results/first_*.csv results/second_*.csv --vs model_pixel_r2
  echo "--- PLANNING TIME, tested against the 5-second simulator ---"
  python summary.py results/time_*.csv --vs sim_5s
  for m in $MODELS; do echo "$m: $(tail -1 runs/${m}_r2_s0/log.csv)"; done
} | tee results/second_summary.txt
echo "=== DONE. Paste everything from '--- RUN 1' down to Claude. ==="
