#!/bin/bash
# run_hard2.sh - harder task, second run (after run_hard.sh). Validation and practice maps only.
#   A. tune the simulator search for this task, so our comparison stays fair
#   B. two more training seeds of each model, and one pure JEPA
#   C. the same models on the 60 real practice landscapes (they only ever saw made-up land)
# Usage (from the robust folder, with the .venv active):   bash run_hard2.sh
# If it stops for any reason, run the same command again: finished parts are skipped.
set -eo pipefail
cd "$(dirname "$0")"
export FB_TASK=hard
D=../data_hard R=runs_hard O=results_hard2
HOURS2=${HOURS2:-1.25} PLANS=${PLANS:-60} SLOW=${SLOW:-1}
S() { python -c "print($1 * $SLOW)"; }
[ -f $R/direct_s0/finished ] || { echo "STOP: run_hard.sh has to finish first."; exit 1; }
mkdir -p $O
race() {   # race <seconds> <fires> <quick> <pop> <keep>
  local n=f$2_q$3_p$4_k$5_$1s
  python evaluate.py --n $PLANS --methods race --seconds $(S $1) --fires $2 --quick $3 --pop $4 --keep $5 --name _$n --out $O/val_race_$n.csv
}
echo "=== 1/4 tune the simulator search ==="
for t in 1 5; do
  race $t 128 16 64 8; race $t 64 16 64 8; race $t 64 8 64 8; race $t 128 8 64 8; race $t 128 16 32 4; race $t 128 16 128 16
done
race 60 128 16 64 8; race 60 256 32 64 8
echo "=== 2/4 train seeds 1 and 2, and one pure JEPA ==="
for s in 0 1 2; do for m in jepaval pixel direct jepa; do
  [ $m = jepa ] && [ $s != 0 ] && continue
  out=$R/${m}_s$s extra=""; [ $m = jepaval ] && extra="--read-through"
  [ -f $out/finished ] || { python train.py --data $D --model ${m%val} $extra --out $out --seed $s --split train+planned --max-hours $HOURS2; touch $out/finished; }
done; done
echo "=== 3/4 plan for $PLANS validation landscapes ==="
for s in 0 1 2; do for m in jepaval pixel direct jepa; do
  [ $m = jepa ] && [ $s != 0 ] && continue
  for t in 1 5; do python evaluate.py --n $PLANS --methods model --seconds $(S $t) --model $R/${m}_s$s/best.pt --name _${m}_${t}s_s$s --out $O/val_${m}_${t}_$s.csv; done
  python evaluate.py --real --n $PLANS --methods model --seconds $(S 1) --model $R/${m}_s$s/best.pt --name _${m}_1s_s$s --out $O/real_${m}_$s.csv
done; done
echo "=== 4/4 simulator search and rules on $PLANS real landscapes ==="
python evaluate.py --real --n $PLANS --methods random,grid_2x2,grid_wide,grid_3x1,four_lines --out $O/real_rules.csv
for t in 1 5 60; do
  python evaluate.py --real --n $PLANS --methods race --seconds $(S $t) --fires 128 --name _${t}s --out $O/real_race_$t.csv
done
{ echo "--- HARDER TASK 2, made-up landscapes, tested against the JEPA with 1 second ---"
  python summary.py $O/val_*.csv --vs model_jepaval_1s
  echo "--- HARDER TASK 2, real landscapes, tested against the JEPA with 1 second ---"
  python summary.py $O/real_*.csv --vs model_jepaval_1s
  echo "each seed:"
  python - <<'P'
import glob, pandas as pd
d = pd.concat([pd.read_csv(f).assign(where=f.split("/")[1][:4].strip("_")) for f in glob.glob("results_hard2/*_[012].csv") if "race" not in f])
print(d.pivot_table(index="method", columns="where", values="reduction_pct").round(1).to_string())
P
} | tee $O/summary.txt
echo "=== DONE. Paste everything from the first '--- HARDER TASK 2' down to Claude. ==="
