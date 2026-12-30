#!/bin/bash
# run_third.sh - run 3, after run_second.sh. Still on VALIDATION landscapes only.
#   A. two more training seeds of every model, so a result can't be one lucky run
#   B. small-data test: how good is each model with only 500 or 2,000 training landscapes?
# Usage (from the robust folder, with the .venv active):   bash run_third.sh
# If it stops for any reason, run the same command again: finished parts are skipped.
set -eo pipefail
cd "$(dirname "$0")"
HOURS=${HOURS:-1.5} PLANS=${PLANS:-60} SMALL=${SMALL:-"500 2000"} STEPS=${STEPS:-20000}   # sizes (smaller for a test)
[ -f runs/direct_r2_s0/finished ] || { echo "STOP: run_second.sh has to finish first."; exit 1; }

train() {   # train <model> <folder> <more options...>
  local m=$1 out=$2; shift 2
  local extra=""; [ $m = jepaval ] && extra="--read-through"
  [ -f $out/finished ] || { python train.py --model ${m%val} $extra --out $out --max-hours $HOURS "$@"; touch $out/finished; }
}
echo "=== 1/3 seeds 1 and 2 of all 4 models ==="
for s in 1 2; do for m in jepaval pixel direct jepa; do
  train $m runs/${m}_r2_s$s --split train+planned --seed $s
done; done
echo "=== 2/3 small-data training ($SMALL landscapes, random and rule-like layouts only) ==="
for n in $SMALL; do for m in jepaval pixel direct; do
  train $m runs/${m}_n${n}_s0 --split train --limit $n --seed 0 --steps $STEPS
done; done
echo "=== 3/3 plan for $PLANS validation landscapes, 1 second per plan ==="
for m in jepaval pixel direct jepa; do for s in 0 1 2; do
  python evaluate.py --n $PLANS --methods model --seconds 1 --model runs/${m}_r2_s$s/best.pt --name _${m}_s$s --out results/third_${m}_$s.csv
done; done
for n in $SMALL; do for m in jepaval pixel direct; do
  python evaluate.py --n $PLANS --methods model --seconds 1 --model runs/${m}_n${n}_s0/best.pt --name _${m}_n${n} --out results/third_${m}_n$n.csv
done; done
{ echo "--- RUN 3, 1 second per plan (simulator: 5 seconds), tested against the pixel model ---"
  python summary.py results/third_*.csv results/first_base.csv --vs model_pixel
  python - <<'P'
import glob, pandas as pd
d = pd.concat([pd.read_csv(f).assign(run=f[-5]) for m in ("jepaval", "pixel", "direct", "jepa") for f in glob.glob(f"results/third_{m}_[012].csv")])
print("each seed:"); print(d.groupby("method")["reduction_pct"].mean().round(1).to_string())
P
} | tee results/third_summary.txt
echo "=== DONE. Paste everything from '--- RUN 3' down to Claude. ==="
