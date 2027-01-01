#!/bin/bash
# run_first.sh - the first full run on the PC: one seed of each model, scored on validation.
# Usage (from the robust folder, with the .venv active):   bash run_first.sh
# If it stops for any reason, run the same command again: finished parts are skipped.
set -eo pipefail
cd "$(dirname "$0")"
N=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 ))              # leave 2 CPU threads free
mkdir -p runs results
TRAIN=${TRAIN:-20000} VAL=${VAL:-400} HOURS=${HOURS:-1.5} PLANS=${PLANS:-60} CHECK=${CHECK:-12}   # sizes (smaller for a test)
echo "=== 1/4 check that our fires match SimFire (a few minutes, prints nothing until done) ==="
[ -f runs/checked ] || { python check_world.py --n $CHECK --workers 4 | tee runs/check.txt
  grep -q ": 0 cells differ" runs/check.txt || { echo "STOP: fires differ from SimFire. Tell Claude."; exit 1; }
  touch runs/checked; }
echo "=== 2/4 make the data ($N workers) ==="
python make_data.py --split val --n $VAL --workers $N
python make_data.py --split train --n $TRAIN --workers $N
echo "=== 3/4 train one seed of 4 models (at most 1.5 hours each) ==="
# jepa = pure JEPA; jepaval = the same JEPA, but burned-area errors also shape its latents
for m in jepa jepaval pixel direct; do
  EXTRA=""; [ $m = jepaval ] && EXTRA="--read-through"
  [ -f runs/${m}_s0/finished ] || { python train.py --model ${m%val} $EXTRA --out runs/${m}_s0 --seed 0 --max-hours $HOURS
                                    touch runs/${m}_s0/finished; }
done
echo "=== 4/4 plan breaks for $PLANS validation landscapes, 5 seconds per plan ==="
python evaluate.py --n $PLANS --methods random,cross,two_lines,grid_2x1,sim --out results/first_base.csv
for m in jepa jepaval pixel direct; do
  python evaluate.py --n $PLANS --methods model,model_check --model runs/${m}_s0/best.pt --name _$m --out results/first_$m.csv
done
python summary.py results/first_*.csv | tee results/first_summary.txt
for m in jepa jepaval pixel direct; do echo "$m: $(tail -1 runs/${m}_s0/log.csv)"; done
echo "=== DONE. Paste everything from '4/4' down to Claude. ==="
