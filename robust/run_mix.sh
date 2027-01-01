#!/bin/bash
# run_mix.sh - harder task, trained on made-up AND real landscapes (after run_hard2.sh).
#   1. download real training maps (60 random places in the western US, away from all test places)
#   2. burn random/rule-like layouts on 5,800 of them, and layouts our models like on 3,000
#   3. train 3 seeds of JEPA, pixel and direct on everything; they now see all 13 real fuel types
#   4. plan for the 60 real PRACTICE landscapes and the 60 made-up validation landscapes
# Usage (from the robust folder, with the .venv active):   bash run_mix.sh
# If it stops for any reason, run the same command again: finished parts are skipped.
set -eo pipefail
cd "$(dirname "$0")"
export FB_TASK=hard
CPUS=$(( $(nproc) > 4 ? $(nproc) - 2 : 2 ))
D=../data_hard R=runs_hard O=results_mix
REAL=${REAL:-5800} REALVAL=${REALVAL:-200} PLANNED=${PLANNED:-3000} HOURS2=${HOURS2:-1.25} PLANS=${PLANS:-60} SLOW=${SLOW:-1} PLACES=${PLACES:-60}
S() { python -c "print($1 * $SLOW)"; }
[ -f $R/direct_s2/finished ] || { echo "STOP: run_hard2.sh has to finish first."; exit 1; }
mkdir -p $O
echo "=== 1/4 real training maps ==="
[ -f ../data_real/wind_dir.npy ] || python make_real.py --set train --places $PLACES
echo "=== 2/4 burn layouts on them ($CPUS workers) ==="
python make_data.py --out $D --split real_val --n $REALVAL --workers $CPUS
python make_data.py --out $D --split real --n $REAL --workers $CPUS
python add_planned.py --data $D --split real --model $R/jepaval_s0/best.pt,$R/pixel_s0/best.pt --n $PLANNED --workers $CPUS --out planned_real
echo "=== 3/4 train 3 seeds of 3 models ==="
for s in 0 1 2; do for m in jepaval pixel direct; do
  out=$R/${m}_mix_s$s extra=""; [ $m = jepaval ] && extra="--read-through"
  [ -f $out/finished ] || { python train.py --data $D --model ${m%val} $extra --out $out --seed $s --kinds 14 \
      --split train+planned+real+planned_real --val val+real_val --max-hours $HOURS2; touch $out/finished; }
done; done
echo "=== 4/4 plan for practice landscapes ==="
for s in 0 1 2; do for m in jepaval pixel direct; do
  for t in 1 5; do
    python evaluate.py --real --n $PLANS --methods model --seconds $(S $t) --model $R/${m}_mix_s$s/best.pt --name _${m}_mix_${t}s_s$s --out $O/real_${m}_mix_${t}_$s.csv
    python evaluate.py --real --n $PLANS --methods model --seconds $(S $t) --model $R/${m}_s$s/best.pt --name _${m}_${t}s_s$s --out $O/real_${m}_${t}_$s.csv
  done
  python evaluate.py --n $PLANS --methods model --seconds $(S 5) --model $R/${m}_mix_s$s/best.pt --name _${m}_mix_5s_s$s --out $O/val_${m}_mix_$s.csv
done; done
for t in 1 5; do      # the best short settings from run_hard2.sh; 60 seconds is already done there
  python evaluate.py --real --n $PLANS --methods race --seconds $(S $t) --fires 64 --quick 8 --name _${t}s --out $O/real_race_$t.csv
done
{ echo "--- MIXED TRAINING, real practice landscapes, tested against the mixed JEPA with 5 seconds ---"
  python summary.py $O/real_*.csv results_hard2/real_race_60.csv --vs model_jepaval_mix_5s
  echo "--- MIXED TRAINING, made-up landscapes, tested against the mixed JEPA with 5 seconds ---"
  python summary.py $O/val_*.csv results_hard2/val_jepaval_5_*.csv results_hard2/val_race_f64_q8_p64_k8_5s.csv results_hard2/val_race_f256_q32_p64_k8_60s.csv --vs model_jepaval_mix_5s
  for m in jepaval pixel direct; do echo "$m: $(tail -1 $R/${m}_mix_s0/log.csv)"; done
} | tee $O/summary.txt
echo "=== DONE. Paste everything from the first '--- MIXED TRAINING' down to Claude. ==="
