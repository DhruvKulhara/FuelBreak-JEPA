#!/bin/bash
# run_real.sh - the same trained models on 60 REAL landscapes (12 US regions, see make_real.py).
# The models have only ever seen made-up land, so this asks: does what they learned carry over?
# These 60 are PRACTICE landscapes: we may retrain because of them, so it runs before run_final.sh.
# Usage:   bash run_real.sh
# If it stops for any reason, run the same command again: finished parts are skipped.
set -eo pipefail
cd "$(dirname "$0")"
[ -f race_settings.txt ] || { echo "STOP: the tougher simulator search isn't settled yet. Send Claude the run 4 results first."; exit 1; }
source race_settings.txt       # SHORT and LONG: settings of the tougher simulator search
N=${N:-60} SLOW=${SLOW:-1}
S() { python -c "print($1 * $SLOW)"; }
go() { local out=$1; shift; python evaluate.py --real --n $N --out results/real_$out.csv "$@"; }
go rules --methods random,cross,two_lines,grid_2x1
for m in jepaval pixel direct jepa; do for s in 0 1 2; do
  go ${m}_$s --methods model --seconds $(S 1) --model runs/${m}_r2_s$s/best.pt --name _${m}_1s_s$s
done; done
go race_1 --methods race --seconds $(S 1) $SHORT --name _1s
go race_5 --methods race --seconds $(S 5) $SHORT --name _5s
go race_120 --methods race --seconds $(S 120) $LONG --name _120s
{ for v in model_jepaval_1s race_120s; do echo "--- REAL LANDSCAPES, tested against $v ---"; python summary.py results/real_*.csv --vs $v; done
  echo "each region:"
  python - <<'P'
import glob, numpy as np, pandas as pd
d = pd.concat(map(pd.read_csv, glob.glob("results/real_*.csv")))
d["method"] = d.method.str.replace(r"_s\d$", "", regex=True)
d["region"] = np.load("real_maps.npz")["region"][d.landscape - 3_000_000]
keep = ["cross", "race_1s", "race_120s", "model_jepaval_1s", "model_pixel_1s"]
print(d.pivot_table(index="region", columns="method", values="reduction_pct")[keep].round(1).to_string())
P
} | tee results/real_summary.txt
echo "=== DONE. Paste everything from the first '--- REAL LANDSCAPES' down to Claude. ==="
