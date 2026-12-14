#!/bin/bash
# smoke_test.sh - run every piece once on a tiny slice of data (about 5 minutes on a MacBook Air).
# It only checks that the code runs from start to finish; the numbers mean nothing yet.
# Usage (from the fbjepa folder):  bash smoke_test.sh ../data
set -e                                   # stop at the first error
DATA=${1:-../data}
rm -rf runs/smoke_jepa runs/smoke_pixel   # start fresh every time (otherwise training resumes)
python train_jepa.py   --data $DATA --out runs/smoke_jepa  --limit 40 --epochs 2 --batch 16
python train_readout.py --data $DATA --jepa runs/smoke_jepa/best.pt --limit 40 --epochs 3
python train_pixel.py  --data $DATA --out runs/smoke_pixel --limit 40 --epochs 1 --batch 16
python plan_demo.py    --data $DATA --split val --limit 5 --row 0 \
       --jepa runs/smoke_jepa/best.pt --pixel runs/smoke_pixel/best.pt --out smoke_plan.png
echo "Smoke test passed. Open smoke_plan.png to see the planned layouts."
