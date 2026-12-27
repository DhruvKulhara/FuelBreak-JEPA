"""make_demo_data.py - pack a few test landscapes into one small file for the demo (demo_app.py).

The demo runs on the Mac, which doesn't have the big data/ folder. The demo only
needs what the planner needs: the ground height, wind, moisture and the minute-0 fire map.
We take the FIRST 12 test landscapes, in order. We did not pick ones that look good,
and none of them were ever used for training.
Usage:
    python make_demo_data.py --data ../data        (writes demo_data.npz, about 200 KB)
"""
import argparse
import glob
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--data", default="../data")
p.add_argument("--n", type=int, default=12)
p.add_argument("--out", default="demo_data.npz")
args = p.parse_args()

files = sorted(glob.glob(os.path.join(args.data, "test", "landscape_*.npz")))
files = [f for f in files if ".tmp." not in f][:args.n]     # skip half-written files
if len(files) < args.n:
    raise SystemExit(f"found only {len(files)} landscapes in {args.data}/test, need {args.n}")
fires = [np.load(f) for f in files]

np.savez_compressed(
    args.out,
    # landscape_00042.npz -> 42; SimFire needs this number to rebuild the landscape
    land_id=np.array([int(os.path.basename(f)[10:15]) for f in files]),
    elevation=np.stack([d["elevation"] for d in fires]).astype(np.float32),       # (12, 64, 64) feet
    wind_speed=np.array([d["wind_speed"] for d in fires], dtype=np.float32),      # mph
    wind_dir=np.array([d["wind_direction"] for d in fires], dtype=np.float32),    # degrees
    moisture=np.array([d["moisture"] for d in fires], dtype=np.float32),          # 0.03 to 0.10
    ignition=np.stack([d["ignition"] for d in fires]),                            # (12, 2) as (x, y)
    # fire number 0 of each file is the one with no fuel breaks
    start_frame=np.stack([d["frames"][0, 0] for d in fires]),                     # minute 0
    final_frame=np.stack([d["frames"][0, -1] for d in fires]),                    # minute 30
    burned=np.array([d["burned"][0] for d in fires]),                             # burned cells at minute 30
)
print(f"saved {args.out}: {len(files)} landscapes, {os.path.getsize(args.out) / 1024:.0f} KB")
