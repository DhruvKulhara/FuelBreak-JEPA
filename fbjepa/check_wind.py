"""check_wind.py - which way does SimFire's wind direction push the fire on our grid?

For windy no-break fires, compare the wind direction setting with the
direction from the ignition point to the centre of the burned area.
Usage:  python check_wind.py --data ../data
"""
import argparse
import glob
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--data", default="../data")
args = p.parse_args()

diffs = []
for f in sorted(glob.glob(os.path.join(args.data, "train", "landscape_*.npz")))[:500]:
    d = np.load(f)
    if d["wind_speed"] < 10:                             # weak wind: slope dominates, skip
        continue
    final = d["frames"][0, -1]                           # layout 0 = no breaks, minute 30
    ys, xs = np.nonzero((final == 1) | (final == 2))
    dx, dy = xs.mean() - d["ignition"][0], ys.mean() - d["ignition"][1]
    if np.hypot(dx, dy) < 5:                             # fire barely moved: no clear direction
        continue
    spread = np.degrees(np.arctan2(dx, -dy))             # compass angle: 0 = up the map, 90 = right
    diffs.append((spread - d["wind_direction"] + 180) % 360 - 180)  # difference in -180..180
diffs = np.array(diffs)
print(f"{len(diffs)} windy fires")
print(f"median difference between spread direction and wind setting: {np.median(diffs):.1f} deg")
print(f"fires within 45 deg: {np.mean(np.abs(diffs) < 45) * 100:.0f}%")
