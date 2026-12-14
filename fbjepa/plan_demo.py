"""plan_demo.py - plan fuel breaks for one test landscape and draw the result.

Works on the Mac without SimFire (it then shows model predictions only).
With SimFire installed it also burns each layout for real.
Usage:
    python plan_demo.py --data ../data --jepa runs/jepa_s0/best.pt --row 0
    (add --pixel runs/pixel_s0/best.pt to also plan with the pixel model)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")                                    # save to a file, no window
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
import torch                                             # noqa: E402

from common import downwind_vector, pick_device          # noqa: E402
from data import FireData                                # noqa: E402
from layouts import random_params, render, rule_of_thumb  # noqa: E402
from models import JEPA, PixelWorldModel, Readout        # noqa: E402
from planner import JepaScorer, PixelScorer, cem_plan, score_once  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default="../data")
p.add_argument("--split", default="test")
p.add_argument("--row", type=int, default=0)             # which landscape of the split
p.add_argument("--jepa", default="runs/jepa_s0/best.pt")
p.add_argument("--pixel", default=None)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--out", default="plan_demo.png")
args = p.parse_args()

device = pick_device()
data = FireData(args.data, args.split, args.limit)
row = args.row
first = data.land_index_of_first_fire([row])[0]
ign = tuple(int(v) for v in data.ignition[row])
wind = float(data.wind_dir[row])
obs0 = data.start_obs(torch.tensor([row]), torch.device("cpu"))  # (1, 1, 6, 64, 64)

jepa = JEPA().to(device).eval()
jepa.load_state_dict(torch.load(args.jepa, map_location=device)["model"])
head = Readout().to(device).eval()
head.load_state_dict(torch.load(os.path.join(os.path.dirname(args.jepa), "readout.pt"),
                                map_location=device)["model"])
jscore = JepaScorer(jepa, head, device)

layouts = {"no breaks": torch.zeros(64, 64),
           "random": render(random_params(np.random.default_rng(int(data.land_id[row]))), ign)[0],
           "rule of thumb": render(rule_of_thumb(ign, wind), ign)[0]}
mask, pred, evals, secs = cem_plan(jscore, obs0, ign)
layouts["JEPA planner"] = mask
print(f"JEPA planner: scored {evals} layouts in {secs:.2f} s")
if args.pixel:
    pix = PixelWorldModel().to(device).eval()
    pix.load_state_dict(torch.load(args.pixel, map_location=device)["model"])
    mask, _, evals, secs = cem_plan(PixelScorer(pix, device), obs0, ign)
    layouts["pixel planner"] = mask
    print(f"pixel planner: scored {evals} layouts in {secs:.2f} s")

try:                                                     # real burn if SimFire is installed
    from simfire_tools import burn, rebuild
    sim = rebuild(int(data.land_id[row]))[0]
except ImportError:
    sim = None

fig, axes = plt.subplots(1, len(layouts), figsize=(4 * len(layouts), 4.3))
vx, vy = downwind_vector(wind)
for ax, (name, m) in zip(axes, layouts.items()):
    predicted = score_once(jscore, obs0, m)
    title = f"{name}\nJEPA predicts {predicted:.0f} cells"
    if sim is not None:
        title += f"\nSimFire: {burn(sim, m.numpy())} cells"
    ax.imshow(data.elevation[row], cmap="terrain")                     # hills in the background
    ax.imshow(np.ma.masked_where(m.numpy() == 0, m.numpy()), cmap="autumn_r")  # breaks
    ax.plot(*ign, "r*", markersize=14)                                 # ignition point
    ax.arrow(ign[0], ign[1], 8 * vx, 8 * vy, color="blue", width=0.6)  # wind direction
    ax.set_title(title, fontsize=9)
    ax.axis("off")
print("true no-break burned area (saved data):", int(data.burned[first]), "cells")
plt.savefig(args.out, dpi=120, bbox_inches="tight")
print("saved", args.out)
