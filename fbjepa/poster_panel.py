"""poster_panel.py - draw the JEPA planner's panel for Figure 2 of the poster.

It uses the first test landscape (number 9), like the other three panels, and the
first trained seed. Both were fixed before seeing the picture, so it isn't a lucky pick.
Run on the PC (needs SimFire) from the fbjepa folder:
    python poster_panel.py --jepa runs/jepa_r3_s0/best.pt
It saves figures/poster_jepa_panel.png and prints how many cells burned.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")                                    # save to a file, no window
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
import torch                                             # noqa: E402
from matplotlib.colors import LightSource                # noqa: E402

from common import make_observation, pick_device         # noqa: E402
from models import Readout, load_jepa                    # noqa: E402
from planner import JepaScorer, cem_plan                 # noqa: E402
from simfire_tools import gd, rebuild                    # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--jepa", default="runs/jepa_r3_s0/best.pt")
p.add_argument("--landscape", type=int, default=9)       # 9 = the first test landscape
p.add_argument("--out", default="figures/poster_jepa_panel.png")
args = p.parse_args()

# 1. Rebuild the landscape, then replay its random draws to recover wind and moisture.
sim, ignition, none_burned = rebuild(args.landscape)
rng = np.random.default_rng(args.landscape)
for _ in range(10):
    config, ign = gd.make_config(rng)
    if tuple(ign) == tuple(ignition):                    # the draw that rebuild() kept
        break
wind = config["wind"]["simple"]
elevation = np.asarray(sim.get_attribute_data()["elevation"], dtype=np.float32).squeeze()

# 2. The minute-0 picture the JEPA sees (the same recipe as aggregate_data.py).
frames, _ = gd.run_fire(sim, np.zeros((64, 64), dtype=bool))
obs0 = make_observation(torch.from_numpy(frames[None, :1]), torch.from_numpy(elevation)[None],
                        torch.tensor([float(wind["speed"])]),
                        torch.tensor([float(wind["direction"])]),
                        torch.tensor([float(config["environment"]["moisture"])]))

# 3. Load the trained JEPA with its readout head, and plan (same settings as evaluate.py).
device = pick_device()
jepa = load_jepa(args.jepa, device)
head = Readout().to(device).eval()
head.load_state_dict(torch.load(os.path.join(os.path.dirname(args.jepa), "readout.pt"),
                                map_location=device)["model"])
mask = cem_plan(JepaScorer(jepa, head, device), obs0, ignition, seed=args.landscape)[0].numpy() > 0.5

# 4. Burn the chosen layout in SimFire, the real check.
frames, burned = gd.run_fire(sim, mask)

# 5. Draw it in the poster's style: grey terrain, red burned cells, black breaks, star = ignition.
shade = LightSource(315, 45).hillshade(elevation, vert_exag=3, dx=50, dy=50)
colors = np.zeros((64, 64, 4))                           # red, green, blue, opacity per cell
colors[np.isin(frames[-1], (1, 2))] = (0.72, 0.23, 0.12, 0.88)  # 1 burning, 2 burned
colors[mask] = (0.05, 0.10, 0.17, 1)
fig = plt.figure(figsize=(4, 4))
ax = fig.add_axes([0, 0, 1, 1])                          # fill the whole picture
ax.axis("off")
ax.imshow(shade * 0.25 + 0.72, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
ax.imshow(colors, interpolation="nearest")
ax.plot(*ignition, marker="*", ms=20, mfc="#ffd23f", mec="#14202e", mew=1.2)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
fig.savefig(args.out, dpi=200)
print(f"no breaks: {none_burned} cells burned (the poster says 2106)")
print(f"JEPA planner: {burned} cells burned ({100 * (none_burned - burned) / none_burned:.1f}% prevented)")
print("saved", args.out)
