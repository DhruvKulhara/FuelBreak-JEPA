"""view_sample.py - draw the 8 final fire maps from one generated landscape file."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

path = sys.argv[1]                       # e.g. data/train/landscape_00001.npz
d = np.load(path)                        # opens the saved arrays by name
colors = ListedColormap(["green", "orange", "black", "blue", "purple", "cyan"])

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for k, ax in enumerate(axes.flat):       # one panel per layout
    ax.imshow(d["frames"][k, -1], cmap=colors, vmin=0, vmax=5)  # last snapshot = 30 min
    label = "no breaks" if k == 0 else f"layout {k}"
    ax.set_title(f"{label}: {d['burned'][k]} cells")
    ax.axis("off")
fig.suptitle(f"wind {d['wind_speed']:.0f} mph, direction {d['wind_direction']:.0f} deg, "
             f"moisture {d['moisture']:.2f}")
plt.savefig("sample.png", dpi=120, bbox_inches="tight")
print("Saved sample.png")
