"""first_sim.py - run one SimFire wildfire and save the final fire map as a PNG."""
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"  # tell pygame not to open a window

import matplotlib
matplotlib.use("Agg")                    # draw plots to files, not the screen
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from simfire.enums import BurnStatus
from simfire.sim.simulation import FireSimulation
from simfire.utils.config import Config

config = Config("configs/first_sim.yml")  # read all settings from the YAML file
sim = FireSimulation(config)              # build terrain, fuel, wind and the fire

fire_map, still_burning = sim.run("30m")  # spread the fire for 30 simulated minutes

counts = {s.name: int((fire_map == s).sum()) for s in BurnStatus}
print("Cells by status:", counts)
print("Still burning?", still_burning)

colors = ListedColormap(["green", "orange", "black", "blue", "purple", "cyan"])
plt.imshow(fire_map, cmap=colors, vmin=0, vmax=5)  # one colored square per cell
plt.title("Fire map after 30 minutes (green=unburned, orange=burning, black=burned)")
plt.axis("off")
plt.savefig("first_sim.png", dpi=150, bbox_inches="tight")
np.save("first_sim_fire_map.npy", fire_map)        # raw grid, for later training
print("Saved first_sim.png and first_sim_fire_map.npy")
