"""simfire_tools.py - rebuild a dataset landscape in SimFire and burn any layout on it.

generate_data.py seeds its random numbers with the landscape number, so
replaying the same steps gives back exactly the same landscape, wind and
ignition (we checked: rebuilt fires match the saved ones cell for cell).
This is how we score every method's layout with the real simulator.
Needs SimFire installed, so it runs on the PC.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
import generate_data as gd                               # noqa: E402  (our data script)
from simfire.sim.simulation import FireSimulation       # noqa: E402
from simfire.utils.config import Config                 # noqa: E402


def rebuild(landscape_id):
    """Return (sim, ignition, no_break_burned) for one dataset landscape."""
    rng = np.random.default_rng(landscape_id)           # same seed as generate_data.py
    for _ in range(10):                                 # same redraw loop as generate_data.py
        config_dict, ignition = gd.make_config(rng)
        sim = FireSimulation(Config(config_dict=config_dict))
        _, burned = gd.run_fire(sim, np.zeros((gd.GRID, gd.GRID), dtype=bool))
        if burned >= gd.MIN_BURNED:
            break
    return sim, ignition, burned


def burn(sim, mask):
    """Run 30 simulated minutes with this fuel-break mask; return burned cells."""
    _, burned = gd.run_fire(sim, np.asarray(mask) > 0.5)
    return burned
