"""check_world.py - do our fires match the real SimFire package, cell for cell?

Usage: python check_world.py --n 12     (new landscapes, each with and without breaks; add --real for real maps)
"""
import argparse
import logging
import os
from multiprocessing import get_context

os.environ["SDL_VIDEODRIVER"] = "dummy"
import numpy as np


def job(number):
    logging.disable(logging.CRITICAL)
    from simfire.enums import BurnStatus
    from simfire.sim.simulation import FireSimulation
    from simfire.utils.config import Config
    from layouts import random_layout
    import world as w
    if number < 0:                                                      # -1, -2, ...: real maps
        real = np.load("real_maps.npz")
        land = w.real_land({k: v[-number - 1] for k, v in real.items()}, -number - 1)
        kinds, types = w.FUELS13, land["fuel13"]
    else:
        land = w.make_landscape(number)
        kinds, types = w.FUELS, land["fuel"]
    rng = np.random.default_rng(abs(number))
    ix, iy = (int(v) for v in rng.integers(w.EDGE, w.GRID - w.EDGE, 2))
    while number < 0 and types[iy, ix] == 0:                            # real maps: start where it can burn
        ix, iy = (int(v) for v in rng.integers(w.EDGE, w.GRID - w.EDGE, 2))
    cfg = Config(config_dict={
        "area": {"screen_size": [w.GRID, w.GRID], "pixel_scale": w.CELL_FT},
        "display": {"fire_size": 2, "control_line_size": 2, "agent_size": 4},
        "simulation": {"update_rate": w.STEP_MIN, "runtime": "24h", "headless": True,
                       "draw_spread_graph": False, "record": False, "save_data": False,
                       "data_type": "npy", "sf_home": "./simfire_out"},
        "mitigation": {"ros_attenuation": False},
        "operational": {"seed": None, "latitude": 39.67, "longitude": -119.8, "height": 4000,
                        "width": 4000, "resolution": 30, "year": 2020},
        "terrain": {"topography": {"type": "functional", "functional": {"function": "flat"}},
                    "fuel": {"type": "functional", "functional": {"function": "chaparral",
                                                                  "chaparral": {"seed": 0}}}},
        "fire": {"fire_initial_position": {"type": "static", "static": {"position": f"({ix}, {iy})"}},
                 "max_fire_duration": w.STEPS + 1, "diagonal_spread": True},
        "environment": {"moisture": land["moisture"]},
        "wind": {"function": "simple", "simple": {"speed": land["wind_speed"],
                                                  "direction": land["wind_dir"]}}})
    cfg.terrain.topography_layer.data = land["height"][:, :, None]      # our hills
    fuel = np.empty((w.GRID, w.GRID, 1), dtype=object)                  # our fuel patches
    for y in range(w.GRID):
        for x in range(w.GRID):
            fuel[y, x, 0] = kinds[types[y, x]]
    cfg.terrain.fuel_layer.data = fuel
    sim = FireSimulation(cfg)
    table = w.speed_table(land, land["wind_speed"], land["wind_dir"])
    wrong = cells = 0
    for m in (np.zeros((w.GRID, w.GRID), bool), w.draw(random_layout(rng))):
        m[iy, ix] = False
        sim.reset()
        ys, xs = np.nonzero(m)
        if len(xs):
            sim.update_mitigation([(int(x), int(y), BurnStatus.FIRELINE) for x, y in zip(xs, ys)])
        when = w.burn(table, m, ix, iy)
        for t in range(60, w.STEPS + 1, 60):                            # every 30 minutes
            fire_map, _ = sim.run(60)
            theirs = (fire_map == BurnStatus.BURNING) | (fire_map == BurnStatus.BURNED)
            ours = (when >= 0) & (when <= t)
            wrong, cells = wrong + int((theirs != ours).sum()), cells + int(theirs.sum())
    return wrong, cells


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--real", action="store_true")                       # real maps instead
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        res = np.array(pool.map(job, range(-args.n, 0) if args.real else range(5_000_000, 5_000_000 + args.n), chunksize=1))
    print(f"{args.n} landscapes x 2 layouts x 4 times: {res[:, 0].sum()} cells differ "
          f"(SimFire burned {res[:, 1].sum()} cells in total)")
