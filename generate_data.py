"""generate_data.py - make the FuelBreak-JEPA training dataset with SimFire.

For each random landscape we run several fires from the same ignition point:
one with no fuel breaks and the rest with random fuel-break layouts. We save
snapshots of the fire map every few minutes plus the final burned area.
Usage:  python generate_data.py --landscapes 10000 --workers 16
"""
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"  # no pygame window
import warnings
warnings.filterwarnings("ignore")        # hide SimFire's harmless library warnings

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from simfire.enums import BurnStatus
from simfire.sim.simulation import FireSimulation
from simfire.utils.config import Config

GRID = 64            # map is 64 x 64 cells (each cell 50 ft)
LAYOUTS = 8          # fires per landscape: 1 with no breaks + 7 random layouts
SEGMENTS = 4         # fuel-break budget: 4 straight segments per layout
SEG_LEN = 15         # each segment is 15 cells long (so at most 60 cells)
NEAR = 12            # segments start within 12 cells of the ignition point
MIN_BURNED = 100     # skip landscapes where the fire dies out by itself
STEP_MIN = 5         # take a snapshot every 5 simulated minutes
TOTAL_MIN = 30       # each fire runs for 30 simulated minutes
DIRECTIONS = [(1, 0), (0, 1), (1, 1), (1, -1)]  # horizontal, vertical, 2 diagonals


def split_for(landscape_id):
    """Split by landscape so test landscapes are never seen in training (80/10/10)."""
    r = landscape_id % 10
    return "train" if r < 8 else ("val" if r == 8 else "test")


def make_config(rng):
    """Build a random SimFire config dictionary (no YAML file needed)."""
    ignition = (int(rng.integers(16, 48)), int(rng.integers(16, 48)))  # (x, y) near center
    low = float(rng.uniform(0, 300))                                   # lowest elevation, ft
    return {
        "area": {"screen_size": [GRID, GRID], "pixel_scale": 50},
        "display": {"fire_size": 2, "control_line_size": 2, "agent_size": 4},
        "simulation": {"update_rate": 1, "runtime": "24h", "headless": True,
                       "draw_spread_graph": False, "record": False, "save_data": False,
                       "data_type": "npy", "sf_home": "./simfire_out"},
        "mitigation": {"ros_attenuation": True},
        "operational": {"seed": None, "latitude": 39.67, "longitude": -119.8,
                        "height": 4000, "width": 4000, "resolution": 30, "year": 2020},
        "terrain": {
            "topography": {"type": "functional", "functional": {
                "function": "perlin",
                "perlin": {"octaves": 3, "persistence": 0.7, "lacunarity": 2.0,
                           "seed": int(rng.integers(1_000_000)),
                           "range_min": low,
                           "range_max": low + float(rng.uniform(50, 600))}}},
            "fuel": {"type": "functional", "functional": {
                "function": "chaparral",
                "chaparral": {"seed": int(rng.integers(1_000_000))}}},
        },
        "fire": {"fire_initial_position": {"type": "static",
                                           "static": {"position": str(ignition)}},
                 "max_fire_duration": 4, "diagonal_spread": True},
        "environment": {"moisture": float(rng.uniform(0.03, 0.10))},  # 3%-10% fuel moisture
        "wind": {"function": "simple",
                 "simple": {"speed": float(rng.uniform(0, 20)),        # mph
                            "direction": float(rng.uniform(0, 360))}},  # degrees
    }, ignition


def random_breaks(rng, ignition):
    """Return a 64x64 True/False mask with SEGMENTS random straight fuel-break lines."""
    mask = np.zeros((GRID, GRID), dtype=bool)
    for _ in range(SEGMENTS):
        dx, dy = DIRECTIONS[rng.integers(len(DIRECTIONS))]  # pick a direction
        x = ignition[0] + int(rng.integers(-NEAR, NEAR + 1))  # start cell near the fire,
        y = ignition[1] + int(rng.integers(-NEAR, NEAR + 1))  # so breaks can actually matter
        for _ in range(SEG_LEN):
            if 0 <= x < GRID and 0 <= y < GRID:
                mask[y, x] = True                           # rows = y, columns = x
            x, y = x + dx, y + dy
    mask[ignition[1], ignition[0]] = False                  # never cover the ignition cell
    return mask


def run_fire(sim, mask):
    """Run one fire with the given fuel-break mask; return snapshots and burned area."""
    sim.reset()                                             # same landscape, fresh fire
    ys, xs = np.nonzero(mask)
    if len(xs) > 0:
        sim.update_mitigation([(int(x), int(y), BurnStatus.FIRELINE) for x, y in zip(xs, ys)])
    frames = [sim.fire_map.copy()]                          # snapshot at time 0
    for _ in range(TOTAL_MIN // STEP_MIN):
        fire_map, _ = sim.run(f"{STEP_MIN}m")               # advance 5 minutes
        frames.append(fire_map.copy())
    final = frames[-1]
    burned = int(((final == BurnStatus.BURNING) | (final == BurnStatus.BURNED)).sum())
    return np.stack(frames).astype(np.int8), burned


def make_landscape(landscape_id, out_dir):
    """Generate one landscape and all its fires, then save them to one .npz file."""
    path = Path(out_dir) / split_for(landscape_id) / f"landscape_{landscape_id:05d}.npz"
    if path.exists():
        return landscape_id, "skipped"                      # already done (lets us resume)
    rng = np.random.default_rng(landscape_id)               # seed = id, so it is repeatable
    for attempt in range(10):                               # redraw if the fire fizzles out
        config_dict, ignition = make_config(rng)
        sim = FireSimulation(Config(config_dict=config_dict))
        no_break = run_fire(sim, np.zeros((GRID, GRID), dtype=bool))
        if no_break[1] >= MIN_BURNED:
            break
    attrs = sim.get_attribute_data()                        # fuel load, elevation, wind

    masks = [np.zeros((GRID, GRID), dtype=bool)]            # layout 0 = no fuel breaks
    masks += [random_breaks(rng, ignition) for _ in range(LAYOUTS - 1)]
    results = [no_break] + [run_fire(sim, m) for m in masks[1:]]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        frames=np.stack([r[0] for r in results]),           # (layouts, time, 64, 64)
        burned=np.array([r[1] for r in results]),           # (layouts,) final burned cells
        breaks=np.stack(masks),                             # (layouts, 64, 64)
        elevation=np.asarray(attrs["elevation"], dtype=np.float32),
        fuel_load=attrs["w_0"],                             # w_0: fuel amount per cell
        wind_speed=np.float32(config_dict["wind"]["simple"]["speed"]),
        wind_direction=np.float32(config_dict["wind"]["simple"]["direction"]),
        moisture=np.float32(config_dict["environment"]["moisture"]),
        ignition=np.array(ignition),
    )
    tmp.rename(path)                                        # only finished files get the real name
    return landscape_id, "done"


def job(args):
    """Pool workers can only call a function with one argument, so unpack it here."""
    return make_landscape(*args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--landscapes", type=int, default=20)  # how many landscapes
    parser.add_argument("--workers", type=int, default=4)      # CPU cores to use
    parser.add_argument("--out", default="data")               # output folder
    args = parser.parse_args()

    start = time.time()
    jobs = [(i, args.out) for i in range(args.landscapes)]
    with Pool(args.workers) as pool:                           # run landscapes in parallel
        for n, (lid, status) in enumerate(pool.imap_unordered(job, jobs), 1):
            mins = (time.time() - start) / 60
            print(f"[{n}/{args.landscapes}] landscape {lid} {status}  ({mins:.1f} min)", flush=True)
    print("All done.")
