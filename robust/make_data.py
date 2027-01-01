"""make_data.py - training and validation data for the unknown-start task.

For each landscape we save:
  context  burn chance of every cell with NO breaks, from its own set of 64 fires
  breaks   16 layouts: 4 random, 12 made by changing the simple rules a little or a lot
  maps     burn chance of every cell with each layout, from another 64 fires
           (the same 64 for all 16 layouts, so layouts are compared fairly)
Context and maps use DIFFERENT fires on purpose. Otherwise a model could learn the
luck of one set of fires instead of what is likely in general.

Usage: python make_data.py --split train --n 20000 --workers 14
Files hold 50 landscapes each. A stopped run continues where it left off.
"""
import argparse
import os
import time
from multiprocessing import get_context


os.environ["NUMBA_NUM_THREADS"] = "1"              # many workers already share the CPU cores
import numpy as np

LAYOUTS, FIRES, PER_FILE = 16, 64, 50


def one_landscape(number):
    from layouts import random_layout, rules
    from search import mutate
    import world as w
    from world import burn_chance, draw, make_fires
    land = w.landscape(number)
    rng = np.random.default_rng([number, 77])
    layouts = [random_layout(rng) for _ in range(4)]
    base = list(rules(land).values())
    for i in range(LAYOUTS - 4):
        p = base[i % len(base)].copy()
        for _ in range([0, 1, 3, 8][i * 4 // (LAYOUTS - 4)]):    # untouched, then more and more changed
            p = mutate(p, rng)
        layouts.append(p)
    breaks = np.stack([draw(p) for p in layouts])
    none = np.zeros(breaks.shape[1:], bool)
    context = burn_chance(*make_fires(land, FIRES, seed=1), none)
    fires = make_fires(land, FIRES, seed=2)
    maps = np.stack([burn_chance(*fires, b) for b in breaks])
    counts = lambda m: np.round(m * FIRES).astype(np.uint8)      # 0..64, one byte per cell
    return {"number": number, "height": land["height"].astype(np.float32),
            "fuel": land["fuel"].astype(np.uint8),
            "fuel13": land.get("fuel13", w.TRUE_TYPE[land["fuel"]]).astype(np.uint8),
            "weather": np.array([land["moisture"], land["wind_speed"], land["wind_dir"]], np.float32),
            "context": counts(context), "breaks": breaks, "maps": counts(maps)}


def one_file(job):
    path, numbers = job
    if os.path.exists(path):
        return
    rows = [one_landscape(n) for n in numbers]
    np.savez_compressed(path + ".tmp.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    os.rename(path + ".tmp.npz", path)                   # only finished files get the real name


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "val", "real", "real_val"], required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="../data_robust")
    args = p.parse_args()
    from world import SPLIT_START
    first = SPLIT_START[args.split]
    os.makedirs(f"{args.out}/{args.split}", exist_ok=True)
    jobs = [(f"{args.out}/{args.split}/{i:07d}.npz", range(first + i, first + min(i + PER_FILE, args.n)))
            for i in range(0, args.n, PER_FILE)]
    t0 = time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(one_file, jobs), 1):
            print(f"[{i}/{len(jobs)}] files, {(time.time() - t0) / 60:.1f} min", flush=True)
