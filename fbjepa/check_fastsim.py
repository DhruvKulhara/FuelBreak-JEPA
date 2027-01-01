"""check_fastsim.py - does fastsim.py give the same fires as SimFire, cell for cell?

Usage (needs SimFire):  python check_fastsim.py --n 100 --workers 4
For each landscape it burns no breaks, 2 random layouts and 1 box around the ignition
in both simulators and compares all 7 saved maps (minutes 0, 5, ..., 30).
"""
import argparse
import logging
import time
from multiprocessing import get_context

import numpy as np
import torch


def job(lid):
    logging.disable(logging.CRITICAL)
    from fastsim import spread, speed_table
    from layouts import random_params, render
    from simfire_tools import gd, rebuild
    sim, ign, _ = rebuild(lid)
    speed = speed_table(sim)
    box = torch.tensor([[[-4, -4, 0], [-4, 4, 0], [-4, -4, 1], [4, -4, 1]]])
    masks = [np.zeros((64, 64), bool)] + [m.numpy() > 0.5 for m in torch.cat(
        [render(random_params(np.random.default_rng(lid), 2), ign), render(box, ign)])]
    spread(speed, masks[0], *ign, 30)                    # first call compiles; don't time it
    wrong, slow, fast = 0, 0.0, 0.0
    for m in masks:
        t0 = time.perf_counter()
        frames, _ = gd.run_fire(sim, m)
        t1 = time.perf_counter()
        when = spread(speed, m, *ign, 30)
        fast += time.perf_counter() - t1
        slow += t1 - t0
        for i, f in enumerate(frames):                   # burning or burned at minute 5*i ?
            wrong += int((((f == 1) | (f == 2)) != ((when >= 0) & (when <= 5 * i))).sum())
    return wrong, slow, fast


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        res = np.array(pool.map(job, [10 * i + 8 for i in range(args.n)]))
    print(f"{args.n} validation landscapes x 4 layouts x 7 maps: {int(res[:, 0].sum())} cells differ "
          f"({int((res[:, 0] > 0).sum())} landscapes affected)")
    print(f"SimFire {1000 * res[:, 1].sum() / (4 * args.n):.1f} ms per fire, "
          f"fastsim {1000 * res[:, 2].sum() / (4 * args.n):.3f} ms per fire")
