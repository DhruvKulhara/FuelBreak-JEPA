"""add_planned.py - extra training data from layouts a trained model's own planner likes.

A planner looks for layouts the model thinks are great, so it also finds the ones the
model is WRONG about. Burning those and training on them fixes the mistakes. This is the
same DAgger idea that lifted the old JEPA from 34% to 50% on validation fires.

The model plans on training landscapes (GPU); 14 of the layouts it liked are then burned
(CPU cores), next to 2 random ones. Same file format as make_data.py.
Usage: python add_planned.py --model runs/jepa_s0/best.pt --n 5000 --workers 14 --out planned
Several models joined by commas share the work, so no model gets data made only for another.
"""
import argparse
import os
import time
from multiprocessing import get_context

import numpy as np

from make_data import FIRES, LAYOUTS, PER_FILE


def burn_layouts(job):
    number, layouts = job
    import world as w
    land = w.landscape(number)
    none = np.zeros((w.GRID, w.GRID), bool)
    context = w.burn_chance(*w.make_fires(land, FIRES, seed=1), none)
    fires = w.make_fires(land, FIRES, seed=2)
    breaks = np.stack([w.draw(p) for p in layouts])
    counts = lambda m: np.round(m * FIRES).astype(np.uint8)
    return {"number": number, "height": land["height"].astype(np.float32),
            "fuel": land["fuel"].astype(np.uint8),
            "fuel13": land.get("fuel13", w.TRUE_TYPE[land["fuel"]]).astype(np.uint8),
            "weather": np.array([land["moisture"], land["wind_speed"], land["wind_dir"]], np.float32),
            "context": counts(context), "breaks": breaks,
            "maps": counts(np.stack([w.burn_chance(*fires, b) for b in breaks]))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="../data_robust")
    p.add_argument("--split", default="train")           # train, or real (real landscapes)
    p.add_argument("--first", type=int, default=0)       # first training landscape to use
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="planned")
    args = p.parse_args()
    import glob

    import torch
    import world as w
    from evaluate import ModelScorer
    from layouts import random_layout
    from search import search
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorers = [ModelScorer(m, device) for m in args.model.split(",")]
    saved = {}                                           # landscape number -> no-breaks map already on disk
    for f in sorted(glob.glob(f"{args.data}/{args.split}/*.npz")):
        d = np.load(f)
        saved.update(zip(d["number"].tolist(), d["context"]))
    folder = f"{args.data}/{args.out}"
    os.makedirs(folder, exist_ok=True)
    numbers = [n for n in sorted(saved) if n >= args.first][:args.n]
    t0 = time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        for i in range(0, len(numbers), PER_FILE):
            path = f"{folder}/{numbers[i]:07d}.npz"
            if os.path.exists(path):
                continue
            jobs = []
            for n in numbers[i:i + PER_FILE]:
                land, rng = w.landscape(n), np.random.default_rng([n, 78])
                scorer = scorers[n % len(scorers)]
                scorer.start(land, saved[n] / FIRES)
                best, _, _ = search(scorer, land, seed=1, pop=128, keep=16, rounds=args.rounds, top=60)
                pick = rng.choice(np.arange(1, len(best)), LAYOUTS - 3, replace=False)   # the best + 13 more
                jobs.append((n, [random_layout(rng) for _ in range(2)] + [best[0]] + [best[k] for k in pick]))
            rows = pool.map(burn_layouts, jobs, chunksize=1)
            np.savez_compressed(path + ".tmp.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
            os.rename(path + ".tmp.npz", path)
            print(f"{i + len(jobs)}/{len(numbers)} landscapes, {(time.time() - t0) / 60:.1f} min", flush=True)
