"""aggregate_data.py - add fires with PLANNER-CHOSEN layouts to the training data.

Why: the original data only has random layouts. The simulator planner wins by
boxing in the ignition point, which random layouts almost never do, so the
JEPA has never seen what such layouts do and cannot predict them. This is the
"data aggregation" idea (DAgger, Ross et al., 2011): let the current planner
propose layouts, burn them in the real simulator, add those fires to the
training data, and retrain.

For each chosen TRAINING landscape we write data/train_agg/landscape_XXXXX.npz
in exactly the same format as generate_data.py: layout 0 = no breaks, then 7
different layouts from the JEPA planner's best candidates. Validation and test
landscapes are never touched.

Usage (on the PC, needs SimFire):
    python aggregate_data.py --data ../data --jepa runs/jepa_spatial_s0/best.pt --n 4000 --workers 12
Then train on both folders:
    python train_jepa.py --data ../data --split train+train_agg ...
"""
import argparse
import glob
import multiprocessing
import os
import time

import numpy as np
import torch

LAYOUTS = 8                                              # same as generate_data.py


def plan_and_burn(job):
    """One landscape: plan with the JEPA, burn no-breaks + 7 planned layouts, save."""
    src, out_dir, jepa_path, seed = job
    from common import make_observation                  # imported here: each worker is a fresh Python
    from layouts import random_params, render
    from models import Readout, load_jepa
    from planner import JepaScorer, cem_plan
    from simfire_tools import gd, rebuild

    torch.set_num_threads(1)                             # many workers share the CPU cores
    out = os.path.join(out_dir, os.path.basename(src))
    if os.path.exists(out):
        return out, "skipped"                            # already done (lets us resume)
    d = dict(np.load(src))
    lid = int(os.path.basename(src)[10:15])
    sim, ignition, none_burned = rebuild(lid)
    assert none_burned == int(d["burned"][0]), f"landscape {lid}: rebuild mismatch"

    # the minute-0 picture, built exactly like data.py does
    f0 = torch.from_numpy(d["frames"][:1, :1].astype(np.int8))        # (1, 1, 64, 64)
    obs0 = make_observation(f0, torch.from_numpy(d["elevation"])[None].float(),
                            torch.tensor([float(d["wind_speed"])]),
                            torch.tensor([float(d["wind_direction"])]),
                            torch.tensor([float(d["moisture"])]))

    cpu = torch.device("cpu")
    if not hasattr(plan_and_burn, "scorer"):             # load the models once per worker
        jepa = load_jepa(jepa_path, cpu)
        head = Readout().eval()
        head.load_state_dict(torch.load(os.path.join(os.path.dirname(jepa_path), "readout.pt"),
                                        map_location=cpu)["model"])
        plan_and_burn.scorer = JepaScorer(jepa, head, cpu)
    _, _, _, _, top = cem_plan(plan_and_burn.scorer, obs0, ignition, seed=seed + lid,
                               top_k=LAYOUTS - 1)
    while len(top) < LAYOUTS - 1:                        # rare: fewer distinct layouts than needed
        top.append(render(random_params(np.random.default_rng(lid + len(top))), ignition)[0])

    masks = [np.zeros((64, 64), dtype=bool)] + [t.numpy() > 0.5 for t in top]
    results = [gd.run_fire(sim, m) for m in masks]       # real SimFire, all 7 snapshots
    d["frames"] = np.stack([r[0] for r in results])
    d["burned"] = np.array([r[1] for r in results])
    d["breaks"] = np.stack(masks)
    tmp = out.replace(".npz", ".tmp.npz")
    np.savez_compressed(tmp, **d)                        # same keys as generate_data.py
    os.rename(tmp, out)                                  # only finished files get the real name
    return out, "done"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../data")
    p.add_argument("--jepa", required=True)              # the planner's world model (readout.pt beside it)
    p.add_argument("--n", type=int, default=4000)        # how many training landscapes to re-plan
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folder", default="train_agg")      # where the new fires go, inside --data
    args = p.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(args.data, "train", "landscape_*.npz"))
                   if ".tmp." not in f)
    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(files, size=min(args.n, len(files)), replace=False))
    out_dir = os.path.join(args.data, args.folder)
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(f, out_dir, args.jepa, args.seed) for f in chosen]

    start = time.time()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for i, (path, status) in enumerate(pool.imap_unordered(plan_and_burn, jobs), 1):
            print(f"[{i}/{len(jobs)}] {os.path.basename(path)} {status}  "
                  f"({(time.time() - start) / 60:.1f} min)", flush=True)
    print("done. Delete data/packed_train+train_agg.npz if you add more files later.")
