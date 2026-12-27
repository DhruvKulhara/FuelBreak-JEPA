"""smooth_test.py - do the trained models still work when the ground has smooth hills?

Why: SimFire's "perlin" terrain gives every cell a height unrelated to its neighbours
(rough, like TV static). Real ground is smooth. All our training and test landscapes
are rough, so here we check the finished models on smooth ground WITHOUT retraining.
This is an extra, exploratory test: it was planned after the main results were known.

What it does, in plain words:
  1. Take the first --n test landscapes (numbers 9, 19, 29, ...).
  2. Make a "smooth" twin of each: same wind, moisture, fuel map, ignition point and
     lowest/highest height. Only the shape of the ground changes.
  3. Every method plans fuel breaks on both twins, and SimFire burns every layout.
  4. Compare the reductions. Because each pair differs only in the ground, any
     systematic change must come from the terrain.

Usage on the PC (needs SimFire, but not the data/ folder):
    python smooth_test.py --jepa runs/jepa_r3_s0/best.pt,runs/jepa_r3_s1/best.pt,runs/jepa_r3_s2/best.pt
Results go to results/smooth_test.csv. A stopped run continues where it left off;
use a new --out file if you change the models or --hill, so settings never mix.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
import generate_data as gd                               # noqa: E402  (our data script)
from noise import snoise2                                # noqa: E402  (the noise SimFire uses)
from scipy.stats import wilcoxon                         # noqa: E402
from simfire.sim.simulation import FireSimulation        # noqa: E402
from simfire.utils.config import Config                  # noqa: E402

from common import GRID, make_observation, pick_device   # noqa: E402
from layouts import render, rule_of_thumb                # noqa: E402
from planner import EnsembleScorer, JepaScorer, cem_plan  # noqa: E402

METHODS = ["rule", "jepa", "jepa_check"]
FIELDS = ["landscape_id", "terrain", "method", "burned", "no_break_burned",
          "reduction_pct", "plan_seconds", "neighbour_corr"]


def rough_landscape(landscape_id):
    """Rebuild a dataset landscape (the same steps as generate_data.py)."""
    rng = np.random.default_rng(landscape_id)            # same seed, so the same landscape
    for _ in range(10):                                  # same redraw loop as generate_data.py
        config, ignition = gd.make_config(rng)
        sim = FireSimulation(Config(config_dict=config))
        frames, burned = gd.run_fire(sim, np.zeros((GRID, GRID), dtype=bool))
        if burned >= gd.MIN_BURNED:
            break
    height = np.asarray(sim.get_attribute_data()["elevation"], dtype=np.float64)
    return config, ignition, sim, height, frames, burned


def smooth_height(landscape_id, low, high, hill):
    """Rolling hills about `hill` cells across, stretched to run from low to high (feet).

    SimFire asks the noise function for points 0, 1, 2, ... and neighbouring whole
    numbers are unrelated. Dividing by `hill` takes small steps through the same noise.
    """
    shift = landscape_id * 7.3                           # a different piece of noise per landscape
    z = np.array([[snoise2(x / hill + shift, y / hill, octaves=3, persistence=0.5)
                   for x in range(GRID)] for y in range(GRID)])
    return low + (high - low) * (z - z.min()) / (z.max() - z.min())


def smooth_twin(config, height):
    """The same SimFire landscape with our own ground heights (the case_study.py method)."""
    cfg = Config(config_dict=config)
    # swap the heights before the simulation is created; SimFire reads them at every reset
    cfg.terrain.topography_layer.data = height[:, :, None]
    sim = FireSimulation(cfg)
    used = np.asarray(sim.get_attribute_data()["elevation"], dtype=np.float64)
    assert np.allclose(used, height), "SimFire is not using the smooth heights"
    frames, burned = gd.run_fire(sim, np.zeros((GRID, GRID), dtype=bool))
    return sim, frames, burned


def neighbour_corr(height):
    """How alike neighbouring cells are: about 0 = static, close to 1 = smooth hills."""
    return np.corrcoef(height[:, 1:].ravel(), height[:, :-1].ravel())[0, 1]


def load_scorer(paths, device):
    """One JEPA + readout head per path; several paths are averaged (an ensemble)."""
    from models import Readout, load_jepa
    members = []
    for path in paths.split(","):
        head = Readout().to(device).eval()
        head.load_state_dict(torch.load(os.path.join(os.path.dirname(path), "readout.pt"),
                                        map_location=device)["model"])
        members.append(JepaScorer(load_jepa(path, device), head, device))
    return members[0] if len(members) == 1 else EnsembleScorer(members)


def test_terrain(lid, terrain, config, ignition, sim, height, frames, none_burned, scorer, check_k):
    """Every method plans on this landscape and SimFire burns its layout; return result rows."""
    wind = config["wind"]["simple"]
    obs0 = make_observation(torch.from_numpy(frames[None, :1]),             # minute 0
                            torch.from_numpy(height.astype(np.float32))[None],
                            torch.tensor([wind["speed"]], dtype=torch.float32),
                            torch.tensor([wind["direction"]], dtype=torch.float32),
                            torch.tensor([config["environment"]["moisture"]], dtype=torch.float32))
    rows = []
    for method in METHODS:
        t0 = time.time()
        if method == "rule":
            mask = render(rule_of_thumb(ignition, wind["direction"]), ignition)[0]
        elif method == "jepa":
            mask = cem_plan(scorer, obs0, ignition, seed=lid)[0]            # same seed as evaluate.py
        else:                                            # the JEPA screens, SimFire checks its top few
            top = cem_plan(scorer, obs0, ignition, seed=lid, top_k=check_k)[4]
            burns = [gd.run_fire(sim, m.numpy() > 0.5)[1] for m in top]
            mask = top[int(np.argmin(burns))]
        seconds = time.time() - t0
        burned = gd.run_fire(sim, mask.numpy() > 0.5)[1]
        rows.append({"landscape_id": lid, "terrain": terrain, "method": method, "burned": burned,
                     "no_break_burned": none_burned,
                     "reduction_pct": 100 * (none_burned - burned) / max(none_burned, 1),
                     "plan_seconds": seconds, "neighbour_corr": neighbour_corr(height)})
    return rows


def p_value(difference):
    """Paired Wilcoxon signed-rank test; 1.0 if every pair is identical."""
    return wilcoxon(difference).pvalue if np.any(difference != 0) else 1.0


def summarize(path):
    """Mean reduction on each terrain (95% bootstrap CI) and paired tests."""
    import pandas as pd
    df = pd.read_csv(path)
    # a % reduction means little if hardly anything burns, so both twins need a real fire
    weakest = df.groupby("landscape_id")["no_break_burned"].min()
    keep = weakest.index[weakest >= gd.MIN_BURNED]
    print(f"\n{len(keep)} landscape pairs ({len(weakest) - len(keep)} left out: under "
          f"{gd.MIN_BURNED} cells burn without breaks)")
    df = df[df["landscape_id"].isin(keep)]
    for terrain, g in df.groupby("terrain"):
        print(f"{terrain}: neighbour correlation {g['neighbour_corr'].mean():.2f}, "
              f"no breaks burns {g['no_break_burned'].mean():.0f} cells on average")

    # one row per landscape, one column per (method, terrain)
    table = df.pivot(index="landscape_id", columns=["method", "terrain"], values="reduction_pct")
    rng = np.random.default_rng(0)

    def mean_ci(x):
        x = np.asarray(x)
        lo, hi = np.percentile(rng.choice(x, (10000, len(x))).mean(1), [2.5, 97.5])
        return f"{x.mean():6.1f} [{lo:6.1f}, {hi:6.1f}]"

    print(f"\n{'burned-area reduction %':24s}{'rough':>24s}{'smooth':>24s}{'smooth - rough':>24s}{'p':>10s}")
    for m in METHODS:
        rough, smooth = table[m]["rough"], table[m]["smooth"]
        print(f"{m:24s}{mean_ci(rough):>24s}{mean_ci(smooth):>24s}{mean_ci(smooth - rough):>24s}"
              f"{p_value(smooth - rough):10.2g}")
    print("\non smooth ground, compared with the rule of thumb:")
    for m in METHODS[1:]:
        diff = table[m]["smooth"] - table["rule"]["smooth"]
        print(f"{m:24s}{mean_ci(diff)} points, p = {p_value(diff):.2g}")
    print("(p: paired Wilcoxon tests, not corrected for multiple tests, because this is exploratory)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jepa", required=True)              # best.pt, or several joined by commas
    p.add_argument("--n", type=int, default=100)         # how many test landscapes
    p.add_argument("--hill", type=float, default=32.0)   # hill size in cells (32 cells = 1,600 ft)
    p.add_argument("--check-k", type=int, default=20)    # layouts SimFire checks for jepa_check
    p.add_argument("--out", default="results/smooth_test.csv")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):                         # resume: skip finished landscapes
        with open(args.out) as f:
            done = {int(r["landscape_id"]) for r in csv.DictReader(f)}
    todo = [i for i in range(9, 9 + 10 * args.n, 10) if i not in done]   # test numbers end in 9
    if todo:
        scorer = load_scorer(args.jepa, pick_device())
    with open(args.out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            writer.writeheader()
        for i, lid in enumerate(todo, 1):
            config, ignition, sim, height, frames, burned = rough_landscape(lid)
            rows = test_terrain(lid, "rough", config, ignition, sim, height, frames, burned,
                                scorer, args.check_k)
            hills = smooth_height(lid, height.min(), height.max(), args.hill)
            sim, frames, burned = smooth_twin(config, hills)
            rows += test_terrain(lid, "smooth", config, ignition, sim, hills, frames, burned,
                                 scorer, args.check_k)
            writer.writerows(rows)                       # both twins together, so a pair is never split
            f.flush()
            print(f"[{i}/{len(todo)}] landscape {lid}", flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
