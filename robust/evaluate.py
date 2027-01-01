"""evaluate.py - every method plans breaks for new landscapes; fresh fires decide who is best.

Methods:
  random, and the rules in layouts.py  no search
  sim          the search, scored by the compiled simulator with --fires planning fires
  race         a tougher simulator search: bad layouts are dropped after --quick fires,
               and the group size (--pop, --keep) can be tuned on validation landscapes
  model        the search, scored by one or more trained models (commas = average of them)
  model_check  the same, then the simulator re-scores the model's 20 best layouts and picks one
The search gets the same number of SECONDS for sim and model (--seconds). Making the
planning fires, burning the no-breaks map and the check all count as planning time.
The final score uses 256 new fires that no planner has seen.

Usage: python evaluate.py --split val --n 100 --methods random,cross,sim --seconds 5 --out results/a.csv
       python evaluate.py --split val --n 100 --methods model,model_check --model runs/jepa_s0/best.pt ...
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

import world as w
from layouts import random_layout, rules
from search import RaceScorer, SimScorer, search

p = argparse.ArgumentParser()
p.add_argument("--split", choices=["val", "test"], default="val")
p.add_argument("--real", nargs="?", const="real_maps.npz", default="")   # real maps instead (practice by default)
p.add_argument("--n", type=int, default=100)
p.add_argument("--methods", default="random,cross,two_lines,grid_2x1")
p.add_argument("--model", default="")
p.add_argument("--fires", type=int, default=64)          # planning fires (sim, check, no-breaks map)
p.add_argument("--quick", type=int, default=16)          # race: fires before bad layouts are dropped
p.add_argument("--pop", type=int, default=64)            # race: new layouts per round
p.add_argument("--keep", type=int, default=8)            # race: parents per round
p.add_argument("--seconds", type=float, default=5.0)
p.add_argument("--name", default="")                     # label for the results table
p.add_argument("--out", required=True)
SKIP = 100_000                                           # val landscapes for planning differ from train.py's


class ModelScorer:
    """Score layouts with trained models: context once per landscape, then layouts in batches."""

    def __init__(self, paths, device):
        from models import MODELS
        self.device, self.models = device, []
        for path in paths.split(","):
            ck = torch.load(path, map_location=device)
            m = MODELS[ck["name"]](**ck["size"]).to(device).eval()
            m.load_state_dict(ck["model"])
            self.models.append(m)

    def start(self, land, context):
        from models import make_inputs
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32))[None].to(self.device)
        kinds = self.models[0].kinds
        fuel = land["fuel"] if kinds == 5 else land.get("fuel13", w.TRUE_TYPE[land["fuel"]])
        self.context, self.land = make_inputs(t(context), t(land["height"]), t(fuel),
                                              t([land["moisture"], land["wind_speed"], land["wind_dir"]]), kinds)

    @torch.no_grad()
    def __call__(self, masks):
        b = torch.from_numpy(masks)[:, None].float().to(self.device)
        n = len(b)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            s = [m(self.context.expand(n, -1, -1, -1), self.land.expand(n, -1, -1, -1), b) for m in self.models]
        return torch.stack(s).float().mean(0).cpu().numpy()


def plan(method, land, scorer, args):
    """Returns (layout, planning seconds, layouts scored)."""
    t0 = time.time()
    if method == "random":
        return random_layout(np.random.default_rng([land["number"], 5])), time.time() - t0, 0
    if method in rules(land):
        return rules(land)[method], time.time() - t0, 0
    fires = w.make_fires(land, args.fires, seed=3)
    left = lambda: max(0.0, args.seconds - (time.time() - t0))
    if method == "sim":
        best, _, n = search(SimScorer(*fires), land, seconds=left())
        return best[0], time.time() - t0, n
    if method == "race":
        best, _, n = search(RaceScorer(*fires, args.quick), land, pop=args.pop, keep=args.keep, seconds=left(), rounds=10**6)
        return best[0], time.time() - t0, n
    scorer.start(land, w.burn_chance(*fires, np.zeros((w.GRID, w.GRID), bool)))
    best, _, n = search(scorer, land, pop=256, keep=16, seconds=left(), top=20)
    if method == "model_check":
        best = [best[int(np.argmin(SimScorer(*fires)(np.stack([w.draw(b) for b in best]))))]]
    return best[0], time.time() - t0, n


if __name__ == "__main__":
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = ModelScorer(args.model, device) if args.model else None
    # warm up compiled code and the GPU so the first landscape isn't charged for it
    land = w.make_landscape(w.SPLIT_START["val"] + SKIP - 1)
    fires = w.make_fires(land, 2, seed=0)
    w.burn_chance(*fires, np.zeros((w.GRID, w.GRID), bool))
    w.burned_shares(*fires, np.zeros((2, w.GRID, w.GRID), bool))
    if scorer:
        scorer.start(land, np.zeros((w.GRID, w.GRID)))
        for _ in range(3):
            scorer(np.zeros((256, w.GRID, w.GRID), bool))
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {(int(r["landscape"]), r["method"]) for r in csv.DictReader(f)}
    with open(args.out, "a", newline="") as f:
        out = csv.writer(f)
        if not done:
            out.writerow(["landscape", "method", "none_burned", "burned", "reduction_pct", "plan_seconds", "layouts"])
        offset = SKIP if args.split == "val" else 0
        real = dict(np.load(args.real)) if args.real else None
        for i in range(min(args.n, len(real["height"])) if real else args.n):
            number = 3_000_000 + i if real else w.SPLIT_START[args.split] + offset + i
            todo = [m for m in args.methods.split(",") if (number, m + args.name) not in done]
            if not todo:
                continue
            land = w.real_land({k: v[i] for k, v in real.items()}, i) if real else w.make_landscape(number)
            new = w.make_fires(land, 256, seed=4)        # the fires that decide, unseen by planners
            none = w.burn_chance(*new, np.zeros((w.GRID, w.GRID), bool)).mean()
            for m in todo:
                layout, secs, n = plan(m, land, scorer, args)
                b = w.burn_chance(*new, w.draw(layout)).mean()
                out.writerow([number, m + args.name, none, b, 100 * (1 - b / none), secs, n])
            f.flush()
            print(f"[{i + 1}/{args.n}]", flush=True)
