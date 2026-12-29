"""evaluate.py - every method proposes a layout for each held-out test scenario; SimFire scores it.

Methods (Research Plan, step 5):
  none     no fuel breaks
  random   random placement, same budget (drawn like the training data)
  rule     rule of thumb: two lines across the wind, just downwind of ignition
  rule_hv  the same rule with horizontal/vertical lines only (diagonal lines leak in SimFire)
  box      a square of breaks 5 cells around the ignition (no model, no search)
  boxes    burn 7 box sizes (1 to 7 cells) in SimFire and keep the best
  jepa     CEM planner + JEPA world model + readout head   (our method)
  pixel    CEM planner + pixel-space world model           (H3 baseline)
  sim      CEM planner + SimFire itself                    (H2 ceiling and speed reference)
  jepa_check, pixel_check   (extra, exploratory, not a pre-registered hypothesis)
           the model's CEM search screens the layouts, then SimFire checks only its
           --check-k best different layouts and the best of those is chosen

Usage on the PC (needs SimFire):
  # fast methods + model planners, on the GPU, one process:
  python evaluate.py --data ../data --n 300 --methods none,random,rule,jepa,pixel \
      --jepa runs/jepa_s0/best.pt --pixel runs/pixel_s0/best.pt --out results/eval_s0.csv
  # the slow simulator planner, spread over CPU cores:
  python evaluate.py --data ../data --n 300 --methods sim --workers 12 --out results/eval_sim.csv

Results are appended one row at a time, so a stopped run continues where it left off.
"""
import argparse
import csv
import os
import re
import time
import multiprocessing

import numpy as np
import torch

from common import pick_device
from data import FireData
from layouts import box, random_params, render, rule_of_thumb
from planner import EnsembleScorer, JepaScorer, PixelScorer, SimScorer, cem_plan

p = argparse.ArgumentParser()
p.add_argument("--data", default="../data")
p.add_argument("--split", default="test")
p.add_argument("--n", type=int, default=300)                 # number of test scenarios
p.add_argument("--methods", default="none,random,rule,jepa")
p.add_argument("--jepa", default=None)                       # path to JEPA best.pt (readout.pt beside it);
#                                                              several paths joined by commas = an ensemble
p.add_argument("--pixel", default=None)                      # path to pixel model best.pt (commas = ensemble)
p.add_argument("--out", default="results/eval.csv")
p.add_argument("--workers", type=int, default=1)             # only for none/random/rule/sim
p.add_argument("--pop", type=int, default=100)               # CEM settings, the same for every planner
p.add_argument("--elites", type=int, default=10)
p.add_argument("--iters", type=int, default=6)
p.add_argument("--check-k", type=int, default=10)            # layouts SimFire checks for *_check
p.add_argument("--tag", default="")                          # extra label, e.g. k20, so analyze.py keeps
#                                                              this setting apart from the default one
p.add_argument("--device", default=None)                     # e.g. cpu, to time the JEPA on a CPU
args = p.parse_args()

FIELDS = ["landscape_id", "method", "run", "burned", "no_break_burned", "reduction_pct",
          "plan_seconds", "n_evals", "predicted_cells"]
data = FireData(args.data, args.split)
rows = list(range(min(args.n, data.n_landscapes)))          # the first n test landscapes
methods = args.methods.split(",")


def label(run):
    """Put --tag before the seed: runs/jepa_r2_s0 + tag k20 -> runs/jepa_r2_k20_s0."""
    if not args.tag:
        return run
    m = re.search(r"_s\d+$", run)
    return run[:m.start()] + "_" + args.tag + m.group() if m else run + "_" + args.tag


def start_obs(row):
    return data.start_obs(torch.tensor([row]), torch.device("cpu"))  # (1, 1, 6, 64, 64)


def run_methods(row, methods, scorers):
    """Evaluate the given methods on one test landscape; return result rows."""
    from simfire_tools import burn, rebuild                  # SimFire is needed from here on
    lid = int(data.land_id[row])
    sim, ignition, none_burned = rebuild(lid)
    saved = int(data.burned[data.land_index_of_first_fire([row])][0])
    assert none_burned == saved, f"landscape {lid}: rebuilt fire differs from the saved one"
    obs0 = start_obs(row)
    out = []
    for m in methods:
        t0, evals, pred, run = time.time(), 0, "", ""
        if m == "none":
            mask = torch.zeros(64, 64)
        elif m == "random":
            mask = render(random_params(np.random.default_rng(lid)), ignition)[0]
        elif m == "rule":
            mask = render(rule_of_thumb(ignition, float(data.wind_dir[row])), ignition)[0]
        elif m == "rule_hv":                                 # rule with straight lines only
            mask = render(rule_of_thumb(ignition, float(data.wind_dir[row]), straight=True),
                          ignition)[0]
        elif m == "box":                                     # size 5 was picked on validation fires
            mask = render(box(5), ignition)[0]
        elif m == "boxes":
            tries = [render(box(r), ignition)[0] for r in range(1, 8)]
            mask = tries[int(np.argmin([burn(sim, t.numpy()) for t in tries]))]
        elif m.endswith("_check"):                           # model screens, SimFire checks the top few
            base = m[:-len("_check")]
            mask, pred, evals, _, top = cem_plan(scorers[base][0], obs0, ignition, seed=lid,
                                                 pop=args.pop, elites=args.elites,
                                                 iters=args.iters, top_k=args.check_k)
            burns = [burn(sim, t.numpy()) for t in top]      # these SimFire runs count as planning time
            mask = top[int(np.argmin(burns))]
            run = scorers[base][1]
        else:                                                # a CEM planner
            scorer = SimScorer(sim) if m == "sim" else scorers[m][0]
            run = "simfire" if m == "sim" else scorers[m][1]
            mask, pred, evals, _ = cem_plan(scorer, obs0, ignition, seed=lid, pop=args.pop,
                                            elites=args.elites, iters=args.iters)
        secs = time.time() - t0                              # planning time only
        burned = burn(sim, mask.numpy())                     # the one real SimFire check
        out.append({"landscape_id": lid, "method": m, "run": run, "burned": burned,
                    "no_break_burned": none_burned,
                    "reduction_pct": 100.0 * (none_burned - burned) / none_burned,
                    "plan_seconds": secs, "n_evals": evals, "predicted_cells": pred})
    return out


def simple_job(job):
    """Pool workers can only call a function with one argument, so unpack it here."""
    row, todo = job
    return run_methods(row, todo, {})


def missing(row, wanted, done):
    """Methods in `wanted` that have no result yet for this landscape."""
    return [m for m in wanted if (int(data.land_id[row]), m) not in done]


if __name__ == "__main__":
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):                             # resume: skip what's already there
        with open(args.out) as f:
            done = {(int(r["landscape_id"]), r["method"]) for r in csv.DictReader(f)}
    f = open(args.out, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if not done:
        writer.writeheader()

    def save(result_rows):
        for r in result_rows:
            writer.writerow(r)
        f.flush()

    model_methods = [m for m in methods if m.split("_")[0] in ("jepa", "pixel")]
    todo_simple = [m for m in methods if m not in model_methods]
    if todo_simple:
        jobs = [(r, missing(r, todo_simple, done)) for r in rows]
        jobs = [j for j in jobs if j[1]]
        if args.workers > 1:                                 # several landscapes at once
            # "spawn" starts each worker as a fresh Python; forking a process that already
            # loaded PyTorch can freeze, which happened to us in testing
            with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
                for i, res in enumerate(pool.imap_unordered(simple_job, jobs), 1):
                    save(res)
                    print(f"[{i}/{len(jobs)}] landscape {res[0]['landscape_id']}", flush=True)
        else:
            for i, job in enumerate(jobs, 1):
                save(simple_job(job))
                print(f"[{i}/{len(jobs)}] {', '.join(job[1])}", flush=True)

    if model_methods:
        from models import PixelWorldModel, Readout, load_jepa
        device = torch.device(args.device) if args.device else pick_device()
        scorers = {}
        if "jepa" in model_methods or "jepa_check" in model_methods:
            members = []
            for path in args.jepa.split(","):                # one model, or several for an ensemble
                jepa = load_jepa(path, device)
                head = Readout().to(device).eval()
                head.load_state_dict(torch.load(os.path.join(os.path.dirname(path), "readout.pt"),
                                                map_location=device)["model"])
                members.append(JepaScorer(jepa, head, device))
            run = os.path.dirname(args.jepa.split(",")[0])   # e.g. runs/jepa_r2_s0
            if len(members) > 1:                             # runs/jepa_r2_s0 -> runs/jepa_r2_ens
                run = re.sub(r"_s\d+$", "", run) + "_ens"
                scorer = EnsembleScorer(members)
            else:
                scorer = members[0]
            scorers["jepa"] = (scorer, label(run))
        if "pixel" in model_methods or "pixel_check" in model_methods:
            members = []
            for path in args.pixel.split(","):               # one model, or several for an ensemble
                pix = PixelWorldModel().to(device).eval()
                pix.load_state_dict(torch.load(path, map_location=device)["model"])
                members.append(PixelScorer(pix, device))
            run = os.path.dirname(args.pixel.split(",")[0])  # e.g. runs/pixel_agg_s0
            if len(members) > 1:                             # runs/pixel_agg_s0 -> runs/pixel_agg_ens
                run = re.sub(r"_s\d+$", "", run) + "_ens"
            scorer = members[0] if len(members) == 1 else EnsembleScorer(members)
            scorers["pixel"] = (scorer, label(run))
        # one untimed warm-up plan, so GPU start-up cost isn't counted in the first scenario
        from simfire_tools import rebuild
        _, ign0, _ = rebuild(int(data.land_id[rows[0]]))
        for m in scorers:
            cem_plan(scorers[m][0], start_obs(rows[0]), ign0, iters=1)
        jobs = [(r, missing(r, model_methods, done)) for r in rows]
        jobs = [j for j in jobs if j[1]]
        for i, (r, todo) in enumerate(jobs, 1):
            save(run_methods(r, todo, scorers))
            print(f"[{i}/{len(jobs)}] {', '.join(todo)}", flush=True)
    f.close()
    print("saved", args.out)
