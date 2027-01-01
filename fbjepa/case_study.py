"""case_study.py - Smokehouse Creek case study (Research Plan step 7, hypothesis H4).

What it does, in plain words:
  1. Gets the REAL ground elevation of a 64 x 64 patch (50 ft cells, about 1 km wide)
     centred on the reported Smokehouse Creek ignition point, from the USGS 3D
     Elevation Program (3DEP). The download is saved, so it only happens once.
  2. Builds that patch in SimFire with the Feb 26, 2024 weather: wind from the west
     (it pushes the fire east), very dry fuel. Wind speed is capped at 20 mph by
     default, because the models never saw faster wind in training (the real
     sustained wind was 25-39 mph; run --wind-speed 35 --tag w35 as a stress test).
  3. SimFire's fuel map is the same random "chaparral" generator used for training,
     so we repeat everything on --fuel-seeds different fuel maps and report the
     average, instead of picking one lucky map.
  4. Each method plans fuel breaks; SimFire burns every layout for 30 minutes; we
     record the burned area, the reduction compared with no breaks, and acres saved.

Limits we state on the poster: real terrain and weather, but simulated fuel, a small
patch and only the first 30 minutes; it is a demonstration, not a claim about what
would have happened in 2024.

Usage on the PC (needs SimFire and internet once for the elevation):
    python case_study.py --jepa runs/jepa_r3_s0/best.pt,runs/jepa_r3_s1/best.pt,runs/jepa_r3_s2/best.pt
Results go to results/case_smokehouse.csv (resumable) and figures/smokehouse_case.png.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import torch

from common import GRID, make_observation, pick_device
from layouts import render, rule_of_thumb
from planner import EnsembleScorer, JepaScorer, SimScorer, cem_plan

# Reported ignition point: about 1 mile north of Stinnett, TX (35 deg 50' 52" N,
# 101 deg 25' 57" W), around 2:20 PM CST on Feb 26, 2024.
IGN_LAT = 35 + 50 / 60 + 52 / 3600
IGN_LON = -(101 + 25 / 60 + 57 / 3600)
CELL_FT = 50.0                               # same cell size as the training data
ACRES_PER_CELL = CELL_FT ** 2 / 43560.0      # 1 acre = 43,560 square feet
IGNITION = (GRID // 2, GRID // 2)            # (x, y): ignition in the middle of the patch
USGS = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/getSamples"

p = argparse.ArgumentParser()
p.add_argument("--jepa", required=True)                  # best.pt, or several joined by commas
p.add_argument("--methods", default="none,rule,jepa,jepa_check,sim")
p.add_argument("--fuel-seeds", type=int, default=20)     # how many random fuel maps
p.add_argument("--wind-speed", type=float, default=20.0)  # mph (training range was 0-20)
p.add_argument("--wind-dir", type=float, default=90.0)   # 90 = pushes the fire east (wind FROM the west)
p.add_argument("--moisture", type=float, default=0.04)   # 4% dead fuel moisture (humidity was 12-18%)
p.add_argument("--check-k", type=int, default=20)
p.add_argument("--tag", default="")                      # e.g. w35, added to the method names
p.add_argument("--dem", default="../data/smokehouse_dem.npy")
p.add_argument("--out", default=None)                   # default results/case_smokehouse[_tag].csv
args = p.parse_args()
if args.out is None:                                     # a stress test gets its own file, so its
    args.out = f"results/case_smokehouse{'_' + args.tag if args.tag else ''}.csv"  # "none" rows stay apart


def fetch_dem():
    """Ask the USGS for the elevation (in metres) at the centre of every cell; return feet.

    Row 0 is the north edge and column 0 the west edge, like a map, so "up" on the
    grid is north. That matters because the wind direction uses the same picture.
    """
    m_per_deg_lat = 111_320.0                                         # metres per degree north
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(IGN_LAT))       # shrinks away from the equator
    offsets = (np.arange(GRID) - (GRID - 1) / 2) * CELL_FT * 0.3048   # cell centres, metres from the middle
    points = [[IGN_LON + dx / m_per_deg_lon, IGN_LAT - dy / m_per_deg_lat]  # minus: rows go south
              for dy in offsets for dx in offsets]
    values = []
    for i in range(0, len(points), 250):                              # 250 points per request
        geometry = {"points": points[i:i + 250], "spatialReference": {"wkid": 4326}}
        body = urllib.parse.urlencode({
            "geometry": json.dumps(geometry), "geometryType": "esriGeometryMultipoint",
            "returnFirstValueOnly": "true", "interpolation": "RSP_BilinearInterpolation",
            "f": "json"}).encode()
        for attempt in range(6):                     # the USGS server sometimes times out (504):
            try:                                     # wait and ask again, longer each time
                with urllib.request.urlopen(urllib.request.Request(USGS, data=body),
                                            timeout=120) as r:
                    reply = json.load(r)
                if "samples" in reply:
                    break
                print(f"  no samples in reply ({str(reply)[:120]}), retrying", flush=True)
            except Exception as e:                   # timeouts, 5xx errors, dropped connections
                print(f"  {e}, retrying in {10 * (attempt + 1)} s", flush=True)
            time.sleep(10 * (attempt + 1))
        else:
            sys.exit("USGS elevation service kept failing; try again later")
        samples = sorted(reply["samples"], key=lambda s: s["locationId"])  # back in our order
        values += [float(s["value"]) for s in samples]
        print(f"elevation: {len(values)}/{len(points)} points", flush=True)
    return np.array(values, dtype=np.float32).reshape(GRID, GRID) / 0.3048   # metres -> feet


def build_sim(dem_ft, fuel_seed):
    """A SimFire patch with the real elevation, the case-study weather and a random fuel map."""
    from simfire.sim.simulation import FireSimulation
    from simfire.utils.config import Config
    config = {                                       # same settings as generate_data.py, except:
        "area": {"screen_size": [GRID, GRID], "pixel_scale": CELL_FT},
        "display": {"fire_size": 2, "control_line_size": 2, "agent_size": 4},
        "simulation": {"update_rate": 1, "runtime": "24h", "headless": True,
                       "draw_spread_graph": False, "record": False, "save_data": False,
                       "data_type": "npy", "sf_home": "./simfire_out"},
        "mitigation": {"ros_attenuation": True},
        "operational": {"seed": None, "latitude": 39.67, "longitude": -119.8,
                        "height": 4000, "width": 4000, "resolution": 30, "year": 2020},
        "terrain": {"topography": {"type": "functional", "functional": {"function": "flat"}},
                    "fuel": {"type": "functional", "functional": {
                        "function": "chaparral", "chaparral": {"seed": fuel_seed}}}},
        "fire": {"fire_initial_position": {"type": "static",
                                           "static": {"position": str(IGNITION)}},
                 "max_fire_duration": 4, "diagonal_spread": True},
        "environment": {"moisture": args.moisture},             # fixed, not random
        "wind": {"function": "simple",
                 "simple": {"speed": args.wind_speed, "direction": args.wind_dir}},
    }
    cfg = Config(config_dict=config)
    # SimFire has no "use my own elevation" option, so we build it with flat ground and
    # then swap in the real elevation before the simulation is created. SimFire reads
    # this layer every time it resets, so every fire uses the real terrain.
    cfg.terrain.topography_layer.data = dem_ft[:, :, None].astype(np.float64)
    return FireSimulation(cfg)


def main():
    import generate_data as gd                       # our data script (repo root), for run_fire
    device = pick_device()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    if not os.path.exists(args.dem):
        np.save(args.dem, fetch_dem())
    dem = np.load(args.dem)
    print(f"elevation: {dem.min():.0f}-{dem.max():.0f} ft (relief {dem.max() - dem.min():.0f} ft)")

    from models import Readout, load_jepa
    members = []
    for path in args.jepa.split(","):                # one model, or an ensemble
        jepa = load_jepa(path, device)
        head = Readout().to(device).eval()
        head.load_state_dict(torch.load(os.path.join(os.path.dirname(path), "readout.pt"),
                                        map_location=device)["model"])
        members.append(JepaScorer(jepa, head, device))
    scorer = members[0] if len(members) == 1 else EnsembleScorer(members)
    label = "ens" if len(members) > 1 else "single"

    fields = ["fuel_seed", "method", "burned", "no_break_burned", "reduction_pct",
              "acres_saved", "plan_seconds", "wind_speed", "wind_dir", "moisture"]
    done = set()
    if os.path.exists(args.out):                     # resume: skip finished (seed, method) pairs
        with open(args.out) as f:
            done = {(int(r["fuel_seed"]), r["method"]) for r in csv.DictReader(f)}
    f = open(args.out, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=fields)
    if not done:
        writer.writeheader()

    def name_of(m):
        """Method name in the CSV, e.g. jepa[ens], jepa[ens_w35], sim[w35], none."""
        if m == "none":
            return m
        if m.startswith("jepa"):
            return f"{m}[{label}{'_' + args.tag if args.tag else ''}]"
        return f"{m}[{args.tag}]" if args.tag else m

    methods = args.methods.split(",")
    elev_t = torch.from_numpy(dem.astype(np.float32))[None]  # (1, 64, 64), feet
    for seed in range(args.fuel_seeds):
        todo = [m for m in methods if (seed, name_of(m)) not in done]
        if not todo:
            continue
        sim = build_sim(dem, seed)
        frames, none_burned = gd.run_fire(sim, np.zeros((GRID, GRID), dtype=bool))
        frames0 = torch.from_numpy(frames[:1].astype(np.int64))[None]   # (1, 1, 64, 64) minute 0
        obs0 = make_observation(frames0, elev_t, torch.tensor([args.wind_speed]),
                                torch.tensor([args.wind_dir]), torch.tensor([args.moisture]))
        for m in todo:
            t0 = time.time()
            if m == "none":
                mask = torch.zeros(GRID, GRID)
            elif m == "rule":
                mask = render(rule_of_thumb(IGNITION, args.wind_dir), IGNITION)[0]
            elif m == "jepa":
                mask = cem_plan(scorer, obs0, IGNITION, seed=seed)[0]
            elif m == "jepa_check":                  # JEPA screens, SimFire checks its top few
                top = cem_plan(scorer, obs0, IGNITION, seed=seed, top_k=args.check_k)[4]
                burns = [gd.run_fire(sim, t.numpy() > 0.5)[1] for t in top]
                mask = top[int(np.argmin(burns))]
            elif m == "sim":                         # the slow simulator planner (about 2 min)
                mask = cem_plan(SimScorer(sim), obs0, IGNITION, seed=seed)[0]
            secs = time.time() - t0
            burned = gd.run_fire(sim, mask.numpy() > 0.5)[1]
            name = name_of(m)
            writer.writerow({"fuel_seed": seed, "method": name, "burned": burned,
                             "no_break_burned": none_burned,
                             "reduction_pct": 100.0 * (none_burned - burned) / max(none_burned, 1),
                             "acres_saved": (none_burned - burned) * ACRES_PER_CELL,
                             "plan_seconds": secs, "wind_speed": args.wind_speed,
                             "wind_dir": args.wind_dir, "moisture": args.moisture})
            f.flush()
            if seed == 0:                            # keep fuel map 0's layouts for the picture
                np.save(f"results/case_mask_{name}.npy", mask.numpy())
        print(f"[fuel map {seed + 1}/{args.fuel_seeds}] {', '.join(todo)}", flush=True)
    f.close()
    summarize()
    draw(dem)


def summarize():
    """Print mean reduction, a 95% bootstrap CI over fuel maps, acres saved and planning time."""
    import pandas as pd
    df = pd.read_csv(args.out)
    df = df[pd.to_numeric(df["burned"], errors="coerce").notna()]   # drop stray header rows
    for c in ["reduction_pct", "acres_saved", "plan_seconds", "no_break_burned"]:
        df[c] = df[c].astype(float)
    rng = np.random.default_rng(0)
    print(f"\nSmokehouse Creek patch, {df['fuel_seed'].nunique()} fuel maps; no breaks burns "
          f"{df['no_break_burned'].mean() * ACRES_PER_CELL:.0f} acres on average in 30 minutes")
    print(f"{'method':22s} {'reduction %':>12s} {'95% CI':>17s} {'acres saved':>12s} {'plan s':>8s}")
    for m, g in df.groupby("method"):
        x = g["reduction_pct"].to_numpy()
        lo, hi = np.percentile(rng.choice(x, (10000, len(x))).mean(1), [2.5, 97.5])
        print(f"{m:22s} {x.mean():12.1f}   [{lo:6.1f}, {hi:6.1f}] "
              f"{g['acres_saved'].mean():12.1f} {g['plan_seconds'].mean():8.2f}")


def draw(dem):
    """Picture for the poster: real elevation, ignition, and each method's fuel breaks (fuel map 0)."""
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(glob.glob("results/case_mask_*.npy"))
    files = [p for p in files if "none" not in p]
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(3.2 * len(files), 3.6), squeeze=False)
    for ax, path in zip(axes[0], files):
        ax.imshow(dem, cmap="terrain")                          # real elevation, north up
        mask = np.load(path)
        ax.imshow(np.ma.masked_where(mask < 0.5, mask), cmap="gray_r", vmin=0, vmax=1)
        ax.plot(*IGNITION, marker="*", color="red", ms=12)      # ignition point
        ax.set_title(os.path.basename(path)[10:-4], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Smokehouse Creek ignition patch (north up, wind from the west)", fontsize=10)
    fig.tight_layout()
    fig.savefig("figures/smokehouse_case.png", dpi=200)
    print("saved figures/smokehouse_case.png")


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root
    main()
