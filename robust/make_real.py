"""make_real.py - cut 64 x 64 patches of REAL ground out of the government's LANDFIRE maps.

LANDFIRE maps the whole US with 30 m cells. 30 m is 98.4 ft, so one LANDFIRE cell becomes
one of our 100 ft cells and nothing has to be resized. For each of 12 fire-prone regions
we download one 30 km square of
  - FBFM13 (LF2024): the 13 standard fire-behaviour fuel types, plus ground that can't burn
  - elevation (LF2020), metres
and take 5 random patches from it. A patch is kept if it passes these rules, which look only
at the ground and at fires WITHOUT breaks, never at how well any planner does:
  - at most 5% of it can't burn, and at least 2 fuel types cover 10% or more each
  - fires without breaks burn at least 10% of it on average (else there is nothing to plan)
  - it doesn't overlap a patch we already took
Real: fuel and elevation. Made up: the weather, drawn exactly like in make_landscape.

Three sets, whose squares never overlap:
  practice  the 12 regions above, 60 patches (real_maps.npz). Used while we were still changing things.
  test      20 random places in the western half of the US, 100 patches (real_test.npz), for the final test
  train     60 more random places, 100 patches each, to train on (../data_real, too big for git)
Training patches may overlap each other, and skip the 10% burn rule to save time.

Usage: python make_real.py --set train     (needs internet)
"""
import argparse
import io
import os
import time
import urllib.request

import numpy as np
import tifffile
from pyproj import Transformer

import world as w

SITE = "https://lfps.usgs.gov/arcgis/rest/services/"
FUEL = "Landfire_LF2024/LF2024_FBFM13_CONUS"
ELEV = "Landfire_Topo/LF2020_Elev_CONUS"
SIDE, PER_REGION = 1000, 5                 # cells per side of the square; patches per region
X0, Y0 = -2362395, 221265                  # corner of LANDFIRE's grid, so our cells line up with it
REGIONS = {                                # centre of each square (latitude, longitude)
    "Texas Panhandle": (35.85, -101.43), "Texas Hill Country": (30.30, -99.20),
    "Southern California": (33.30, -116.80), "Sierra Nevada foothills": (38.40, -120.60),
    "Northern California": (40.60, -122.70), "Central Arizona": (34.20, -111.50),
    "Southern New Mexico": (33.40, -105.60), "Colorado Front Range": (40.30, -105.35),
    "Utah": (39.60, -111.60), "Eastern Oregon": (44.30, -119.00),
    "Central Idaho": (43.90, -115.70), "Eastern Washington": (47.90, -119.90)}


def download(layer, x, y):
    """One SIDE x SIDE square whose lower left corner is (x, y), in LANDFIRE's own map units."""
    size = SIDE * 30
    url = (f"{SITE}{layer}/ImageServer/exportImage?bbox={x},{y},{x + size},{y + size}&bboxSR=5070&imageSR=5070"
           f"&size={SIDE},{SIDE}&format=tiff&pixelType=S16&interpolation=RSP_NearestNeighbor&f=image")
    for attempt in range(5):                             # the site is sometimes busy: wait, then ask again
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return tifffile.imread(io.BytesIO(r.read()))
        except Exception as e:
            print(f"  {e}; trying again", flush=True)
            time.sleep(10 * (attempt + 1))
    raise SystemExit("LANDFIRE is not answering. Run the same command again later.")


TO_MAP = Transformer.from_crs(4326, 5070, always_xy=True)


def corner(lat, lon):
    """Lower left corner of the square centred on this place, on LANDFIRE's grid."""
    cx, cy = TO_MAP.transform(lon, lat)
    return [int(o + 30 * round((c - SIDE * 15 - o) / 30)) for c, o in ((cx, X0), (cy, Y0))]


def cut(name, x, y, rng, want, tries, strict=True):
    """Download one square and take up to `want` random patches that pass the rules."""
    fuel, elev = download(FUEL, x, y), download(ELEV, x, y)
    rows, taken, tried = [], [], 0
    while len(taken) < want and tried < tries:
        tried += 1
        i, j = rng.integers(0, SIDE - w.GRID, 2)
        weather = rng.uniform(0.04, 0.10), rng.uniform(3, 12), rng.uniform(0, 360)
        f, h = fuel[i:i + w.GRID, j:j + w.GRID], elev[i:i + w.GRID, j:j + w.GRID]
        can_burn = (f >= 1) & (f <= 13)
        common = sum((f == k).mean() >= 0.10 for k in range(1, 14))
        if can_burn.mean() < 0.95 or common < 2 or h.min() < -100:
            continue
        if strict and any(abs(i - a) < w.GRID and abs(j - b) < w.GRID for a, b in taken):
            continue
        new = {"height": h / 0.3048, "fuel13": np.where(can_burn, f, 0).astype(np.int8)}
        new.update(zip(("moisture", "wind_speed", "wind_dir"), weather))
        if strict:
            fires = w.make_fires(w.real_land(new, 0), 64, seed=9)
            if w.burn_chance(*fires, np.zeros((w.GRID, w.GRID), bool)).mean() < 0.10:
                continue
        taken.append((i, j))
        lon, lat = TO_MAP.transform(x + 30 * (j + 32), y + 30 * (SIDE - i - 32), direction="INVERSE")
        rows.append({**new, "region": name, "lat": lat, "lon": lon})
    print(f"{name}: {len(taken)} patches from {tried} tries", flush=True)
    return rows


def save(path, rows):
    np.savez_compressed(path, **{k: np.array([r[k] for r in rows], np.float32 if k == "height" else None) for k in rows[0]})


def random_squares(seed, avoid):
    """Endless random squares in the western US that stay clear of every square in `avoid`."""
    rng = np.random.default_rng(seed)
    while True:
        x, y = corner(rng.uniform(29, 49), rng.uniform(-124, -98))
        if all(max(abs(x - a), abs(y - b)) >= SIDE * 30 + 5000 for a, b in avoid):   # 5 km of space between
            yield x, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=["practice", "test", "train"], required=True)
    p.add_argument("--places", type=int, default=60)     # train only
    args = p.parse_args()
    practice = [corner(*c) for c in REGIONS.values()]
    if args.set == "practice":
        save("real_maps.npz", [r for k, (name, (x, y)) in enumerate(zip(REGIONS, practice))
                               for r in cut(name, x, y, np.random.default_rng([2026, k]), PER_REGION, 5000)])
    elif args.set == "test":
        rows, used = [], []
        for k, (x, y) in enumerate(random_squares(77, practice)):
            if any(max(abs(x - a), abs(y - b)) < SIDE * 30 + 5000 for a, b in used):
                continue
            new = cut(f"place {len(used) + 1}", x, y, np.random.default_rng([2027, k]), PER_REGION, 300)
            if len(new) == PER_REGION:                   # sea, farmland and cities give too few patches
                rows, used = rows + new, used + [(x, y)]
            if len(used) == 20:
                break
        save("real_test.npz", rows)
    else:
        d = np.load("real_test.npz")                     # stay clear of every test patch as well
        cx, cy = TO_MAP.transform(d["lon"], d["lat"])
        os.makedirs("../data_real/squares", exist_ok=True)
        files = []
        for k, (x, y) in enumerate(random_squares(78, practice)):
            near = (cx > x - 5000) & (cx < x + SIDE * 30 + 5000) & (cy > y - 5000) & (cy < y + SIDE * 30 + 5000)
            if near.any():
                continue
            path = f"../data_real/squares/{k:04d}.npz"
            if os.path.exists(path + ".skip"):
                continue
            if not os.path.exists(path):                 # a stopped run continues here
                rows = cut(f"square {k}", x, y, np.random.default_rng([2028, k]), 100, 3000, strict=False)
                if len(rows) < 100:
                    open(path + ".skip", "w").close()
                    rows = None
                else:
                    save(path + ".tmp.npz", rows)
                    os.rename(path + ".tmp.npz", path)
            if os.path.exists(path):
                files.append(path)
            if len(files) == args.places:
                break
        for key in ("height", "fuel13", "moisture", "wind_speed", "wind_dir"):
            np.save(f"../data_real/{key}.npy", np.concatenate([np.load(f)[key] for f in files]))
        print(f"{100 * len(files)} real training landscapes saved", flush=True)


if __name__ == "__main__":
    main()
