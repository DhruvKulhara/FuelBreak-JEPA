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

Usage: python make_real.py     (needs internet; writes real_maps.npz, which is saved in git)
"""
import io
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
    with urllib.request.urlopen(url, timeout=120) as r:
        return tifffile.imread(io.BytesIO(r.read()))


def main():
    to_map = Transformer.from_crs(4326, 5070, always_xy=True)
    rows = {k: [] for k in ("height", "fuel13", "moisture", "wind_speed", "wind_dir", "region", "lat", "lon")}
    for r, (name, (lat, lon)) in enumerate(REGIONS.items()):
        cx, cy = to_map.transform(lon, lat)
        x, y = (int(o + 30 * round((c - SIDE * 15 - o) / 30)) for c, o in ((cx, X0), (cy, Y0)))
        fuel, elev = download(FUEL, x, y), download(ELEV, x, y)
        rng, taken, tried = np.random.default_rng([2026, r]), [], 0
        while len(taken) < PER_REGION and tried < 5000:
            tried += 1
            i, j = rng.integers(0, SIDE - w.GRID, 2)
            weather = rng.uniform(0.04, 0.10), rng.uniform(3, 12), rng.uniform(0, 360)
            f, h = fuel[i:i + w.GRID, j:j + w.GRID], elev[i:i + w.GRID, j:j + w.GRID]
            can_burn = (f >= 1) & (f <= 13)
            common = sum((f == k).mean() >= 0.10 for k in range(1, 14))
            if can_burn.mean() < 0.95 or common < 2 or h.min() < -100:
                continue
            if any(abs(i - a) < w.GRID and abs(j - b) < w.GRID for a, b in taken):
                continue
            new = {"height": h / 0.3048, "fuel13": np.where(can_burn, f, 0).astype(np.int8)}
            new.update(zip(("moisture", "wind_speed", "wind_dir"), weather))
            land = w.real_land(new, 0)
            if w.burn_chance(*w.make_fires(land, 64, seed=9), np.zeros((w.GRID, w.GRID), bool)).mean() < 0.10:
                continue
            taken.append((i, j))
            la = to_map.transform(x + 30 * (j + 32), y + 30 * (SIDE - i - 32), direction="INVERSE")
            new.update(region=name, lat=la[1], lon=la[0])
            for k in rows:
                rows[k].append(new[k])
        print(f"{name}: {len(taken)} patches from {tried} tries", flush=True)
    np.savez_compressed("real_maps.npz", **{k: np.array(v, np.float32 if k == "height" else None) for k, v in rows.items()})


if __name__ == "__main__":
    main()
