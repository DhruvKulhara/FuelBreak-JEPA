"""world.py - the "unknown start" task: landscapes, fires, fuel breaks and their score.

The old task told the planner where the fire starts. Here the breaks are built first.
Then many possible fires are burned, each with its own random starting cell and its
own wind, and a layout's score is the AVERAGE burned area over all of them.

Changes from the old task:
  - the ground is smooth hills, not a random height in every cell
  - 5 fuel types in patches instead of chaparral everywhere
  - a fuel break fully stops fire (SimFire setting ros_attenuation = False)
  - budget: 8 straight segments of 15 cells, horizontal or vertical, anywhere on the map
The fire rules are still SimFire's. check_world.py compares the two cell by cell.

FB_TASK=hard switches to the harder version: 16 segments and 4-hour fires. With 8 segments
the simulator search is almost done after 1 second, so no faster planner can win by much.
"""
import os

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from simfire.world import presets
from simfire.world.parameters import FuelParticle
from simfire.world.rothermel import compute_rate_of_spread

GRID = 64                # 64 x 64 cells
CELL_FT = 100.0          # each 100 ft wide, so the map is about 1.2 miles across
STEP_MIN = 0.5           # simulator time step, minutes
HARD = os.environ.get("FB_TASK") == "hard"
STEPS = 480 if HARD else 240                 # 240 steps = 2 hours
SEGMENTS, SEG_LEN = 16 if HARD else 8, 15    # the budget: 8 segments = 120 cells, 2.9% of the map
EDGE = 3                 # fires start at least 3 cells from the border
WIND_SPEED_SD, WIND_DIR_SD = 2.0, 25.0  # how much each fire's wind differs from the usual wind
FUELS = [presets.Chaparral, presets.TallGrass, presets.Brush,
         presets.TimberLitterUnderstory, presets.ShortGrass]
# all 13 standard fuel types, for real maps (number 0 can't burn: water, roads, bare rock, fields)
FUELS13 = [presets.NBBarren, presets.ShortGrass, presets.GrassTimberShrubOverstory, presets.TallGrass,
           presets.Chaparral, presets.Brush, presets.DormantBrushHardwoodSlash, presets.SouthernRough,
           presets.ClosedShortNeedleTimberLitter, presets.HardwoodLongNeedlePineTimber,
           presets.TimberLitterUnderstory, presets.LightLoggingSlash, presets.MediumLoggingSlash,
           presets.HeavyLoggingSlash]
# The models only know the 5 types above, so they are shown the one that burns at the closest
# speed (flat ground, 7% moisture, 7.5 mph wind). The simulator always burns the true type.
CLOSEST = np.array([3, 4, 2, 1, 0, 2, 4, 4, 3, 3, 3, 3, 2, 2])
TRUE_TYPE = np.array([4, 3, 5, 10, 1])       # the other way round: our 5 types as standard numbers
# the 8 neighbours, as (dx, dy)
DX = np.array([1, 1, 0, -1, -1, -1, 0, 1])
DY = np.array([0, 1, 1, 1, 0, -1, -1, -1])
# landscape numbers: each split has its own range, so they can never overlap
SPLIT_START = {"train": 0, "val": 1_000_000, "test": 2_000_000,
               "real": 10_000_000, "real_val": 10_005_800}   # real training landscapes, from make_real.py


def smooth_noise(rng, size):
    """A smooth random map from 0 to 1; `size` is roughly the width of its hills in cells."""
    z = gaussian_filter(rng.normal(size=(GRID, GRID)), size, mode="reflect")
    return (z - z.min()) / (z.max() - z.min())


def make_landscape(number):
    """One random landscape. The same number always gives the same landscape."""
    rng = np.random.default_rng(number)
    height = (0.75 * smooth_noise(rng, 8) + 0.25 * smooth_noise(rng, 3)) * rng.uniform(100, 1200)
    fuel = np.argmax([smooth_noise(rng, 5) for _ in FUELS], axis=0)   # patches of 5 fuels
    return {"number": number, "height": height, "fuel": fuel,
            "moisture": rng.uniform(0.04, 0.10),
            "wind_speed": rng.uniform(3, 12),                         # usual wind, mph
            "wind_dir": rng.uniform(0, 360)}                          # degrees


def real_land(row, number):
    """A landscape from make_real.py's file: true fuels for the simulator, closest ones for the models."""
    fuel13 = np.asarray(row["fuel13"], int)
    return {"number": 3_000_000 + number, "height": np.asarray(row["height"], np.float64),
            "fuel": CLOSEST[fuel13], "fuel13": fuel13,
            **{k: float(row[k]) for k in ("moisture", "wind_speed", "wind_dir")}}


def landscape(number):
    """Any training landscape by number: made up, or a real one from ../data_real."""
    if number < SPLIT_START["real"]:
        return make_landscape(number)
    i = number - SPLIT_START["real"]
    keys = ("height", "fuel13", "moisture", "wind_speed", "wind_dir")
    return {**real_land({k: np.load(f"../data_real/{k}.npy", mmap_mode="r")[i] for k in keys}, 0), "number": number}


def speed_table(land, wind_speed, wind_dir):
    """Feet the fire advances per step INTO each cell from each of 8 directions: (8, H, W)."""
    ys, xs = (a.ravel() for a in np.mgrid[0:GRID, 0:GRID])
    f32 = lambda v: np.asarray(v, dtype=np.float32)
    full = lambda v: np.full(GRID * GRID, v, np.float32)
    # slopes exactly as SimFire computes them
    gy, gx = np.gradient(land["height"], CELL_FT)
    slope, slope_dir = np.sqrt(gx**2 + gy**2), np.arctan2(gy, gx + 0.000001)
    real = "fuel13" in land
    kinds = np.array([[f.w_0, f.delta, f.M_x, f.sigma] for f in (FUELS13 if real else FUELS)])
    kinds = kinds[land["fuel13" if real else "fuel"].ravel()]
    p = FuelParticle()
    rest = [f32(kinds[:, i]) for i in range(4)] + [full(v) for v in (
        p.h, p.S_T, p.S_e, p.p_p, land["moisture"], wind_speed * 88, wind_dir)]   # mph -> ft/min
    rest += [f32(slope.ravel()), f32(slope_dir.ravel())]
    speed = STEP_MIN * np.stack([
        compute_rate_of_spread(f32(xs - dx), f32(ys - dy), f32(xs), f32(ys), *rest)
        .reshape(GRID, GRID) for dx, dy in zip(DX, DY)])
    if real:
        speed[:, land["fuel13"] == 0] = 0.0      # fire never enters ground that can't burn
    return speed


@njit(cache=True)
def burn(speed, breaks, ix, iy, steps=STEPS, cell_ft=CELL_FT):
    """Burn one fire. Returns the step each cell caught fire (0 = start, -1 = never)."""
    H, W = breaks.shape
    when = np.full((H, W), -1, np.int16)
    heat = np.zeros((H, W))                      # feet the fire has advanced into each cell
    rate = np.zeros((H, W))
    seen = np.full((H, W), -1, np.int32)
    qx, qy = np.empty(H * W, np.int32), np.empty(H * W, np.int32)   # active cells, oldest first
    qx[0], qy[0], when[iy, ix], n = ix, iy, 0, 1
    for t in range(1, steps + 1):
        y0, y1, x0, x1, keep = H, -1, W, -1, 0
        for i in range(n):
            useful = False
            for k in range(8):
                x, y = qx[i] + DX[k], qy[i] + DY[k]
                if 0 <= x < W and 0 <= y < H and when[y, x] < 0 and not breaks[y, x]:
                    rate[y, x], seen[y, x], useful = speed[k, y, x], t, True   # last writer wins
                    y0, y1, x0, x1 = min(y0, y), max(y1, y), min(x0, x), max(x1, x)
            if useful:                           # forget cells with nothing left to burn around them
                qx[keep], qy[keep] = qx[i], qy[i]
                keep += 1
        n = keep
        if n == 0:
            break
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if seen[y, x] == t:
                    heat[y, x] += rate[y, x]
                    if heat[y, x] > cell_ft:
                        when[y, x], qx[n], qy[n] = t, x, y
                        n += 1
    return when


def make_fires(land, n, seed):
    """n possible fires: speed tables (n, 8, H, W) and starting cells (n, 2) as (x, y)."""
    rng = np.random.default_rng([land["number"], seed])
    start = rng.integers(EDGE, GRID - EDGE, size=(n, 2))
    if "fuel13" in land:                         # real maps: a fire can't start where nothing burns
        ok = land["fuel13"][EDGE:GRID - EDGE, EDGE:GRID - EDGE]
        ys, xs = np.nonzero(ok)
        pick = rng.integers(len(xs), size=n)
        start = np.stack([xs[pick], ys[pick]], 1) + EDGE
    tables = [speed_table(land, max(1.0, land["wind_speed"] + rng.normal(0, WIND_SPEED_SD)),
                          land["wind_dir"] + rng.normal(0, WIND_DIR_SD)) for _ in range(n)]
    return np.stack(tables).astype(np.float32), start


@njit(cache=True, parallel=True)
def _burn_chance(tables, start, breaks, steps):
    """Share of the fires that burn each cell: an (H, W) map. Its mean is the layout's score.

    Fires are spread over all CPU cores (prange), so the simulator planner we compare
    against is as fast as we can make it. NUMBA_NUM_THREADS=1 limits it to one core.
    """
    n = len(start)
    burned = np.zeros((n,) + breaks.shape, np.bool_)
    for i in prange(n):
        ix, iy = start[i, 0], start[i, 1]
        b = breaks.copy()
        b[iy, ix] = False                        # a fire that starts on a break still burns that cell
        burned[i] = burn(tables[i], b, ix, iy, steps) >= 0
    out = np.zeros(breaks.shape)
    for i in range(n):
        out += burned[i]
    return out / n


@njit(cache=True, parallel=True)
def _burned_shares(tables, start, masks, steps):
    """Burned share of every (layout, fire) pair: (L, n). Same fires as burn_chance, less waiting.

    All pairs go into one list that the CPU cores share, so no core sits idle while the
    longest fire of one layout finishes. Used by the tougher simulator search (`race`).
    """
    L, n = len(masks), len(start)
    out = np.empty(L * n)
    for j in prange(L * n):
        i = j % n
        b = masks[j // n].copy()
        b[start[i, 1], start[i, 0]] = False
        out[j] = (burn(tables[i], b, start[i, 0], start[i, 1], steps) >= 0).mean()
    return out.reshape(L, n)


# numba saves compiled code on disk and would remember an old STEPS, so we hand it over each time
def burn_chance(tables, start, breaks):
    return _burn_chance(tables, start, breaks, STEPS)


def burned_shares(tables, start, masks):
    return _burned_shares(tables, start, masks, STEPS)


def draw(layout):
    """(SEGMENTS, 3) whole numbers (x, y, d) -> (H, W) True/False map. d: 0 = right, 1 = down."""
    m = np.zeros((GRID, GRID), dtype=bool)
    for x, y, d in np.asarray(layout, dtype=int):
        if d == 0:
            m[y, x:x + SEG_LEN] = True           # cells past the border are simply lost
        else:
            m[y:y + SEG_LEN, x] = True
    return m
