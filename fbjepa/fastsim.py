"""fastsim.py - SimFire's fire-spread rules, rewritten so they run hundreds of times faster.

Why: SimFire keeps every burning cell as a Python object and recomputes
Rothermel's equation for it every minute, so one 30-minute fire takes about
half a second. But in our setup nothing in that equation changes during a fire:
the speed from a cell to its neighbour depends only on the ground, fuel, wind
and moisture. So we compute it ONCE per landscape for all 8 directions
(speed_table), using SimFire's own equation, and then only do the bookkeeping,
compiled to machine code by numba (spread).

It copies SimFire's rules exactly, including two quirks:
  - if several burning cells reach the same neighbour in one minute, only the LAST one
    in SimFire's list counts (it overwrites, it does not add or take the maximum);
  - a fire line subtracts 980 ft/min from the speed, so a very fast fire crosses it.
check_fastsim.py compares it with SimFire cell by cell.
"""
import numpy as np
from numba import njit

LINE_DROP = 980.0                                        # SimFire's RoSAttenuation.FIRELINE, ft/min
# the 8 neighbours, as (dx, dy)
DX = np.array([1, 1, 0, -1, -1, -1, 0, 1])
DY = np.array([0, 1, 1, 1, 0, -1, -1, -1])


def speed_table(sim):
    """Speed (ft/min) of fire ENTERING each cell from each of 8 directions: (8, H, W) array.

    Entry [k, y, x] is for fire that moves by (DX[k], DY[k]) and arrives at (x, y).
    """
    from simfire.world.rothermel import compute_rate_of_spread
    fm = sim.fire_manager
    H, W = sim.fire_map.shape
    ys, xs = (a.ravel() for a in np.mgrid[0:H, 0:W])
    f32 = lambda v: np.asarray(v, dtype=np.float32)      # SimFire computes in 32-bit numbers
    fuels = [fm.terrain.fuels[y, x] for y, x in zip(ys, xs)]
    fuel = [f32([getattr(f, name) for f in fuels]) for name in ("w_0", "delta", "M_x", "sigma")]
    n, p = len(xs), fm.fuel_particle
    const = [np.full(n, v, np.float32) for v in (p.h, p.S_T, p.S_e, p.p_p, fm.environment.M_f)]
    place = [f32(a[ys, xs]) for a in (fm.U, fm.U_dir, fm.slope_mag, fm.slope_dir)]
    out = [compute_rate_of_spread(f32(xs - dx), f32(ys - dy), f32(xs), f32(ys),
                                  *fuel, *const, *place).reshape(H, W) for dx, dy in zip(DX, DY)]
    return np.stack(out) * fm.update_rate


@njit(cache=True)
def spread(speed, mask, ix, iy, minutes, cell_ft=50.0, max_dur=4):
    """Burn one fire. Returns, per cell, the minute it caught fire (0 = ignition, -1 = never).

    speed: speed_table(...), mask: (H, W) bool fire lines, (ix, iy): ignition cell.
    """
    _, H, W = speed.shape
    when = np.full((H, W), -1, np.int16)                 # minute each cell caught fire
    heat = np.zeros((H, W))                              # feet the fire has advanced into each cell
    rate = np.zeros((H, W))                              # this minute's speed into each cell
    seen = np.full((H, W), -1, np.int32)                 # last minute in which a cell was reached
    qx = np.empty(H * W, np.int32)                       # burning cells, oldest first (SimFire's list)
    qy = np.empty(H * W, np.int32)
    qx[0], qy[0], when[iy, ix] = ix, iy, 0
    head, tail = 0, 1                                    # the burning ones are qx[head:tail]
    for t in range(1, minutes + 1):
        # cells burn for max_dur updates and then go out; they leave from the front of the list
        while head < tail and t - 1 - when[qy[head], qx[head]] >= max_dur:
            head += 1
        if head == tail:
            break
        y0, y1, x0, x1 = H, -1, W, -1                    # box around the cells reached this minute
        for i in range(head, tail):
            for k in range(8):
                x, y = qx[i] + DX[k], qy[i] + DY[k]
                if 0 <= x < W and 0 <= y < H and when[y, x] < 0:
                    rate[y, x] = speed[k, y, x]          # later cells overwrite earlier ones
                    seen[y, x] = t
                    y0, y1, x0, x1 = min(y0, y), max(y1, y), min(x0, x), max(x1, x)
        for y in range(y0, y1 + 1):                      # row by row: SimFire's order for new fires
            for x in range(x0, x1 + 1):
                if seen[y, x] == t:
                    heat[y, x] += rate[y, x] - (LINE_DROP if mask[y, x] else 0.0)
                    if heat[y, x] > cell_ft:
                        when[y, x] = t
                        qx[tail], qy[tail] = x, y
                        tail += 1
        # a fire line loses 980 ft every minute in SimFire, even before the fire gets there
        for y in range(H):
            for x in range(W):
                if mask[y, x] and seen[y, x] != t:
                    heat[y, x] -= LINE_DROP
    return when


def burned_cells(speed, mask, ignition, minutes=30):
    """Cells burning or burned at the end: the same number simfire_tools.burn returns."""
    return int((spread(speed, np.asarray(mask) > 0.5, ignition[0], ignition[1], minutes) >= 0).sum())
