"""layouts.py - fuel-break layouts: how they are described, drawn, and chosen by simple rules.

A layout is SEGMENTS (=4) straight lines, each SEG_LEN (=15) cells long,
the same budget as in our training data. One segment is described by three
whole numbers:
    ox, oy   where it starts, relative to the ignition point (-12..12 each)
    d        which way it runs: 0 right, 1 down, 2 down-right diagonal, 3 up-right diagonal
So a layout is a (4, 3) table of numbers, and the planner searches over these.
"""
import numpy as np
import torch

from common import DIRECTIONS, GRID, NEAR, SEG_LEN, SEGMENTS, downwind_vector

_DIRS = torch.tensor(DIRECTIONS)                         # (4, 2) steps (dx, dy)


def render(params, ignition):
    """Draw many layouts at once.

    params:   (S, SEGMENTS, 3) integer tensor of (ox, oy, d) per segment
    ignition: (x, y) of the ignition point
    returns:  (S, 64, 64) float tensor, 1 = fuel break
    Cells that fall off the map are dropped, and the ignition cell is never
    covered (the same rules as generate_data.py's random_breaks).
    """
    S = params.shape[0]
    k = torch.arange(SEG_LEN)                            # 0, 1, ..., 14 = steps along a segment
    step = _DIRS[params[..., 2]]                         # (S, 4, 2) direction of each segment
    x = ignition[0] + params[..., 0, None] + k * step[..., 0, None]   # (S, 4, 15)
    y = ignition[1] + params[..., 1, None] + k * step[..., 1, None]
    inside = (x >= 0) & (x < GRID) & (y >= 0) & (y < GRID)
    layout = torch.arange(S)[:, None, None].expand_as(x)  # which layout each cell belongs to
    mask = torch.zeros(S, GRID, GRID)
    mask[layout[inside], y[inside], x[inside]] = 1.0     # rows = y, columns = x
    mask[:, ignition[1], ignition[0]] = 0.0
    return mask


def random_params(rng, n=1):
    """Random layouts drawn exactly like the training data (random placement baseline)."""
    off = rng.integers(-NEAR, NEAR + 1, size=(n, SEGMENTS, 2))
    d = rng.integers(len(DIRECTIONS), size=(n, SEGMENTS, 1))
    return torch.from_numpy(np.concatenate([off, d], axis=-1))


def rule_of_thumb(ignition, wind_direction, near=2, far=5, straight=False):
    """The rule-of-thumb baseline, fixed before any experiment:

    build two lines across the wind, just downwind of the ignition point,
    one `near` cells and one `far` cells away. Each line is two segments
    end to end (30 cells), centred on the downwind axis. "Across the wind"
    = the one of our 4 directions closest to perpendicular to the wind.

    straight=True is the fairer version added later ("rule_hv"): SimFire lets fire
    spread corner to corner, so a one-cell DIAGONAL line leaks. Here the wind is
    first rounded to the nearest of 0/90/180/270 degrees, so the lines are always
    horizontal or vertical. Same budget (4 segments of 15 cells).
    """
    if straight:
        wind_direction = round(wind_direction / 90) * 90 % 360
    vx, vy = downwind_vector(wind_direction)
    # |cosine| between each direction and the wind; the smallest is most perpendicular
    cos = [abs(dx * vx + dy * vy) / np.hypot(dx, dy) for dx, dy in DIRECTIONS]
    d = int(np.argmin(cos))
    dx, dy = DIRECTIONS[d]
    rows = []
    for dist in (near, far):
        cx, cy = round(dist * vx), round(dist * vy)      # centre of the line, from the ignition
        # first segment ends at the centre, second starts there: one 30-cell line
        rows.append([cx - SEG_LEN * dx, cy - SEG_LEN * dy, d])
        rows.append([cx, cy, d])
    return torch.tensor([rows])                          # (1, 4, 3)


def box(ignition_gap):
    """A square of breaks around the ignition: the simplest use of our 4 segments.

    ignition_gap = r: two horizontal and two vertical 15-cell segments, r cells above,
    below, left and right of the ignition. For r up to 7 the sides meet at the corners,
    so nothing can slip out diagonally. It uses no model, no search and no wind. It only
    needs to know where the fire starts, which all our planners are also told.
    """
    r = ignition_gap
    return torch.tensor([[[-r, -r, 0], [-r, r, 0], [-r, -r, 1], [r, -r, 1]]])  # (1, 4, 3)
