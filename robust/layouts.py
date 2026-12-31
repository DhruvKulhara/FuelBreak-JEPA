"""layouts.py - ways to place the segments without any search: random, and simple rules.

A layout is an (SEGMENTS, 3) table of whole numbers: x, y (left or top end) and d (0 right, 1 down).
Every rule uses the same budget as the planners.
"""
import numpy as np

from world import GRID, HARD, SEG_LEN, SEGMENTS


def random_layout(rng):
    d = rng.integers(0, 2, SEGMENTS)
    along, across = rng.integers(0, GRID - SEG_LEN + 1, SEGMENTS), rng.integers(0, GRID, SEGMENTS)
    return np.stack([np.where(d == 0, along, across), np.where(d == 0, across, along), d], axis=1)


def line(position, d, start=2, pieces=4):
    """A long straight line made of several segments end to end."""
    along = [start + SEG_LEN * i for i in range(pieces)]
    return [(a, position, 0) if d == 0 else (position, a, 1) for a in along]


def cross(cx=32, cy=32):
    """One line each way: cuts the map into 4 rooms, so a fire is mostly kept in one."""
    return np.array(line(cy, 0) + line(cx, 1))


def two_lines(land, first=21, second=42):
    """Two lines across the usual wind."""
    blows_up_or_down = abs(np.cos(np.radians(land["wind_dir"]))) > 0.707
    d = 0 if blows_up_or_down else 1
    return np.array(line(first, d) + line(second, d))


def grid_2x1(land):
    """Two shorter lines across the wind plus one along it (3 + 3 + 2 segments)."""
    d = 0 if abs(np.cos(np.radians(land["wind_dir"]))) > 0.707 else 1
    return np.array(line(21, d, 9, 3) + line(42, d, 9, 3) + line(32, 1 - d, 17, 2))


def lines(across, along, land):
    """Full-length lines at these positions: `across` the usual wind and `along` it."""
    d = 0 if abs(np.cos(np.radians(land["wind_dir"]))) > 0.707 else 1
    return np.array(sum([line(a, d) for a in across] + [line(a, 1 - d) for a in along], []))


def rules(land):
    if HARD:                                             # 16 segments = 4 full lines
        return {"grid_2x2": lines((21, 42), (21, 42), land), "grid_wide": lines((18, 45), (18, 45), land),
                "grid_3x1": lines((16, 32, 48), (32,), land), "four_lines": lines((12, 25, 38, 51), (), land)}
    return {"cross": cross(), "two_lines": two_lines(land), "grid_2x1": grid_2x1(land)}
