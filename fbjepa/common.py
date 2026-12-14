"""common.py - settings and helpers shared by every other script.

Everything that must match generate_data.py (grid size, fuel-break budget,
snapshot times) lives here, so there is only one place to change it.
"""
import random

import numpy as np
import torch

# ---- must match generate_data.py (in the repo root) ----
GRID = 64          # maps are 64 x 64 cells
FRAMES = 7         # snapshots per fire: minutes 0, 5, 10, 15, 20, 25, 30
SEGMENTS = 4       # fuel-break budget: 4 straight segments ...
SEG_LEN = 15       # ... of 15 cells each
NEAR = 12          # each segment starts within 12 cells of the ignition point
DIRECTIONS = [(1, 0), (0, 1), (1, 1), (1, -1)]  # (dx, dy): horizontal, vertical, 2 diagonals

# SimFire cell codes (simfire.enums.BurnStatus)
UNBURNED, BURNING, BURNED, FIRELINE = 0, 1, 2, 3

# picture channels made by make_observation (the JEPA encoder uses the first 2,
# its action encoder the other 4; the pixel model uses all 6)
OBS_CHANNELS = 6


def pick_device():
    """Use the NVIDIA GPU if there is one, else the Mac's GPU (MPS), else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    """Make a run repeatable: same seed -> same random numbers in all three libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def downwind_vector(wind_direction_deg):
    """Unit vector (dx, dy) on the grid that points the way the wind blows the fire.

    We checked this on our own data (check_wind.py): in SimFire, 0 deg pushes the
    fire up the map (-y), 90 deg pushes it right (+x), 180 deg down (+y).
    Grid y grows downward, like rows in an image.
    """
    rad = np.radians(wind_direction_deg)
    return np.sin(rad), -np.cos(rad)


def make_observation(frames, elevation, wind_speed, wind_dir, moisture):
    """Turn compact saved data into the 6-channel picture the models look at.

    frames:     (B, T, 64, 64) int8 SimFire cell codes
    elevation:  (B, 64, 64) float, feet
    wind_speed, wind_dir, moisture: (B,) floats
    returns:    (B, T, 6, 64, 64) float tensor

    Channels: 0 burning, 1 burned, 2 elevation, 3 wind x, 4 wind y, 5 moisture.
    Fuel-break cells are NOT shown: the layout is the "action", which the
    predictor receives separately. That way the starting picture is identical
    for every layout, exactly like at planning time.
    """
    B, T = frames.shape[:2]
    burning = (frames == BURNING).float()                       # 1 where the fire is now
    burned = (frames == BURNED).float()                         # 1 where it already burned out
    elev = elevation - elevation.mean(dim=(1, 2), keepdim=True)  # slope matters, not height
    elev = (elev / 300.0)[:, None].expand(B, T, GRID, GRID)     # about -1..1, same for all T
    rad = torch.deg2rad(wind_dir)
    wx = (wind_speed / 20.0) * torch.sin(rad)                   # wind as a vector, 20 mph -> 1
    wy = (wind_speed / 20.0) * -torch.cos(rad)                  # (same convention as downwind_vector)
    moist = (moisture - 0.065) / 0.035                          # 3%..10% -> about -1..1

    def plane(v):                                               # a number -> a constant map
        return v[:, None, None, None].expand(B, T, GRID, GRID)

    return torch.stack([burning, burned, elev, plane(wx), plane(wy), plane(moist)], dim=2)


def burned_fraction(frames):
    """Fraction of the map that is burning or burned (what SimFire's burned area counts)."""
    return ((frames == BURNING) | (frames == BURNED)).float().mean(dim=(-2, -1))
