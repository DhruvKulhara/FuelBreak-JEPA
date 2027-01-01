"""data.py - load the SimFire dataset into memory and hand out random batches.

Why in memory: the whole training set is small (about 1.8 GB as int8), and the
PC's WSL crashed when 6 loader workers each copied data. Keeping one copy in
RAM and slicing it needs no workers at all.

The first time a split is loaded we read every landscape_*.npz file (slow,
a minute or two for 8000 files) and save one packed file, packed_<split>.npz,
so the next run loads in seconds.
"""
import glob
import os

import numpy as np
import torch

from common import make_observation


class FireData:
    """All fires of one split (train, val or test), kept as compact arrays.

    split can join folders with "+", e.g. "train+train_agg" (see aggregate_data.py).
    """

    def __init__(self, root, split, limit=None):
        packed = os.path.join(root, f"packed_{split}.npz")
        if limit is None and os.path.exists(packed):
            arrays = dict(np.load(packed))                      # fast path: one file
        else:
            arrays = self._read_files(root, split, limit)
            if limit is None:                                   # only cache the full split
                np.savez(packed, **arrays)
        # per fire (landscapes x 8 layouts)
        self.frames = torch.from_numpy(arrays["frames"])        # (N, 7, 64, 64) int8
        self.breaks = torch.from_numpy(arrays["breaks"])        # (N, 64, 64) bool
        self.burned = torch.from_numpy(arrays["burned"])        # (N,) final burned cells
        self.land = torch.from_numpy(arrays["land"])            # (N,) which landscape row
        # per landscape
        self.elevation = torch.from_numpy(arrays["elevation"])  # (L, 64, 64)
        self.wind_speed = torch.from_numpy(arrays["wind_speed"])
        self.wind_dir = torch.from_numpy(arrays["wind_dir"])
        self.moisture = torch.from_numpy(arrays["moisture"])
        self.ignition = torch.from_numpy(arrays["ignition"])    # (L, 2) as (x, y)
        self.land_id = torch.from_numpy(arrays["land_id"])      # (L,) number in the file name

    @staticmethod
    def _read_files(root, split, limit):
        files = []
        for part in split.split("+"):                           # "train+train_agg" = both folders
            found = sorted(glob.glob(os.path.join(root, part, "landscape_*.npz")))
            found = [f for f in found if ".tmp." not in f]      # skip half-written files
            files += found[:limit] if limit else found          # limit: small slice for quick tests
        if not files:
            raise FileNotFoundError(f"no landscape files in {root}/{split}")
        out = {k: [] for k in ["frames", "breaks", "burned", "land", "elevation",
                               "wind_speed", "wind_dir", "moisture", "ignition", "land_id"]}
        for row, f in enumerate(files):
            d = np.load(f)
            n = len(d["burned"])                                # 8 fires in this file
            out["frames"].append(d["frames"])
            out["breaks"].append(d["breaks"])
            out["burned"].append(d["burned"])
            out["land"].append(np.full(n, row))                 # each fire remembers its landscape
            out["elevation"].append(d["elevation"])
            out["wind_speed"].append(d["wind_speed"])
            out["wind_dir"].append(d["wind_direction"])
            out["moisture"].append(d["moisture"])
            out["ignition"].append(d["ignition"])
            out["land_id"].append(int(os.path.basename(f)[10:15]))  # landscape_00042 -> 42
        cat = ["frames", "breaks", "burned", "land"]            # these are joined end to end
        arrays = {k: (np.concatenate(v) if k in cat else np.stack(v)) for k, v in out.items()}
        arrays["frames"] = arrays["frames"].astype(np.int8)
        arrays["elevation"] = arrays["elevation"].astype(np.float32)
        for k in ["wind_speed", "wind_dir", "moisture"]:
            arrays[k] = arrays[k].astype(np.float32)
        return arrays

    def __len__(self):
        return len(self.burned)                                 # number of fires

    @property
    def n_landscapes(self):
        return len(self.land_id)

    def batch(self, idx, device):
        """Build one training batch for the fires numbered idx.

        Returns obs (B, 7, 6, 64, 64) and the fuel-break masks (B, 64, 64).
        The 6 picture channels are built on the GPU from the compact data.
        """
        land = self.land[idx]
        obs = make_observation(
            self.frames[idx].to(device),
            self.elevation[land].to(device),
            self.wind_speed[land].to(device),
            self.wind_dir[land].to(device),
            self.moisture[land].to(device),
        )
        return obs, self.breaks[idx].to(device).float(), self.frames[idx].to(device)

    def start_obs(self, land_rows, device):
        """The minute-0 picture of each landscape: only the ignition cell is burning.

        This is what the planner starts from (the same for every layout).
        """
        fire = self.land_index_of_first_fire(land_rows)
        frames0 = self.frames[fire, :1]                         # (B, 1, 64, 64)
        frames0 = torch.where(frames0 == 3, torch.zeros_like(frames0), frames0)  # hide breaks
        return make_observation(
            frames0.to(device),
            self.elevation[land_rows].to(device),
            self.wind_speed[land_rows].to(device),
            self.wind_dir[land_rows].to(device),
            self.moisture[land_rows].to(device),
        )

    def land_index_of_first_fire(self, land_rows):
        """Row of the no-break fire (layout 0) for each landscape row."""
        land_rows = torch.as_tensor(land_rows)
        return land_rows * 8                                    # files always hold 8 fires, layout 0 first


def siblings(idx, generator=None):
    """For each fire, a different fire on the same landscape (another of its 8 layouts)."""
    shift = torch.randint(1, 8, (len(idx),), generator=generator)  # 1..7, never 0 = itself
    return (idx // 8) * 8 + (idx % 8 + shift) % 8


def batches(n, batch_size, shuffle, generator=None):
    """Yield lists of row numbers 0..n-1 in groups of batch_size (like a DataLoader)."""
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        chunk = order[start:start + batch_size]
        if shuffle and len(chunk) < batch_size:                 # drop the last small batch,
            break                                               # BatchNorm dislikes tiny ones
        yield chunk
