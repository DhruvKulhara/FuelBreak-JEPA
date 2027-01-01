"""search.py - the planner: improve layouts step by step, with any way of scoring them.

  1. Start with the simple rules plus random layouts, and score them all.
  2. Keep the best `keep` layouts (the parents).
  3. Make `pop` children: copy a parent and shift, replace or slide some segments.
  4. Score the children, keep the best of parents + children, repeat.
Starting from the rules matters: in our pilot, a search that started from scratch
did worse than a plain cross. Every scorer gets the same search, so differences
between planners come only from how layouts are scored and how fast that is.
"""
import time

import numpy as np

from layouts import random_layout, rules
from world import GRID, SEGMENTS, burn_chance, burned_shares, draw


def mutate(layout, rng):
    """One small random change to a layout."""
    new = layout.copy()
    u, k = rng.random(), rng.integers(SEGMENTS)
    if u < 0.5:                                          # nudge one segment
        new[k, :2] += rng.integers(-4, 5, 2)
    elif u < 0.65:                                       # turn one segment
        new[k, 2] = 1 - new[k, 2]
    elif u < 0.8:                                        # put one segment somewhere new
        new[k] = random_layout(rng)[0]
    elif u < 0.9:                                        # slide the whole layout
        new[:, :2] += rng.integers(-3, 4, 2)
    else:                                                # slide all segments that run one way
        same = new[:, 2] == new[k, 2]
        new[same, :2] += rng.integers(-4, 5, 2)
    new[:, :2] = np.clip(new[:, :2], 0, GRID - 1)
    return new


class SimScorer:
    """Score = average burned share over a fixed set of planning fires (compiled simulator)."""

    def __init__(self, tables, start):
        self.tables, self.start = tables, start

    def __call__(self, masks):
        return np.array([burn_chance(self.tables, self.start, m).mean() for m in masks])


class RaceScorer:
    """A tougher simulator scorer: don't waste fires on layouts that already look bad.

    Every new layout first burns `quick` fires. Only the best quarter burns the rest of the
    planning fires; the others get an infinite score, so the search drops them.
    """

    def __init__(self, tables, start, quick=16):
        self.tables, self.start, self.quick, self.first = tables, start, quick, True

    def __call__(self, masks):
        q = self.quick
        if self.first or q >= len(self.start):           # the starting layouts all get every fire
            self.first = False
            return burned_shares(self.tables, self.start, masks).mean(1)
        early = burned_shares(self.tables[:q], self.start[:q], masks)
        go = np.argsort(early.mean(1))[:max(1, len(masks) // 4)]
        late = burned_shares(self.tables[q:], self.start[q:], masks[go])
        out = np.full(len(masks), np.inf)
        out[go] = np.concatenate([early[go], late], 1).mean(1)
        return out


def search(score, land, seed=0, pop=64, keep=8, rounds=1000, seconds=None, top=1):
    """Returns the `top` best layouts, their scores, and how many layouts were scored.

    Stops after `rounds` rounds or `seconds` seconds, whichever comes first.
    """
    t0, rng = time.time(), np.random.default_rng([land["number"], seed])
    pool = list(rules(land).values())
    pool += [random_layout(rng) for _ in range(keep)]
    vals = score(np.stack([draw(p) for p in pool]))
    n = len(pool)
    for _ in range(rounds):
        order = np.argsort(vals)[:max(keep, top)]
        pool, vals = [pool[i] for i in order], vals[order]
        if seconds is not None and time.time() - t0 > seconds:
            break
        kids = []
        for _ in range(pop):
            kid = mutate(pool[rng.integers(keep)], rng)
            while rng.random() < 0.3:                    # sometimes several changes at once
                kid = mutate(kid, rng)
            kids.append(kid)
        new = score(np.stack([draw(p) for p in kids]))
        n += pop
        known = {p.tobytes() for p in pool}
        for p, v in zip(kids, new):                      # no duplicates among the parents
            if p.tobytes() not in known:
                known.add(p.tobytes())
                pool.append(p)
                vals = np.append(vals, v)
    order = np.argsort(vals)[:top]
    return [pool[i] for i in order], vals[order], n
