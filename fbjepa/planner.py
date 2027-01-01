"""planner.py - the cross-entropy method (CEM) planner and the three ways to score a layout.

CEM in plain words:
  1. Keep a "recipe" for random layouts: for every segment, an average start
     offset with a spread (a Gaussian), and a chance for each of the 4 directions.
  2. Draw `pop` layouts from the recipe and score each one (lower predicted
     burned area = better).
  3. Keep the best `elites` layouts and change the recipe to match them.
  4. Repeat until the best score stops improving, or `iters` rounds are done.
The same planner is used with three scorers, so the only thing that differs
between the JEPA, pixel-model and simulator planners is how a layout is scored.
"""
import time

import torch

from common import GRID, NEAR, SEGMENTS
from layouts import render


# --------------------------------------------------------------------------
# Scorers: layouts -> predicted burned cells (lower is better)
# --------------------------------------------------------------------------
class JepaScorer:
    """Score layouts by imagining the fire in latent space and reading off the burned area."""

    def __init__(self, jepa, readout, device, chunk=512):
        self.jepa, self.readout, self.device, self.chunk = jepa, readout, device, chunk

    @torch.no_grad()
    def start(self, start_obs):
        """start_obs: (1, 1, 6, 64, 64) minute-0 picture. Encode it once per scenario."""
        self.obs0 = start_obs.to(self.device)
        self.z0 = self.jepa.encode(self.obs0)                  # (1, 1, dim)

    @torch.no_grad()
    def __call__(self, masks):
        out = []
        for i in range(0, len(masks), self.chunk):      # in chunks, to limit memory
            m = masks[i:i + self.chunk].to(self.device)
            a = self.jepa.act(m, self.obs0.expand(len(m), -1, -1, -1, -1))  # breaks + landscape
            z = self.jepa.rollout(self.z0.expand(len(m), -1, -1), a)[:, -1]  # imagined minute 30
            out.append(self.readout(z) * GRID * GRID)    # fraction -> cells
        return torch.cat(out).float().cpu()


class EnsembleScorer:
    """Average the predictions of several scorers (e.g. the JEPA trained with seeds 0, 1, 2).

    Why: the planner searches for the layout with the LOWEST predicted burn, so it is drawn
    to layouts where one model happens to be wrong in the optimistic direction ("fooling"
    the model). Separately trained models make different mistakes, so a layout has to look
    good to all of them at once to win. It costs one extra model run per member.
    """

    def __init__(self, scorers):
        self.scorers = scorers

    def start(self, start_obs):
        for s in self.scorers:
            s.start(start_obs)

    def __call__(self, masks):
        return torch.stack([s(masks) for s in self.scorers]).mean(0)   # average over members


class PixelScorer:
    """Score layouts by predicting every cell of the fire 6 times (pixel-space baseline)."""

    def __init__(self, pixel_model, device, chunk=256):
        self.model, self.device, self.chunk = pixel_model, device, chunk

    def start(self, start_obs):
        self.obs0 = start_obs[:, 0].to(self.device)      # (1, 6, 64, 64)

    @torch.no_grad()
    def __call__(self, masks):
        out = []
        for i in range(0, len(masks), self.chunk):
            m = masks[i:i + self.chunk].to(self.device)
            frac = self.model.rollout(self.obs0.expand(len(m), -1, -1, -1), m)
            out.append(frac * GRID * GRID)
        return torch.cat(out).float().cpu()


class SimScorer:
    """Score layouts by actually running SimFire on each one (the accuracy ceiling)."""

    def __init__(self, sim):
        self.sim = sim

    def start(self, start_obs):
        pass                                             # the simulator already knows the landscape

    def __call__(self, masks):
        from simfire_tools import burn                   # imported here so the Mac doesn't need SimFire
        return torch.tensor([float(burn(self.sim, m.numpy())) for m in masks])


# --------------------------------------------------------------------------
# The cross-entropy method
# --------------------------------------------------------------------------
def cem_plan(scorer, start_obs, ignition, seed=0, pop=100, elites=10, iters=6,
             patience=2, tol=1.0, top_k=0):
    """Search for the layout with the smallest predicted burned area.

    Returns the best layout's mask (64, 64), its predicted score, the number of
    layouts scored, and the time taken in seconds. With top_k > 0 it also
    returns the top_k best DIFFERENT layouts seen during the whole search
    (for checking them with SimFire afterwards).
    """
    t0 = time.time()
    rng = torch.Generator().manual_seed(seed)
    scorer.start(start_obs)
    # the recipe: offsets ~ Gaussian(mean, std); direction ~ probs
    mean = torch.zeros(SEGMENTS, 2)                      # start right at the ignition point...
    std = torch.full((SEGMENTS, 2), NEAR * 0.6)          # ...but spread across most of +-12
    probs = torch.full((SEGMENTS, 4), 0.25)              # all 4 directions equally likely
    best_score, best_mask, evals, stale = float("inf"), None, 0, 0
    seen = {}                                            # layout bytes -> (score, mask), for top_k

    for it in range(iters):
        # 2. draw pop layouts from the recipe
        off = mean + std * torch.randn(pop, SEGMENTS, 2, generator=rng)
        off = off.round().clamp(-NEAR, NEAR).long()     # whole cells, within the allowed area
        d = torch.multinomial(probs, pop, replacement=True, generator=rng).T  # (pop, SEGMENTS)
        params = torch.cat([off, d[..., None]], dim=-1)
        masks = render(params, ignition)
        scores = scorer(masks)
        evals += pop
        if top_k:
            for i in torch.argsort(scores)[:top_k]:      # only this round's best can make the list
                seen.setdefault(masks[i].numpy().tobytes(), (float(scores[i]), masks[i]))

        # 3. keep the elites and refit the recipe to them
        top = torch.argsort(scores)[:elites]             # lowest burned area first
        el = params[top]
        mean = el[..., :2].float().mean(0)
        std = el[..., :2].float().std(0).clamp(min=0.5)  # never let the spread shrink to 0
        counts = torch.stack([(el[..., 2] == k).sum(0) for k in range(4)], dim=-1).float()
        probs = (counts + 0.5) / (elites + 2.0)          # +0.5 keeps every direction possible

        # 4. remember the best layout so far; stop if it hasn't improved for a while
        if scores[top[0]] < best_score - tol:
            best_score, best_mask, stale = float(scores[top[0]]), masks[top[0]], 0
        else:
            stale += 1
            if stale >= patience:
                break
    if top_k:
        ranked = [m for _, m in sorted(seen.values(), key=lambda t: t[0])]
        # the plain planner's choice always goes first, so checking can never do worse than it
        top = [best_mask] + [m for m in ranked if not torch.equal(m, best_mask)][:top_k - 1]
        return best_mask, best_score, evals, time.time() - t0, top
    return best_mask, best_score, evals, time.time() - t0


def score_once(scorer, start_obs, mask):
    """Predicted burned cells for a single given layout (used for the demo and checks)."""
    scorer.start(start_obs)
    return float(scorer(mask[None])[0])
