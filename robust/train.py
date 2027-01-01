"""train.py - train one model on the unknown-start task.

Usage: python train.py --model jepa --seed 0        (or pixel, direct)
It keeps the version with the best `rank` on validation landscapes: does the model put the
16 layouts of a landscape in the right order (1 = perfect, 0 = random)? That is the
planner's whole job, so it is a fairer way to pick than each model's own training loss.
The JEPA learns in two parts at once: the encoder and predictor learn ONLY from the latent
loss, and the readout head learns to read burned share off latents without changing them.
"""
import argparse
import csv
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from models import MODELS, make_inputs
from world import TRUE_TYPE

FIRES = 64


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Data:
    """All landscapes of one or more folders in memory; batches are built on the GPU."""

    def __init__(self, root, split, limit=None, kinds=5):
        self.kinds = kinds
        files = [f for s in split.split("+") for f in sorted(glob.glob(f"{root}/{s}/*.npz")) if ".tmp" not in f]
        if not files:
            raise SystemExit(f"no data in {root}/{split}: run make_data.py first")
        parts = [dict(np.load(f)) for f in files]
        if kinds == 14:                                  # older files only have our 5 types
            for p in parts:
                p["fuel"] = p.get("fuel13", TRUE_TYPE[p["fuel"]].astype(np.uint8))
        for k in ("height", "fuel", "weather", "context", "breaks", "maps"):
            setattr(self, k, torch.from_numpy(np.concatenate([p.pop(k) for p in parts])[:limit]))
        self.L, self.M = self.maps.shape[:2]             # landscapes, layouts per landscape

    def batch(self, land, layout, device, flip=False):
        d = lambda t: t.to(device, non_blocking=True)
        context, landscape = make_inputs(d(self.context[land]).float() / FIRES, d(self.height[land]),
                                         d(self.fuel[land]), d(self.weather[land]), self.kinds)
        breaks = d(self.breaks[land, layout])[:, None].float()
        target = d(self.maps[land, layout])[:, None].float() / FIRES
        if flip:                                         # mirrored landscapes are free extra data
            for dim, wind in ((3, self.kinds + 2), (2, self.kinds + 3)):           # left-right flips wind x, up-down flips wind y
                if torch.rand(()) < 0.5:
                    context, landscape, breaks, target = (t.flip(dim) for t in (context, landscape, breaks, target))
                    landscape[:, wind] *= -1
        return context, landscape, breaks, target


def loss_of(model, name, batch, read_through=False):
    """Training loss; for the JEPA also the readout's loss.

    Normally the readout only reads the latents. With read_through=True its error also trains
    the predictor and encoder, so the latents are pushed to keep what decides burned area
    (planning models such as TD-MPC do this). We test both and report them separately.
    """
    loss, info = model.loss(*batch)
    if name == "jepa":
        context, land, breaks, target = batch
        with torch.set_grad_enabled(read_through):       # normally only read, never changed
            z = model.predict(model.encode(context), land, breaks)
        blocks = F.avg_pool2d(target, 4)                 # true burned share of each 4 x 4 block
        logits = model.readout(z).float()
        total = (torch.sigmoid(logits).mean((1, 2, 3)) - blocks.mean((1, 2, 3))).pow(2).mean()
        read = F.binary_cross_entropy_with_logits(logits, blocks) + 100 * total   # each block + the whole map
        loss, info["readout"] = loss + read, read.item()
    return loss, info


@torch.no_grad()
def validate(model, data, device):
    model.eval()
    guess = []
    for l in range(0, data.L, 16):
        land = torch.arange(l, min(l + 16, data.L)).repeat_interleave(data.M)
        layout = torch.arange(data.M).repeat(len(land) // data.M)
        guess.append(model(*data.batch(land, layout, device)[:3]).float().cpu())
    guess = torch.cat(guess).view(data.L, data.M).numpy()
    true = data.maps.float().mean((2, 3)).numpy() / FIRES
    rank = np.mean([spearmanr(g, t)[0] for g, t in zip(guess, true)])
    close = np.mean([spearmanr(g[4:], t[4:])[0] for g, t in zip(guess, true)])   # only rule-like layouts
    model.train()
    return {"rank": float(rank), "rank_rulelike": float(close), "mae_pct": float(np.abs(guess - true).mean() * 100)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--data", default="../data_robust")
    p.add_argument("--read-through", action="store_true")   # JEPA only: see loss_of
    p.add_argument("--split", default="train")           # e.g. train+planned
    p.add_argument("--val", default="val")               # e.g. val+real_val
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=None)    # use only this many training landscapes
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--max-hours", type=float, default=3.0)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--kinds", type=int, default=5, choices=[5, 14])   # 14 = all standard fuel types
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = pick_device()
    out = args.out or f"runs/{args.model}_s{args.seed}"
    os.makedirs(out, exist_ok=True)
    size = {"c": args.width, "depth": args.depth, "kinds": args.kinds}
    model = MODELS[args.model](**size).to(device)
    train, val = Data(args.data, args.split, args.limit, args.kinds), Data(args.data, args.val, kinds=args.kinds)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start_step, best, t0 = 0, -1.0, time.time()
    if os.path.exists(f"{out}/last.pt"):                 # resume after a crash
        ck = torch.load(f"{out}/last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step, best, t0 = ck["step"], ck["best"], time.time() - ck["seconds"]
    print(f"{args.model} on {device}: {sum(q.numel() for q in model.parameters()) / 1e6:.2f} M numbers, "
          f"{train.L * train.M} training layouts, starting at step {start_step}", flush=True)
    done = False
    for step in range(start_step, args.steps):
        # warm-up, then a slow fade. The fade follows whichever limit is closer: steps or hours.
        used = max(step / args.steps, (time.time() - t0) / 3600 / args.max_hours)
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, (step + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, used)))
        batch = train.batch(torch.randint(train.L, (args.batch,)), torch.randint(train.M, (args.batch,)),
                            device, flip=True)
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = loss_of(model, args.model, batch, args.read_through)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        done = used >= 1 or step + 1 == args.steps
        if (step + 1) % args.eval_every == 0 or done:
            m = validate(model, val, device)
            mins = (time.time() - t0) / 60
            print(f"step {step + 1}  {mins:.1f} min  " + "  ".join(f"{k} {v:.4f}" for k, v in {**info, **m}.items()),
                  flush=True)
            new = not os.path.exists(f"{out}/log.csv")
            with open(f"{out}/log.csv", "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["step", "minutes", *info, *m])
                w.writerow([step + 1, mins, *info.values(), *m.values()])
            if m["rank"] > best:
                best = m["rank"]
                torch.save({"model": model.state_dict(), "name": args.model, "size": size, "val": m}, f"{out}/best.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1, "best": best,
                        "seconds": time.time() - t0}, f"{out}/last.pt")
        if done:
            break
    print(json.dumps({"best_rank": best, "saved": f"{out}/best.pt"}))
