"""train_readout.py - train the burned-area readout head on the frozen JEPA.

Usage:
    python train_readout.py --data ../data --jepa runs/jepa_s0/best.pt

The JEPA is frozen (not changed). For each fire we start from the minute-0
latent, let the predictor imagine 30 minutes with that fire's fuel breaks,
and teach the head to read the true final burned area off the imagined
latent. Training on imagined latents (not on encoded real pictures) matches
exactly what the head will see inside the planner.
With --source encoder it instead trains on encoded real pictures from every
minute (a useful comparison for the paper).
"""
import argparse
import os

import numpy as np
import torch

from common import GRID, burned_fraction, pick_device, set_seed
from data import FireData, batches
from metrics import prediction_metrics
from models import Readout, load_jepa

p = argparse.ArgumentParser()
p.add_argument("--data", default="../data")
p.add_argument("--jepa", default="runs/jepa_s0/best.pt")
p.add_argument("--out", default=None)                # default: readout.pt (or readout_encoder.pt) next to the JEPA
p.add_argument("--source", choices=["rollout", "encoder"], default="rollout")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--patience", type=int, default=5)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--split", default="train")   # training folders, e.g. train+train_agg
p.add_argument("--limit", type=int, default=None)
args = p.parse_args()

set_seed(args.seed)
device = pick_device()
name = "readout.pt" if args.source == "rollout" else "readout_encoder.pt"  # planner uses readout.pt
out = args.out or os.path.join(os.path.dirname(args.jepa), name)

jepa = load_jepa(args.jepa, device)                  # frozen: eval() puts BatchNorm and dropout in test mode
for prm in jepa.parameters():
    prm.requires_grad = False

train = FireData(args.data, args.split, args.limit)
val = FireData(args.data, "val", args.limit and max(2, args.limit // 8))


@torch.no_grad()
def latents(data):
    """Compute the frozen latents and burned-fraction targets for a whole split once."""
    zs, ys = [], []
    for idx in batches(len(data), 512, shuffle=False):
        obs, masks, frames = data.batch(idx, device)
        if args.source == "rollout":
            z0 = jepa.encode(obs[:, :1])                 # minute 0 only
            z = jepa.rollout(z0, jepa.act(masks, obs))[:, -1]  # imagined minute 30
            y = burned_fraction(frames[:, -1])           # true minute-30 burned fraction
        else:
            z = jepa.encode(obs).flatten(0, 1)           # every real minute
            y = burned_fraction(frames).flatten()
        zs.append(z.float().cpu())
        ys.append(y.cpu())
    return torch.cat(zs), torch.cat(ys)


z_tr, y_tr = latents(train)                          # computing these once makes training fast
z_va, y_va = latents(val)
print(f"readout training examples: {len(y_tr)}  validation: {len(y_va)}")

head = Readout().to(device)
opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)  # gentler: it overfit at 1e-3
best, bad = float("inf"), 0
for epoch in range(args.epochs):
    head.train()
    for idx in batches(len(y_tr), args.batch, shuffle=True):
        loss = (head(z_tr[idx].to(device)) - y_tr[idx].to(device)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        val_loss = (head(z_va.to(device)) - y_va.to(device)).pow(2).mean().item()
    print(f"epoch {epoch}: val MSE {val_loss:.6f}")
    if val_loss < best:
        best, bad = val_loss, 0
        torch.save({"model": head.state_dict(), "source": args.source}, out)
    else:
        bad += 1
        if bad >= args.patience:
            break

# Final check on validation fires, in cells, with the best head
head.load_state_dict(torch.load(out, map_location=device)["model"])
head.eval()
with torch.no_grad():
    pred = head(z_va.to(device)).cpu().numpy() * GRID * GRID
if args.source == "rollout":
    m = prediction_metrics(pred, y_va.numpy() * GRID * GRID, val.land.numpy())
    print("validation (imagined minute 30 vs SimFire):", m)
else:
    # encoder mode has 7 rows per fire (one per minute); keep minute 30 only. This is
    # the best the readout could do if the predictor imagined perfectly (an upper bound).
    last = np.arange(6, len(pred), 7)
    m = prediction_metrics(pred[last], y_va.numpy()[last] * GRID * GRID, val.land.numpy())
    print("validation (REAL minute 30 latent vs SimFire, upper bound):", m)
print("saved", out)
