"""train_pixel.py - train the pixel-space world model (baseline for H3).

Usage:
    python train_pixel.py --data ../data --out runs/pixel_s0 --seed 0

It learns one 5-minute step: picture at minute t + fuel breaks -> picture at
minute t+5 (for every cell: burning? burned?). It is trained one step at a
time on real pictures ("teacher forcing"); at planning time it feeds its own
predictions back in to reach minute 30.
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from common import BURNED, BURNING, GRID, pick_device, set_seed
from data import FireData, batches
from metrics import prediction_metrics
from models import PixelWorldModel

p = argparse.ArgumentParser()
p.add_argument("--data", default="../data")
p.add_argument("--out", default="runs/pixel_s0")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--patience", type=int, default=4)
p.add_argument("--max-hours", type=float, default=12.0)
p.add_argument("--batch", type=int, default=32)      # 32 fires x 6 steps = 192 pictures per step
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--split", default="train")   # training folders, e.g. train+train_agg
p.add_argument("--limit", type=int, default=None)
args = p.parse_args()

set_seed(args.seed)
device = pick_device()
os.makedirs(args.out, exist_ok=True)
train = FireData(args.data, args.split, args.limit)
val = FireData(args.data, "val", args.limit and max(2, args.limit // 8))
model = PixelWorldModel().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
use_amp = device.type == "cuda"


def step_loss(obs, masks, frames):
    """Binary cross-entropy for all 6 one-step predictions of each fire."""
    B = obs.shape[0]
    x = obs[:, :-1].flatten(0, 1)                    # minutes 0..25: (B*6, 6, 64, 64)
    m = masks[:, None].expand(-1, 6, -1, -1).flatten(0, 1)
    nxt = frames[:, 1:].flatten(0, 1)                # minutes 5..30
    target = torch.stack([nxt == BURNING, nxt == BURNED], dim=1).float()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        logits = model(x, m)
    return F.binary_cross_entropy_with_logits(logits.float(), target)


best, bad, t_start = float("inf"), 0, time.time()
for epoch in range(args.epochs):
    model.train()
    for i, idx in enumerate(batches(len(train), args.batch, shuffle=True)):
        loss = step_loss(*train.batch(idx, device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 200 == 0:
            print(f"  step {i}  loss {loss.item():.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        losses = [step_loss(*val.batch(idx, device)).item()
                  for idx in batches(len(val), args.batch, shuffle=False)]
    val_loss = sum(losses) / len(losses)
    print(f"epoch {epoch}: val BCE {val_loss:.5f}", flush=True)
    if val_loss < best:
        best, bad = val_loss, 0
        torch.save({"model": model.state_dict()}, os.path.join(args.out, "best.pt"))
    else:
        bad += 1
        if bad >= args.patience:
            break
    if (time.time() - t_start) / 3600 > args.max_hours:
        break

# How good is the 30-minute burned area it imagines? (same check as the JEPA readout)
model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"), map_location=device)["model"])
model.eval()
preds, trues = [], []
with torch.no_grad():
    for idx in batches(len(val), 256, shuffle=False):
        obs, masks, frames = val.batch(idx, device)
        preds.append(model.rollout(obs[:, 0], masks).cpu() * GRID * GRID)
        trues.append(val.burned[idx].float())
print("validation (imagined minute 30 vs SimFire):",
      prediction_metrics(torch.cat(preds).numpy(), torch.cat(trues).numpy(), val.land.numpy()))
