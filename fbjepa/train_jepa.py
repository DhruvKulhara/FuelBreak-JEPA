"""train_jepa.py - train the JEPA world model (encoder + action encoder + predictor).

Usage on the PC (one seed):
    python train_jepa.py --data ../data --out runs/jepa_s0 --seed 0
Quick test on the Mac (20 landscapes, 2 epochs):
    python train_jepa.py --data ../data --out runs/tiny --limit 20 --epochs 2 --batch 16

Every epoch it saves last.pt (to resume after a crash, just run the same
command again) and, if validation improved, best.pt. It stops early when the
validation loss hasn't improved for --patience epochs, or at --max-hours.
"""
import argparse
import csv
import math
import os
import time

import torch

from common import pick_device, set_seed
from common import burned_fraction
from data import FireData, batches, siblings
from models import JEPA, Readout, SIGReg

p = argparse.ArgumentParser()
p.add_argument("--data", default="../data")          # folder with train/ val/ test/
p.add_argument("--out", default="runs/jepa_s0")      # where checkpoints and the log go
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=60)     # upper limit; early stopping usually ends sooner
p.add_argument("--patience", type=int, default=6)    # epochs without improvement before stopping
p.add_argument("--max-hours", type=float, default=22.0)  # hard time limit per seed
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--lam", type=float, default=0.09)    # SIGReg weight (le-wm default)
p.add_argument("--roll", type=float, default=1.0)    # weight of the 6-step rollout loss (0 = pure le-wm)
p.add_argument("--pair", type=float, default=1.0)    # weight of the counterfactual pair loss (0 = off)
p.add_argument("--action", choices=["vector", "spatial"], default="vector")  # how the predictor sees the breaks
p.add_argument("--aux", type=float, default=0.0)     # weight of a burned-area head trained WITH the JEPA (0 = off)
p.add_argument("--split", default="train")   # training folders, e.g. train+train_agg
p.add_argument("--limit", type=int, default=None)    # use only this many landscapes (testing)
args = p.parse_args()

set_seed(args.seed)
device = pick_device()
os.makedirs(args.out, exist_ok=True)
print("device:", device)

train = FireData(args.data, args.split, args.limit)
val = FireData(args.data, "val", args.limit and max(2, args.limit // 8))
print(f"train fires: {len(train)}  val fires: {len(val)}")

model = JEPA(action=args.action).to(device)
sigreg = SIGReg().to(device)
# Optional helper head (--aux): predicts the final burned fraction from the imagined
# minute-30 latent while the JEPA trains, so the latents are pushed to keep that
# information. World models like Dreamer train a reward head the same way. The planner
# does NOT use this head: train_readout.py still trains a fresh one on the frozen JEPA.
aux_head = Readout().to(device)
params = list(model.parameters()) + (list(aux_head.parameters()) if args.aux > 0 else [])
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

steps_per_epoch = len(train) // args.batch
total_steps = steps_per_epoch * args.epochs
warmup = min(1000, total_steps // 10)                # ramp the learning rate up at the start


def lr_at(step):
    """Linear warm-up, then cosine decay to zero (the schedule le-wm uses)."""
    if step < warmup:
        return args.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return args.lr * 0.5 * (1 + math.cos(math.pi * progress))


# bfloat16 "mixed precision" makes NVIDIA GPUs about 2x faster; the Mac/CPU just use float32
use_amp = device.type == "cuda"

start_epoch, step, best, bad_epochs = 0, 0, float("inf"), 0
last_path = os.path.join(args.out, "last.pt")
if os.path.exists(last_path):                        # resume after a crash or a stop
    ck = torch.load(last_path, map_location=device)
    model.load_state_dict(ck["model"])
    aux_head.load_state_dict(ck["aux"])
    opt.load_state_dict(ck["opt"])
    start_epoch, step, best, bad_epochs = ck["epoch"] + 1, ck["step"], ck["best"], ck["bad"]
    torch.set_rng_state(ck["rng"].cpu())             # map_location moved it to the GPU; it must be on the CPU
    print(f"resumed from epoch {ck['epoch']}")


def run_epoch(data, training):
    """One pass over the data. Returns the average total, prediction, rollout, SIGReg, pair and aux losses."""
    global step
    model.train(training)
    aux_head.train(training)
    sums, n = [0.0] * 6, 0
    # Validation batches are shuffled too, with a fixed seed so every epoch sees the same
    # batches. Without shuffling, a batch holds the 8 near-identical fires of only 4
    # landscapes, which looks very un-Gaussian and makes the SIGReg number meaningless.
    gen = None if training else torch.Generator().manual_seed(0)
    size = min(args.batch, len(data))
    if args.pair > 0:
        size //= 2                                   # half the batch: the other half are siblings
    for idx in batches(len(data), size, shuffle=True, generator=gen):
        if args.pair > 0:
            idx = torch.cat([idx, siblings(idx, gen)])
        obs, masks, frames = data.batch(idx, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            with torch.set_grad_enabled(training):
                loss, pred_l, roll_l, sig_l, pair_l, z_end = model.loss(
                    obs, masks, sigreg, args.lam, args.roll, args.pair)
                aux_l = torch.zeros((), device=device)
                if args.aux > 0:
                    target = burned_fraction(frames[:, -1])
                    aux_l = (aux_head(z_end.float()) - target).pow(2).mean() * 100  # x100: about 1 at start
                    loss = loss + args.aux * aux_l
        if training:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)  # le-wm clips at 1.0
            opt.step()
            step += 1
            if step % 100 == 0:
                print(f"  step {step}  loss {loss.item():.4f}  pred {pred_l.item():.4f}  "
                      f"rollout {roll_l.item():.4f}  sigreg {sig_l.item():.3f}  "
                      f"pair {pair_l.item():.3f}  aux {aux_l.item():.3f}", flush=True)
        for i, v in enumerate((loss, pred_l, roll_l, sig_l, pair_l, aux_l)):
            sums[i] += v.item()
        n += 1
    return [s / max(n, 1) for s in sums]


t_start = time.time()
log_path = os.path.join(args.out, "log.csv")
for epoch in range(start_epoch, args.epochs):
    t0 = time.time()
    tr = run_epoch(train, True)
    va = run_epoch(val, False)
    minutes = (time.time() - t0) / 60
    print(f"epoch {epoch}: train {tr[0]:.4f}  val {va[0]:.4f} (pred {va[1]:.4f}, "
          f"rollout {va[2]:.4f}, sigreg {va[3]:.3f}, pair {va[4]:.3f}, aux {va[5]:.3f})  "
          f"{minutes:.1f} min", flush=True)
    new_file = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["epoch", "train_loss", "val_loss", "val_pred", "val_rollout",
                        "val_sigreg", "val_pair", "val_aux", "minutes"])
        w.writerow([epoch, tr[0], va[0], va[1], va[2], va[3], va[4], va[5], minutes])

    if va[0] < best:                                 # better on validation: keep this model
        best, bad_epochs = va[0], 0
        torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)},
                   os.path.join(args.out, "best.pt"))
    else:
        bad_epochs += 1
    torch.save({"model": model.state_dict(), "aux": aux_head.state_dict(),
                "opt": opt.state_dict(), "epoch": epoch,
                "step": step, "best": best, "bad": bad_epochs, "rng": torch.get_rng_state()},
               last_path)
    if epoch >= 4 and va[3] > 10:                   # healthy runs sit near 1-3
        print("STOPPED: the latents collapsed (validation SIGReg above 10). Tell Claude.")
        break
    if bad_epochs >= args.patience:
        print("early stop: validation loss stopped improving")
        break
    if (time.time() - t_start) / 3600 > args.max_hours:
        print("stopping: time limit reached")
        break
print("best validation loss:", best)
