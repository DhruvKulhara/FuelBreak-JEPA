# FuelBreak-JEPA: code guide

Planning wildfire fuel breaks with a latent world model. This file explains how the code fits together and why it is built this way. Every script also has a comment on almost every line, so read the two side by side.

## Folders

```
generate_data.py     makes the dataset (repo root, unchanged)
fbjepa/              everything new: models, training, planner, baselines, evaluation
  common.py          shared settings (grid size, budget), picking the GPU, building the picture channels
  data.py            loads all fires into memory, hands out batches
  models.py          JEPA (encoder, action encoder, predictor, SIGReg), readout head, pixel world model
  train_jepa.py      trains the JEPA (step 3 of the research plan)
  train_readout.py   trains the burned-area readout head on the frozen JEPA
  train_pixel.py     trains the pixel-space world model (baseline for H3)
  layouts.py         how a layout is described and drawn; random and rule-of-thumb layouts
  planner.py         the CEM planner and the three scorers (JEPA, pixel model, SimFire)
  simfire_tools.py   rebuilds any dataset landscape in SimFire and burns a layout on it
  evaluate.py        every method proposes a layout for each test scenario, SimFire scores it (step 6)
  analyze.py         reduction %, bootstrap CIs, speed-up, Wilcoxon + Holm (Data Analysis section)
  plan_demo.py       plans one landscape and draws all methods side by side
  check_wind.py      checks which way SimFire's wind direction pushes the fire
  metrics.py         MAE, R², and within-landscape rank correlation
  smoke_test.sh      runs every piece once on a tiny slice
  smooth_test.py     extra test: do the trained models still work on smooth hills?
  demo_app.py        the interactive demo (step 9): draw breaks, compare with the planner
  draw_breaks/       the drawing pad used by the demo (one HTML page)
  make_demo_data.py  packs 12 test landscapes into demo_data.npz, so the demo doesn't need data/
data/                train/ val/ test/ landscape_*.npz   (repo root, not on GitHub, too big)
```

Run every script from inside `fbjepa/`. They find the data with `--data ../data`.

## How data flows (with tensor shapes)

1. **One fire** in a `.npz` file is 7 snapshots (minute 0, 5, ..., 30) of a 64×64 map of SimFire cell codes (0 unburned, 1 burning, 2 burned, 3 fire line), plus its fuel-break mask. Each file holds 8 fires on one landscape: layout 0 has no breaks, layouts 1-7 are random.
2. `common.make_observation` turns a snapshot into 6 channels: burning, burned, elevation, wind x, wind y, moisture → `(B, 7, 6, 64, 64)`. Fuel load is the same in every cell (SimFire's "chaparral" fuel), so we leave it out.
3. **Encoder** (a small Vision Transformer) sees only the 2 fire channels of each snapshot → latent `z`, 192 numbers → `(B, 7, 192)`.
4. **Action encoder** (a small CNN) sees the fuel-break mask plus the 4 landscape channels → action vector `a`, 192 numbers → `(B, 192)`.
5. **Predictor** (a causal transformer, 1 token per minute) gets `z_0 … z_5` and `a`, and predicts `z_1 … z_6`. Loss = mean squared error between predicted and real next latents + 0.09 × SIGReg. Exactly le-wm's loss.
6. **Readout head** (an MLP) learns, with the JEPA frozen, to turn the imagined minute-30 latent into the fraction of the map burned.
7. **Planner**: encode minute 0 once, then for each of 100 candidate layouts compute `a`, roll the predictor forward 6 steps, and read off the burned area. CEM keeps the best 10, adjusts, and repeats.

## Design decisions judges may ask about

**Why is the layout the "action"?** In le-wm the action is what the agent does (for example, a push). Our agent's only choice is where the breaks go, and they are built before the fire, so the action is the layout, and it is the same at every time step.

**Why does the encoder see only the fire, and the action encoder the landscape?** Our first version gave the encoder all 6 channels. On the test slice, its latents for the 8 layouts of the same landscape were almost identical: variance within a landscape was 0.00002 against 1.0 between landscapes. The encoder spent its numbers on wind and terrain (which differ a lot between landscapes) and ignored the fire's shape, which is the only thing breaks change. The readout then could not rank layouts at all (rank correlation 0.02). After moving the landscape into the action input, within-landscape variance rose to 0.20 and rank correlation to 0.33 after the same short CPU training. This is a good story for the poster: a failure we measured and fixed.

**Why is there a rollout loss that le-wm doesn't have?** le-wm trains the predictor only with "teacher forcing": it always gets the real previous latents. Our first full PC run (seed 0, Dec 13) did that and predicted one step well (validation error 0.014). But the planner has to imagine all 6 steps from minute 0 by itself, and those imagined latents drifted as far from the real ones as the latents are big (error about 1.0). The readout could not use them (R² −0.06, rank correlation 0.20). A readout on the *real* minute-30 latents did fine (R² 0.90 on the test slice), so the encoder was not the problem. Now the loss also rolls the predictor forward 6 steps from minute 0 and compares every imagined step with the real latent (`--roll 1.0`; `--roll 0` gives pure le-wm). On the test slice this cut the imagined-step error on training fires from 0.4-0.6 to about 0.07. This is our biggest change from le-wm and a good thing to explain to judges.

**What is the counterfactual pair loss?** After the rollout fix, seed 0 ranked layouts with a rank correlation of only 0.29, while the pixel model reached 0.55. The planner only needs to know how layouts on the *same* landscape differ, and those differences are tiny next to the differences between landscapes, so the plain losses hardly notice them. With `--pair 1` (now the default), half of every batch is a "sibling" of the other half: the same landscape with a different layout. The extra loss compares the imagined difference between siblings with the real difference, scaled by its size so that small differences count fully. `--aux 1` additionally trains a burned-area head together with the JEPA, the way Dreamer-style world models train a reward head; the planner still uses a fresh readout trained on the frozen model.

**What is the spatial action (`--action spatial`)?** The first full evaluation (Dec 14, 300 test fires) showed the JEPA planner preventing 36% of the burned area and the pixel model 50%. The JEPA's encoder was not the weak part: a readout on *real* minute-30 latents ranked layouts at 0.66, but on *imagined* ones only about 0.31. The vector action encoder squeezes the whole fuel-break map into 192 numbers, while the pixel model sees every cell. In the spatial version, the action is 64 tokens, one per 8×8 patch, and each predictor block uses cross-attention to look at the patches it needs. The latent stays one vector, so it is still a JEPA. We chose this using validation fires only, and the test fires are evaluated once at the end.

**What is data aggregation (`aggregate_data.py`)?** The training fires only have *random* layouts, but the simulator planner wins with layouts that box in the ignition point, which random layouts almost never produce. A world model can't predict what it has never seen. So we let the current JEPA planner propose layouts for training landscapes, burn them in SimFire, save them as new training fires in `data/train_agg/`, and retrain with `--split train+train_agg`. This is the DAgger idea (Ross, Gordon & Bagnell, 2011). Only training landscapes are used, so validation and test stay untouched.

**What is the ensemble (`--jepa a,b,c` in `evaluate.py`)?** CEM looks for the layout with the lowest *predicted* burn, so it is drawn to layouts where the model happens to be too optimistic. Models trained with different seeds make different mistakes. With several `best.pt` paths joined by commas, `EnsembleScorer` averages their predictions, so a layout must look good to all of them to win. It shows up in `analyze.py` as e.g. `jepa[r2_ens]`. `--tag k20` adds a label (e.g. for `--check-k 20`), so a different setting is never averaged together with the default one.

**Are the hills realistic?** No, and we should say so. SimFire's "perlin" terrain samples its noise once per whole cell, so each cell's height is unrelated to its neighbour's (average neighbour correlation 0.003 over 160 landscapes; smooth hills are above 0.9). The training and test ground is random and rough, not hilly. The Smokehouse Creek case study uses real elevation instead. `smooth_test.py` checks the finished models, without retraining, on smooth twins of 100 test landscapes that differ only in the shape of the ground.

**Why 7-frame sequences instead of le-wm's 4?** le-wm trains on windows of 3 history frames + 1 target. Our planner starts from minute 0 with no history at all, so the predictor must work with 1, 2, ... 6 frames of history. Training on the whole 7-frame fire with a causal mask teaches all of those at once (position t can only see 0…t).

**Why is the readout trained on imagined latents?** In the planner, the head only ever sees latents the predictor imagined, never encoded real pictures. Training it on exactly that input avoids a mismatch. `--source encoder` trains on real pictures instead, for comparison.

**What is SIGReg?** If the only loss were "predict the next latent", the encoder could cheat by sending every picture to the same point: then prediction is perfect and useless (called collapse). SIGReg pushes the batch of latents to look like a standard normal distribution. It checks this along 1024 random directions, using the Epps-Pulley test, which compares the data's characteristic function with the normal one. The code is le-wm's, with our comments.

**Why CEM?** It needs no gradients, works with whole-number layout descriptions, and is the planner le-wm uses. The same CEM code runs with three scorers (JEPA, pixel model, SimFire), so planner quality differences come only from the scorer.

**Why are planned layouts limited to the training distribution?** Every segment starts within 12 cells of ignition and runs in one of 4 directions, just like the random layouts in the data. The world model has never seen anything else, so asking it about other layouts would be guessing.

**Rule of thumb, defined before any experiment:** two 30-cell lines across the wind, 2 and 5 cells downwind of the ignition point. `check_wind.py` confirmed that SimFire's wind setting points where the fire goes: 0° = up the map, 90° = right. Median error 3.4° over 152 windy fires.

**How does SimFire score layouts later?** `generate_data.py` seeds each landscape with its number, so `simfire_tools.rebuild` can replay it exactly. We checked this: rebuilt fires match the saved fires cell for cell, and SimFire gives the same answer when run twice.

## Running on the Mac (smoke test, about 5 minutes)

```bash
# 1. data: copy fbj_data.tar from OneDrive into the repo folder (FuelBreak-JEPA/), then
tar -xf fbj_data.tar           # check that data/train/landscape_00000.npz now exists
# 2. a Python environment (any Python 3.9 or newer)
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy scipy pandas matplotlib
# 3. run every piece on a tiny slice
cd fbjepa
bash smoke_test.sh ../data
```

It prints `device: mps` when it is using the Mac's GPU. SimFire is not needed on the Mac. `plan_demo.py` then shows only model predictions, and `evaluate.py` (which needs SimFire) runs on the PC.

The first full load of a split reads all 8,000 training files and saves `data/packed_train.npz`. After that, loading takes seconds.

## The interactive demo (Mac or PC)

You draw 4 fuel breaks, the JEPA predicts the burned area, and you compare with the planner and the rule of thumb. If SimFire is installed, a switch burns every layout in the real simulator.

**Set up once on the Mac.** This uses Python 3.10, because SimFire needs it. `noise` is compiled on your computer, so if macOS offers to install the "command line developer tools", accept.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # installs uv; then open a new Terminal window
cd FuelBreak-JEPA                                     # the repo folder
uv venv --python 3.10 .venv-demo
source .venv-demo/bin/activate
uv pip install -r requirements-demo.txt               # the app and the JEPA
CFLAGS="-std=gnu89" uv pip install simfire==2.0.1     # the simulator (optional)
tar xzf ~/Downloads/fbj_mac.tar.gz                    # the trained models, from OneDrive
```

After the last line, `fbjepa/runs/jepa_r3_s0/best.pt` should exist. If the SimFire line fails, the demo still works and shows predictions only.

**Run it:**

```bash
cd FuelBreak-JEPA && source .venv-demo/bin/activate
cd fbjepa && streamlit run demo_app.py
```

It opens in the browser and needs no internet, so it also works at the fair. Stop it with Ctrl+C.

**How it works**

- **Landscapes:** the first 12 test landscapes, in order, not hand-picked. None were used in training.
- **Why your drag snaps:** a break is always 15 cells, in one of 4 directions, starting within 12 cells of the ignition point. That is the planner's budget too, so the contest is fair, and the model has only ever seen breaks like these.
- **No predicted fire picture:** the JEPA predicts a latent vector and the readout turns it into one number, the burned area. The orange fire maps come from SimFire.
- **Model:** "All seeds averaged" is the 3-seed ensemble. "JEPA, then SimFire checks its top 20" is the ensemble + top-20 check from our test results.
- **Planning time** is measured live on the computer running the demo, so it won't match the PC times on the poster.

## Training plan on the PC (Dec 23-30)

On the PC, use the repo's `.venv` from SETUP.md: it already has SimFire and PyTorch with CUDA 12.8, which supports the RTX 5070. Install the two extras once: `uv pip install scipy pandas`.

```bash
cd fbjepa
for s in 0 1 2; do
  python train_jepa.py --data ../data --out runs/jepa_s$s --seed $s
  python train_readout.py --data ../data --jepa runs/jepa_s$s/best.pt --seed $s
  python train_pixel.py --data ../data --out runs/pixel_s$s --seed $s
done
```

- **Time:** our model does about 4-5× less work per step than the le-wm Two-Room run (6 encoder layers instead of 12, and 65 tokens per picture instead of 257). It also needs no data workers. From the 3.43 it/s we measured, we expect roughly 15 it/s, 1,000 steps per epoch, and **about 1-2 minutes per epoch**. With 60 epochs at most and early stopping (patience 6), one seed should take 1-2 hours, so 3 seeds fit in one day, not three. Check the minutes printed after epoch 0 and adjust `--epochs` if needed. `--max-hours 22` is a safety stop.
- **Crash-safe:** every epoch saves `last.pt`. If WSL crashes, run the same command again and it resumes.
- **RAM:** the training set is about 1.8 GB in memory, with no loader workers, so the 24 GB WSL limit is fine.
- **Dec 30 checkpoint ("does the readout rank layouts well?"):** `train_readout.py` prints `rank_rho` at the end. That is the average Spearman correlation between predicted and true burned area across the 8 layouts of each validation landscape. 1 is perfect and 0 is random.

Then evaluate (Dec 31 onward):

```bash
python evaluate.py --data ../data --n 300 --methods none,random,rule,jepa,pixel \
    --jepa runs/jepa_s0/best.pt --pixel runs/pixel_s0/best.pt --out results/eval_s0.csv
python evaluate.py --data ../data --n 300 --methods sim --workers 12 --out results/eval_sim.csv
python analyze.py results/eval_s0.csv results/eval_sim.csv
```

The simulator planner scores about 300-600 layouts per scenario at roughly 0.3 s each, so 300 scenarios take about 1.5 hours on 12 cores.

## What the smoke test showed (400 landscapes on a cloud CPU, NOT results)

All six methods ran end to end and were scored by SimFire. The models were trained for only minutes on 3% of the data, so the model numbers mean nothing yet. These things are worth knowing now:

- The **simulator planner reduced burned area by about 98%** on 2 scenarios: it learned to put a box of breaks around the ignition point. Because the planner knows exactly where the fire starts, enclosing it is almost always best. This could become a judge's question ("you knew where the fire would start"). One fix is to score each layout over several ignition points and winds. That is close to plan step 8 (priority map), so it is worth discussing with Dr. Aledhari before the main evaluation.
- In the generated data, about 1% of random layouts (27 of 2,800) burned slightly more than no breaks. This is a small SimFire quirk to mention, not a bug in our code.
- JEPA planning took about 0.5-1 s per scenario on a CPU. The pixel model took about 12 s and the simulator planner about 45 s, so the speed side of H2 looks very achievable.
