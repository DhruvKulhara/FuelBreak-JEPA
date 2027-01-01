# FuelBreak-JEPA

**Where should we clear strips of land so that wildfires burn less?** We train neural networks to plan
these *fuel breaks*, and test whether they can plan as well as a fire simulator in much less time.

This is a high school research project by Dhruv Kulhara and a teammate, made for the Fort Worth Regional
Science and Engineering Fair (March 2027). **It is still in progress: the results below are early, and the
final test has not been run yet.**

![Fuel maps of 12 real places used for testing](docs/real_landscapes.png)
*Real fuel maps from LANDFIRE, one place from each of our 12 practice regions. Each is about 1.2 miles wide.*

## How it works

1. **Simulate.** We burn many possible fires on a landscape, each with its own starting point and wind.
   Our compiled simulator follows [SimFire](https://github.com/mitrefireline/simfire) (Rothermel fire spread)
   and matched it on every cell in our checks.
2. **Learn.** A network looks at the land and a layout of fuel breaks and predicts how much will burn, in one
   step and without simulating. We compare a JEPA (it predicts a compressed summary of the outcome), a pixel
   model (it predicts the whole burn map) and a direct model (it predicts only the burned area).
3. **Plan.** A search tries thousands of layouts and keeps improving the best ones. We run it with each network
   and with the simulator, for the same number of seconds.
4. **Score.** The chosen layout is tested on 256 new fires. The score is the percent of burned area prevented.

## Early results

Percent of burned area prevented, averaged over 60 practice landscapes (16 fuel breaks, 4-hour fires).
JEPA and pixel numbers are averages over 3 training runs, trained only on generated landscapes.

| Planner | Generated land, 1 s | Generated land, 5 s | Generated land, 60 s | Real land, 1 s | Real land, 5 s | Real land, 60 s |
|---|---|---|---|---|---|---|
| JEPA, also trained on burned area | 75.1 | 76.0 | not run | 75.1 | not run | not run |
| Pixel model | 75.3 | 76.3 | not run | 75.3 | not run | not run |
| Simulator search | 72.8 | 75.0 | 76.2 | 74.0 | 76.5 | 77.8 |

- On generated land, the JEPA with 5 seconds does about as well as the simulator search with 60 seconds.
- On real land, the simulator search is better once it has 5 seconds. We are now training on real land too.
- The JEPA does not beat the simpler pixel model, and a JEPA trained without burned area does much worse.
- The best rule of thumb, with no search, prevents 63.5% on generated land and 67.2% on real land.

Every run is logged in [robust/RESULTS.md](robust/RESULTS.md), including the ones that went badly.

## What is in this repository

| Folder | What it is |
|---|---|
| [`robust/`](robust) | **The current version.** The fire's starting point is unknown, as it is when real fuel breaks are built |
| [`fbjepa/`](fbjepa) | The first version, used for the science fair, where the planner knows where the fire starts |
| [`pilot/`](pilot) | Small experiments that showed why we had to change the problem |

We changed the problem because of a flaw we found in the first version: when the planner knows where the fire
starts, a plain box of breaks around that point (77.9%) nearly matches our best AI method (79.9%).

## Running it

Setup is in [SETUP.md](SETUP.md) (Linux or WSL2, Python 3.10; an NVIDIA GPU for full training), and
[robust/README.md](robust/README.md) lists the scripts in order. Trained models and generated data are too big
for GitHub, but the scripts rebuild them.

## Limits

Every result comes from simulation. Weather and starting points are generated, even on real land. Please don't
use this to plan real fuel breaks.

## Use of AI

An AI coding assistant (Claude) wrote much of the code under our direction, which is why it appears in the
commit history.

## Main sources

[SimFire](https://arxiv.org/abs/2311.15925) (Tapley et al., 2023) · [LeWorldModel](https://arxiv.org/abs/2603.19312)
(Maes et al., 2026) · [I-JEPA](https://arxiv.org/abs/2301.08243) (Assran et al., 2023) ·
[LANDFIRE](https://landfire.gov) fuel and elevation maps (Rollins, 2009)
