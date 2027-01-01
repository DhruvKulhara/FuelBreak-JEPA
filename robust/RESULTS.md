# Results log (validation landscapes, not the final test)

## Run 1, Dec 29, 2026 (home PC, RTX 5070)
60 validation landscapes, 5 seconds of planning each, one training seed. Trained on 320,000 layouts.
`jepaval` = the JEPA whose latents are also trained by the burned-area error (`--read-through`).

| Method | Burned area prevented | 95% CI | Layouts scored |
|---|---|---|---|
| random | 11.7% | 10.9 to 12.7 | 0 |
| pure JEPA | 32.6% | 30.4 to 34.8 | 26,600 |
| small grid | 39.6% | 38.4 to 40.9 | 0 |
| pure JEPA + simulator check | 40.5% | 38.5 to 42.6 | 26,600 |
| two lines | 47.6% | 46.2 to 49.0 | 0 |
| cross | 47.8% | 46.5 to 48.9 | 0 |
| simulator search | 54.6% | 53.7 to 55.6 | 945 |
| direct | 55.5% | 54.6 to 56.5 | 33,700 |
| direct + check | 56.1% | 55.2 to 57.0 | 33,500 |
| jepaval | 56.3% | 55.4 to 57.1 | 26,500 |
| jepaval + check | 56.3% | 55.5 to 57.2 | 26,500 |
| pixel + check | 57.3% | 56.4 to 58.2 | 26,200 |
| pixel | 57.4% | 56.5 to 58.2 | 26,200 |

Rank correlation on validation layouts: jepa 0.880, jepaval 0.965, pixel 0.966, direct 0.962.

## Run 2, Dec 30, 2026 (validation)
Retrained with 6,000 more landscapes of planner-chosen layouts (`r2`), one seed.

60 landscapes, 5 seconds per plan: pixel 57.3%, jepaval 57.2%, direct 56.8%, simulator 54.6%, cross 47.8%, pure JEPA 32.9%.
Planner-chosen data did not change pixel (57.4 before), and one seed cannot tell if the small gains for jepaval (56.3) and direct (55.5) are real.

Planning time, first 30 of those landscapes:

| Planner | Time | Burned area prevented | 95% CI |
|---|---|---|---|
| simulator, 64 fires | 1 s | 53.0% | 51.7 to 54.3 |
| simulator, 64 fires | 5 s | 55.0% | 53.8 to 56.2 |
| simulator, 64 fires | 20 s | 55.3% | 54.0 to 56.6 |
| simulator, 64 fires | 60 s | 55.8% | 54.4 to 57.1 |
| simulator, 256 fires | 121 s | 57.2% | 55.9 to 58.4 |
| pixel | 1 s | 56.7% | 55.3 to 58.1 |
| jepaval | 1 s | 57.1% | 55.9 to 58.3 |
| jepaval | 20 s | 57.4% | 56.1 to 58.6 |
| pixel | 20 s | 57.8% | 56.5 to 58.9 |

## Run 3, Dec 30, 2026 (validation)
60 landscapes, 1 second per plan, 3 training seeds averaged (simulator: 5 seconds).

| Method | Burned area prevented | 95% CI | Each seed |
|---|---|---|---|
| pixel | 56.8% | 55.9 to 57.6 | 56.7, 56.6, 57.0 |
| jepaval | 56.6% | 55.8 to 57.4 | 56.7, 56.6, 56.6 |
| direct | 56.4% | 55.6 to 57.2 | 56.4, 56.4, 56.4 |
| simulator, 5 s | 54.6% | 53.7 to 55.6 | |
| cross | 47.8% | 46.5 to 48.9 | |
| pure JEPA | 43.7% | 42.4 to 44.9 | 39.1, 44.8, 47.1 |

Small training sets (one seed, trained without planner-chosen layouts, 20,000 steps):

| Training landscapes | pixel | jepaval | direct |
|---|---|---|---|
| 500 | 55.6% | 54.5% | 51.7% |
| 2,000 | 56.5% | 55.9% | 54.8% |

The JEPA has no small-data advantage over the pixel model. Both beat the direct model there.
Pure JEPA seed 0 got 39.1% with 1 second but 32.9% with 5 seconds. Run 4 checks this on all seeds.

## Run 4, Dec 31, 2026 (validation): a tougher simulator search
60 landscapes. `race` drops bad layouts after a few fires. Best settings per time limit:

| Planner | Time | Burned area prevented | Difference to jepaval, 95% CI |
|---|---|---|---|
| old simulator search | 1 s | 53.1% | -3.5 (-4.3 to -2.8) |
| old simulator search | 5 s | 54.5% | -2.2 (-2.7 to -1.5) |
| race, 128 fires | 1 s | 55.3% | -1.3 (-1.8 to -0.8) |
| race, 128 fires | 5 s | 56.0% | -0.6 (-1.1 to -0.2), p = 0.12 after Holm |
| race, 256 fires | 120 s | 57.0% | +0.4 (-0.2 to 1.0) |
| jepaval, 3 seeds | 1 s | 56.6% | |
| pixel, 3 seeds | 1 s | 56.8% | +0.1 (-0.2 to 0.5) |

The tougher search closes more than half of the gap at 1 second. The models still lead there.
Pure JEPA, 3 seeds: 43.7% with 1 second but 37.0% with 5 seconds. More search makes it worse,
which fits a search that finds layouts the model wrongly thinks are good.

## Real landscapes, Dec 31, 2026 (practice set, 8 breaks, 2-hour fires)
60 LANDFIRE patches, 12 regions. The models were trained only on made-up landscapes; 3 seeds averaged.

| Planner | Time | Burned area prevented | Difference to jepaval, 95% CI |
|---|---|---|---|
| two lines (best rule) | 0 s | 51.3% | -6.7 (-8.7 to -4.9) |
| pure JEPA | 1 s | 42.2% | -15.9 (-17.7 to -14.0) |
| direct | 1 s | 57.2% | -0.8 (-1.5 to -0.2), p = 0.055 after Holm |
| race | 1 s | 57.9% | -0.2 (-0.9 to 0.5) |
| jepaval | 1 s | 58.0% | |
| pixel | 1 s | 58.1% | +0.1 (-0.3 to 0.5) |
| race | 5 s | 58.6% | +0.6 (-0.1 to 1.3) |
| race | 120 s | 60.2% | +2.2 (1.5 to 2.9) |

The models carry over to real ground without retraining and beat every simple rule, but on real maps they
only tie the 1-second simulator search, and the 2-minute search is clearly better.

## Harder task (16 breaks, 4-hour fires), Jan 1, 2027 (validation, one seed)
| Planner | 1 s | 5 s | 20 s | 60 s |
|---|---|---|---|---|
| race (not tuned for this task yet) | 72.1% | 74.7% | 75.5% | 76.1% |
| jepaval | 75.1% | 75.8% | | |
| pixel | 75.3% | 76.2% | | |
| direct | 75.0% | 75.6% | | |

Best rule (grid_wide): 63.5%. jepaval with 1 second against race: +3.0 at 1 s (2.5 to 3.6),
+0.4 at 5 s (-0.03 to 0.86, p = 0.34 after Holm), -0.9 at 60 s (-1.3 to -0.5).

## Harder task, second run, Jan 1, 2027 (3 seeds; practice and validation only)
| Planner | Made-up, 1 s | Made-up, 5 s | Made-up, 60 s | Real, 1 s | Real, 5 s | Real, 60 s |
|---|---|---|---|---|---|---|
| race, best setting tried | 72.8% | 75.0% | 76.2% | 74.0%* | 76.5%* | 77.8%* |
| jepaval | 75.1% | 76.0% | | 75.1% | | |
| pixel | 75.3% | 76.3% | | 75.3% | | |
| direct | 75.1% | 75.3% | | 74.6% | | |
| pure JEPA (1 seed) | 55.0% | 36.7% | | 56.7% | | |
| best rule (grid_wide) | 63.5% | | | 67.2% | | |

*128 fires, not the best setting for 1 and 5 seconds. run_mix.sh repeats those with 64 fires, quick 8.
Models were trained on made-up land only. On made-up land, jepaval with 5 seconds matches race with 60 seconds.
On real land, race with 5 seconds beats jepaval with 1 second by 1.4 points (0.7 to 2.2).
Next: run_mix.sh adds real landscapes to the training and shows the models all 13 fuel types.
