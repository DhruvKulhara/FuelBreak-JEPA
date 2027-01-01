# Unknown-start fuel breaks (the second version of the project)

The first version told every planner where the fire would start, so a plain box around that
point did about as well as our best method. Here the breaks are placed **before** anyone knows
where the fire starts. A layout's score is the average burned area over many possible fires.
The first version (`fbjepa/`) is unchanged.

| File | What it does |
|---|---|
| `world.py` | landscapes, fires (SimFire's rules, compiled), the score |
| `check_world.py` | proves our fires match the real SimFire cell by cell |
| `layouts.py` | random layouts and the simple rules (cross, two lines, small grid) |
| `search.py` | the planner, the same for every scorer |
| `make_data.py` | training and validation data |
| `models.py` | the JEPA, the pixel model and the direct model |
| `train.py` | trains any of them |
| `add_planned.py` | adds fires for layouts the trained planners choose (DAgger) |
| `evaluate.py`, `summary.py` | fair comparison and the results table |
| `run_first.sh` | the first full PC run |

## Questions judges may ask

**What does the JEPA predict?** Burn the map 64 times with no breaks and you get a "burn chance"
map. The encoder turns it into a 16 x 16 grid of latents. The predictor gets those latents, the
landscape and a layout, and predicts the latents of the burn-chance map *with* that layout. A small
head reads burned area off the latents.

**Why can it be faster than a simulator?** One pass answers for all possible fires at once. The
simulator must burn 64 or more fires per layout.

**Why three models?** Pixel tests whether predicting latents beats predicting the map. Direct tests
whether a world model is needed at all.

**What keeps it fair?** The same search and the same planning seconds for every scorer, a compiled
simulator that uses every CPU core, and final scores from 256 fires no planner has seen.

**Splits.** Training, validation and test landscapes come from separate number ranges. Do not run
`--split test` until the final methods are written down in the lab notebook.

## Runs, in order
| Script | What it does |
|---|---|
| `run_first.sh` | fires, one seed of each model, first planning test (validation) |
| `run_second.sh` | adds planner-chosen layouts, retrains, planning-time curve (validation) |
| `run_third.sh` | seeds 1 and 2 of each model, small-data test (validation) |
| `run_fourth.sh` | tunes a tougher simulator search (`race`), so the comparison is fair (validation) |
| `run_real.sh` | the same models on 60 real landscapes from `make_real.py` (real fuel and elevation, made-up weather) |
| `run_hard.sh` | the harder task: 16 breaks and 4-hour fires, one seed (validation) |
| `run_hard2.sh` | harder task: more seeds, tuned simulator search, real practice maps |
| `run_mix.sh` | harder task, trained on made-up and real landscapes, all 13 fuel types (practice maps) |
| `run_final.sh` | the one-time test on 200 unseen landscapes; claims are in `FINAL_CLAIMS.md` |

Results so far are in `RESULTS.md`.
