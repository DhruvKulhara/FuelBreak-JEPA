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
