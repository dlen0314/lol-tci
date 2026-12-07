# 10 / 15 / 20 minute TCI comparison

Common cohort: 37,464 games. Train 26,224; validation 5,620; test 5,620.

Target: final lane XP gap. Features and model settings are fixed across observation times. BOTTOM includes ADC and support.

| Lane | Model | 10m test MAE | 15m test MAE | 20m test MAE | Mean baseline MAE |
|---|---|---:|---:|---:|---:|
| TOP | Linear | 2317.08 | 2160.31 | 1945.44 | 2516.02 |
| MIDDLE | Linear | 2281.17 | 2141.78 | 1915.39 | 2418.34 |
| JUNGLE | HistGradientBoosting | 2805.86 | 2530.50 | 2098.31 | 3070.65 |
| BOTTOM | HistGradientBoosting | 3912.74 | 3700.25 | 3254.14 | 4104.64 |

## Paired change in test absolute error

Positive reductions mean the later snapshot is more accurate. 95% percentile intervals use 2,000 match-level bootstrap resamples.

| Lane | Comparison | MAE reduction | 95% interval |
|---|---|---:|---:|
| TOP | 10 to 15 | 156.77 | [138.90, 175.47] |
| TOP | 15 to 20 | 214.87 | [196.84, 233.38] |
| MIDDLE | 10 to 15 | 139.39 | [121.49, 156.87] |
| MIDDLE | 15 to 20 | 226.39 | [207.31, 244.99] |
| JUNGLE | 10 to 15 | 275.36 | [248.77, 301.62] |
| JUNGLE | 15 to 20 | 432.19 | [404.41, 459.53] |
| BOTTOM | 10 to 15 | 212.49 | [187.81, 238.52] |
| BOTTOM | 15 to 20 | 446.11 | [416.51, 477.12] |

## Scope and interpretation

- Exploratory follow-up: test period and 15min model types were already examined in the original experiment.
- Only games with all three snapshots are compared; results do not describe early-ending games.
- Paired bootstrap samples matches independently and does not account for recurring players.
- Later snapshots have more information and less time remaining until the target; lower error alone does not establish the best early evaluation point.

Choose 15 minutes as an early-information versus accuracy compromise only if its error reduction over 10 minutes is useful. Do not claim that 15 minutes is the most accurate if 20 minutes performs better.

Reproduce: python tci_time_compare.py --extract, then python tci_time_compare.py --compare. Existing original report and saved 15-minute models are not replaced.
