# Choosing the hold-out ratio: 80/20 (standard) versus 70/30

Script: `run_split_study.py` (10 data seeds, 5 models, realistic tier, 2,000 calls per seed). Output: `results/split_study.csv` and `results/split_study.json`.

**Decision.** The project uses the standard **80/20** stratified hold-out (1600 training calls, 400 test calls, 100 of them attacks). The study below was run to check that this choice does not hurt the estimate. It does not prove 80/20 is better.

**Method, fixed before running.** The reference is a 10-fold cross-validated F1 (it trains on 90% of the data, closest to a final model trained on everything). For each ratio, error = sqrt(bias^2 + std^2) of the test F1 against that reference, averaged over the five models. Smaller error wins.

| Split | Mean bias vs reference | Mean std over seeds | Error |
|---|---|---|---|
| 70/30 | -0.004 | 0.019 | 0.019 |
| 80/20 | 0.000 | 0.021 | 0.022 |

**What the numbers say.** The written rule would pick 70/30 by 0.003 in error, which is much smaller than the seed-to-seed spread (0.021 for 80/20). So the study cannot separate the two ratios. 80/20 has almost no bias, 70/30 has a slightly lower spread because its test set is larger. Both ratios sit below or close to the 10-fold reference (0.910 mean F1).

**Why 80/20 anyway.** It is the conventional ratio, it trains on more data, and at 2,000 calls its test set holds 100 attacks, enough for a stable recall estimate. At the earlier size of 1,200 calls the 80/20 test set held only about 60 attacks and 70/30 had the clearly smaller error, so the choice depends on dataset size.

**Caveat.** Report the 10-fold cross-validated F1 next to the single hold-out number when you want the steadier estimate.

**Where the ratio is set:** `src/honeymon/config.py` (`TEST_SIZE`). Every script reads it.
