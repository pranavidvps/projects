# Choosing the hold-out ratio: 80/20 (standard) versus 70/30

Script: `run_split_study.py` (10 data seeds, 5 models, realistic tier, {{n_calls}} calls per seed). Output: `results/split_study.csv` and `results/split_study.json`.

**Decision.** The project uses the standard **80/20** stratified hold-out ({{n_train}} training calls, {{n_test}} test calls, {{n_att_test}} of them attacks). The study below was run to check that this choice does not hurt the estimate. It does not prove 80/20 is better.

**Method, fixed before running.** The reference is a 10-fold cross-validated F1 (it trains on 90% of the data, closest to a final model trained on everything). For each ratio, error = sqrt(bias^2 + std^2) of the test F1 against that reference, averaged over the five models. Smaller error wins.

| Split | Mean bias vs reference | Mean std over seeds | Error |
|---|---|---|---|
| 70/30 | {{sp_bias7}} | {{sp_std7}} | {{sp_err7}} |
| 80/20 | {{sp_bias8}} | {{sp_std8}} | {{sp_err8}} |

**What the numbers say.** The written rule would pick 70/30 by {{sp_gap}} in error, which is much smaller than the seed-to-seed spread ({{sp_std8}} for 80/20). So the study cannot separate the two ratios. 80/20 has almost no bias, 70/30 has a slightly lower spread because its test set is larger. Both ratios sit below or close to the 10-fold reference ({{sp_ref}} mean F1).

**Why 80/20 anyway.** It is the conventional ratio, it trains on more data, and at {{n_calls}} calls its test set holds {{n_att_test}} attacks, enough for a stable recall estimate. At the earlier size of 1,200 calls the 80/20 test set held only about 60 attacks and 70/30 had the clearly smaller error, so the choice depends on dataset size.

**Caveat.** Report the 10-fold cross-validated F1 next to the single hold-out number when you want the steadier estimate.

**Where the ratio is set:** `src/honeymon/config.py` (`TEST_SIZE`). Every script reads it.
