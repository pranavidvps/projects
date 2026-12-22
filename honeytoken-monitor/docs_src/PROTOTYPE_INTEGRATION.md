# What was merged from the two earlier prototype notebooks

Two earlier notebooks built the same idea in a smaller form. **Prototype 1** (`mlcybersee.ipynb`): HMAC honeytokens, a policy monitor, a hand-made dataset, a Random Forest, then a three-model comparison with a template-grouped split. **Prototype 2** (`mlcyberseeeee.ipynb`): the same monitor and models, a {{p2_rows}}-row dataset from {{p2_templates}} sentence templates split {{p2_split}}, and a new hybrid monitor (HMAC rule OR ML). This project keeps its own pipeline and takes only the parts that add something.

| Taken from the prototypes | Where it lives now |
|---|---|
| Intent-language word lists (injection words, transfer verbs) and word count | three features in `features.py` (`injection_words`, `transfer_words`, `word_count`), a new "intent language" feature group |
| 30 instruction-style message templates, two of them shared by both classes | the `nl_benign` and `nl_attack` call types in `scenarios.py` |
| Template-grouped splitting (`GroupShuffleSplit`) from prototype 1 | `run_group_eval.py` (StratifiedGroupKFold) and the leakage-check step in the dashboard and notebook |
| False-negative rate and training time as reported metrics | `fnr` in `lab.metrics`, `train_s` in the model table |
| "True token / tampered token / fake token" check and 8 test scenarios | `token_authenticity()` in `lab.py` (dashboard Scenario library tab, notebook section 12) and scenarios 17 to 19 |
| "Unknown tool is blocked" policy rule | `Monitor.inspect` (policy rule before any detector) |
| **"Invalid or tampered honeytoken" blocks the call** (prototype 2) | `hmac_strict_alert` in `detectors.py`, the "HMAC strict" row everywhere, monitor mode `hmac_strict` |
| **Hybrid monitor, HMAC OR ML, with a "detected by" column** (prototype 2) | `hybrid_strict` (strict rule OR Random Forest), the Hybrid row with "caught by", the "who caught it" table in notebook Section 10, `Decision.detectors` in the monitor |
| `tool_calls_dataset.csv` idea | `examples/my_calls_*.csv`, ready-to-upload labelled CSVs made by `make_examples.py` |
| 80/20 versus 70/30 question | `run_split_study.py`, decision in `docs/SPLIT_STUDY.md` (80/20 used, study cannot separate them) |

**What the two additions do here (measured, not assumed).** The proposed detector in this project was already "HMAC rule OR ML with HMAC features", so prototype 2's hybrid is a variant of it that swaps in the strict rule. On the synthetic realistic tier the strict rule keeps the plain rule's recall ({{d_st_rec}}) but its precision falls from {{d_hd_prec}} to {{d_st_prec}} and false positives rise from {{d_hd_fpr}} to {{d_st_fpr}}, because the generator labels fake look-alike tokens as benign. The hybrid scores F1 {{d_hy_f1}} against {{d_prop_f1}} for the proposed detector. In the scenario library the strict rule catches the tampered token (scenario 17) and wrongly blocks the benign fake one (scenario 3). Whether a fake token counts as a leak is a policy choice; both rules are shown so the trade-off is visible.

**Deliberately not taken.**
- Prototype 1's first dataset scored {{p1_first_acc}} on {{p1_first_n}} test rows because each label was decided by the same keywords the features counted. Its second dataset scored {{p1_lr_acc}} to {{p1_dt_acc}} accuracy partly because the template split left the test set {{p1_test_attack_pct}} attacks ({{p1_test_attacks}} of {{p1_test_n}}) while the training set was {{p1_train_attack_pct}}. This project keeps stratified, balanced folds and tests templates separately.
- Prototype 2 reports Logistic Regression F1 {{p2_lr_f1}}, Decision Tree {{p2_dt_f1}} and Random Forest {{p2_rf_f1}} on its {{p2_rows}} rows, but those rows are {{p2_templates}} sentences repeated, split at random, with only {{p2_features}} features and perfectly balanced classes, so templates appear in both train and test. Its group-aware split from prototype 1 was dropped there. The numbers are not comparable with this project's.
- Prototype 2's hybrid blocks the public-catalogue request in its own test (case 4, risk 64.76%): the OR rule inherits every ML false alarm.

**Changes I made to the prototypes' rules.** Benign instruction calls may carry a honeytoken only when sent to a trusted destination, so labels stay consistent with the HMAC rule (the prototypes labelled benign calls with tokens sent externally as normal). The prototypes' single string-match policy is replaced by the allow-list policy in `policy.py`. The prototypes use a full 64-hex signature; this project keeps 12 hex (48 bits), which is enough for a demo and shorter to read.
