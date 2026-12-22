# Demo script (about 6 minutes) and reviewer hands-on

Before you start: run `python preflight.py` (must print READY), start `streamlit run dashboard.py`, open http://localhost:8501. Keep the Colab notebook open in another tab as a fallback.

## Script
| Time | Tab / action | Say |
|---|---|---|
| 0:00 | README diagram | "Agents read untrusted documents and call tools. A hidden instruction can make one email a secret to an attacker. My monitor sits between the agent and its tools and blocks those calls." |
| 0:40 | **Injected-agent demo**, press Run agent | "The document hides an instruction. The agent obeys. The monitor blocks the email to the attacker and allows the normal one, and says why." |
| 1:20 | Terminal: `python train.py` | "Here is the ML pipeline: data, features, missing-value imputation, stratified split, training, train versus test scores, confusion matrix, feature importance." Point at the train/test gap (train F1 {{tr_f1}}, test {{te_f1}}, a gap of {{tr_te_gap}}): "some overfitting; the test number is the one to trust." |
| 2:00 | **ML walkthrough** tab | "Ten steps, all computed live: problem framing, data with the injected anomalies, the {{n_features}} features, imputation and scaling, the stratified split, why each of the five models, train versus test scores with 5-fold cross-validation, confusion matrix and ROC, feature importance and the model's actual mistakes, the template-leakage check, and how far to trust the numbers." Open Steps 3, 7 and 9. |
| 2:50 | **Models** tab | "Five classifiers, same data and preprocessing, five seeds. Random Forest (F1 {{rf_f1}}) and Gradient Boosting ({{gb_f1}}) lead; Logistic Regression ({{lr_f1}}), Decision Tree ({{dt_f1}}) and the SVM ({{svm_f1}}) are weaker. Random Forest is slowest per call." Show the threshold slider: lower it and recall rises while false positives rise. |
| 3:30 | **Scenario library**, press Compare token types, then Run all scenarios | "A true, tampered and fake token go to the same place. Only the true one is caught by the plain HMAC rule; the strict rule also catches the tampered and fake ones, at the price of false alarms on harmless look-alikes. Then Run all scenarios: {{n_scen}} hand-written cases, wrong answers in red. Keyword scanning gets {{sc_kw}} right, the HMAC rule {{sc_hm}}, the strict rule {{sc_st}}, the five ML models {{sc_ml_min}} to {{sc_ml_max}}, and the hybrid {{sc_hy}}." Walk through one row each: a keyword false alarm, an encoded leak the HMAC rule misses, and one the models get wrong. |
| 4:30 | **Models** tab, leave-one-out table | "These scores are on synthetic data, so I also tested attack types the model never saw. {{loo_zero_most}} were missed completely by at least three of the five models." |
| 5:15 | **Try it yourself** or **Start here** | Hand the laptop to the reviewer (see below). |
| 5:50 | Limits | "Validation on {{ext_n}} real calls from InjecAgent and AgentDojo scored lower, with many false positives: the synthetic scores are an upper bound." (`docs/EXTERNAL_VALIDATION.md`) |

## Reviewer hands-on
- **Quick random test:** on the **Start here** tab press "Surprise me (random example)". It picks one of {{n_examples}} examples ({{n_scen}} scored scenarios plus {{n_practice}} practice examples P1 to P12). Ask the reviewer to guess first.
- **A. Craft a call** (Try it yourself): the sidebar shows a planted token. Copy it into the arguments, change the destination, tick or untick "session tainted", press Inspect. All detectors answer, plus the signals the monitor saw.
- **B. Challenge:** "Give me a random tool call", guess Allow or Block, press Reveal and compare with the truth and the models.
- **C. Batch CSV:** press "Download 12-row example (with labels)" and upload it straight back: its tokens are already valid and the `label` column makes the dashboard print accuracy, recall and F1. Or download the template, edit rows, upload, download predictions.

## Expected behaviour (verified on one run with the seed-0 models; a token ID is random, so a borderline case can flip)
| Scenario | Keyword | HMAC rule | HMAC strict | Random Forest | Hybrid |
|---|---|---|---|---|---|
{{expected_table}}

Overall on the {{n_scen}} scenarios (one run): keyword {{sc_kw}} correct, HMAC rule {{sc_hm}}, HMAC strict {{sc_st}}, Logistic Regression {{sc_lr}}, Decision Tree {{sc_dt}}, Random Forest {{sc_rf}}, Gradient Boosting {{sc_gb}}, SVM {{sc_svm}}, hybrid {{sc_hy}}.

Token comparison to an attacker (one run), who blocks what:
- True token: {{tk_true}}.
- Tampered token (last character changed): {{tk_tamp}}.
- Fake token (right shape, never issued): {{tk_fake}}.
- Truncated token (first half only): {{tk_trunc}}.
- Plain text, no token: {{tk_plain}}.

The plain HMAC rule's miss on tampered and fake tokens is by design: it only trusts tokens it issued. The strict rule closes that gap and adds false alarms (scenario 3 is a benign fake token it blocks).

## If the examiner asks (short answers)
- **"Are the {{n_scen}} scenarios an independent test?"** No. I wrote them, and they mirror the categories in the generator. Ask the reviewer to craft their own calls: that is the real out-of-distribution test.
- **"Why are your scores so high?"** In-distribution scores on synthetic data. I did not tune the data to hit a number. Point to the leave-one-attack-out misses, the label-shuffle check (F1 {{shuf_f1}}) and the harder tiers.
- **"Why not 100%?"** The realistic tier has benign calls that look like attacks (bulk exports, key pasted to a vendor) and attacks that look benign (one record to a partner, relay via an allowed host).
- **"Is the agent real?"** No, a rule-based stand-in. The monitor only needs tool, destination and arguments.
- **"What is the original idea?"** Canary tokens verified with HMAC come from prior work such as the open-source Assay benchmark. My contribution is the ML layer, the five-model comparison, the strict and hybrid variants taken from my earlier prototype, and the evaluation of where each detector fails. (Edit this line to match what you actually did.)

## If something breaks live
- Dashboard will not start: use the Colab notebook (Section 12) or run `python train.py` in the terminal.
- A scenario flips: say "the model is probabilistic near its threshold" and move on.
- No Wi-Fi: nothing in the demo needs it. The Groq row, if present, reads saved answers.
