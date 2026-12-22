# File guide: what every file does and why it exists

Read `START_HERE.md` first. This page lists every file. "Run it?" says whether a newcomer needs to touch the file.

## 1. The three ways to use the project
| You want to... | Open this | How |
|---|---|---|
| Read how the ML works and play with it in the browser, no install | `HoneytokenMonitor_ML.ipynb` | Upload to Google Colab, Runtime > Run all, upload the zip when asked |
| Click around a full app (best for a live demo) | `dashboard.py` | `pip install -r requirements.txt`, then `streamlit run dashboard.py`, then open http://localhost:8501 |
| See the training in a terminal | `train.py` | `python train.py` |

## 2. Top-level files
| File | What it does | Why it exists | Run it? |
|---|---|---|---|
| `START_HERE.md` | One-page guide for a newcomer, including the optional Groq setup | so nobody has to guess where to begin | read |
| `README.md` | Project overview, results table, file table | the front page of the project | read |
| `HoneytokenMonitor_ML.ipynb` | Colab/Jupyter notebook ({{n_cells}} cells): data, features, five models, evaluation, checks, a point-and-click lab (Section 12) and an optional Groq step (Section 14) | shows the ML cell by cell; hands-on part inside the notebook | yes |
| `dashboard.py` | Streamlit app with 8 tabs (Start here, Results, ML walkthrough, Models, Scenario library, Try it yourself, Injected-agent demo, Event log) | the live demo and reviewer hands-on | yes |
| `ml_tab.py` | The "ML walkthrough" tab of the dashboard (10 steps, all computed live) | keeps `dashboard.py` short | no, used by the dashboard |
| `train.py` | Trains one Random Forest on the realistic dataset and prints 8 labelled steps; saves `models/rf_monitor.joblib` | the simplest, readable view of "where the model trains" | yes |
| `preflight.py` | Self-check: runs tests, checks result files exist, drives the dashboard headlessly. Prints READY when all is well | run it before a demo | yes, before the demo |
| `check_docs.py` | Verifies the documents against the result files (placeholders filled, numbers match, files exist) | so the documents cannot drift from the results | before submitting |
| `requirements.txt` | Python packages needed | so installs are one command | once |

## 3. The code package `src/honeymon/` (the actual system)
| File | What it does | Why |
|---|---|---|
| `honeytoken.py` | Makes and checks tokens `sk-canary-<ID>-<TAG>`; TAG = first 12 hex of HMAC-SHA256(secret key, ID); finds tokens hidden by URL, base64 or hex encoding | the cryptographic core: a token can be verified without storing a list |
| `policy.py` | The allow-list: trusted mail domains, hosts, database tables, sensitive tables | defines what "an unauthorised destination" means |
| `types.py` | The `ToolCall` record (tool, destination, text, tainted, hour, recipients, category, label, group) | one shared shape for every call |
| `scenarios.py` | Generates the synthetic dataset: 3 difficulty tiers; the realistic tier has {{n_attack_types}} attack types, {{n_benign_types}} benign types, instruction-style calls and injected anomalies (missing values, outliers, corrupt entries) | there is no public dataset of tool calls with planted tokens, so the data is generated, with deliberate overlap and noise |
| `features.py` | Turns a call into {{n_features}} numbers in 5 groups (session taint, destination, content statistics, HMAC result, intent language) | what the models actually learn from |
| `detectors.py` | The keyword baseline, the HMAC rule, the strict HMAC rule (`hmac_strict_alert`, blocks tampered or fake tokens), and `MLModel` (Random Forest pipeline) | the baselines the ML must beat, and the variant taken from the second prototype |
| `lab.py` | The five models (`make_models`), metrics, `verdict_table` (rules, models and the hybrid with its "caught by" column), the {{n_scen}}-scenario library, {{n_practice}} practice examples, token comparison, CSV scoring | shared engine for the dashboard, the notebook and the scripts |
| `widgets_lab.py` | Point-and-click lab for Jupyter/Colab (4 tabs, Surprise me button) | the hands-on part inside the notebook |
| `monitor.py` | The runtime monitor between agent and tools: allow/block, reasons, which layer caught the call, a JSONL log; blocks unknown tools | the "product" part of the project |
| `agent_sim.py` | A rule-based stand-in for an AI agent that obeys injected instructions | lets the demo run without an LLM or an API key |
| `external.py` | Builds {{ext_n}} real tool calls from InjecAgent and AgentDojo for the external check | the only non-synthetic evidence in the project |
| `llm_judge.py` | Optional Groq LLM detector: builds the prompt, masks token ids, reads and writes the answer cache, calls Groq only if `GROQ_API_KEY` is set | answers "why not just ask an LLM?" with a measured comparison |
| `config.py` | `TEST_SIZE = 0.2` (standard 80/20) and `N_CALLS = 2000` dataset size | one place to change shared settings |
| `__init__.py` | Marks the folder as a package | Python requirement |

## 4. Experiment and build scripts (run from the project folder; each writes to `results/` or `docs/`)
| Script | What it does | Time |
|---|---|---|
| `run_experiments.py --difficulty realistic` | 5 seeds: detector comparison (including the strict and hybrid variants), ablation, leave-one-attack-out, per-category recall. Also `hard` and `standard` | ~4 min each |
| `run_model_comparison.py --difficulty realistic` | Five-model table, label-shuffle sanity check, confusion matrices, latency | ~2 min |
| `run_split_study.py` | Compares 80/20 with 70/30 against a 10-fold CV reference | ~2 min |
| `run_group_eval.py` | Template-grouped cross-validation (leakage check) | ~1 min |
| `run_external.py` | Tests the trained models on {{ext_n}} real benchmark calls without retraining (needs `agentdojo`) | ~1 min |
| `run_llm_eval.py` | Optional: sends the {{n_scen}} scenarios and the {{ext_n}} external calls (both settings) to Groq once; fills `llm_cache/` and `results/llm/` (needs `GROQ_API_KEY`) | ~2 min |
| `make_figures.py <tier>` | Draws the figures in `results/<tier>/figures/` | seconds |
| `make_report.py` | Rebuilds `docs/REPORT.md` and the README results block from the result files | seconds |
| `make_docs.py` | Renders every hand-written document from `docs_src/` with numbers read from `results/` | ~1 min |
| `make_notebook.py` | Rebuilds `HoneytokenMonitor_ML.ipynb` from its source | seconds |
| `make_examples.py` | Rebuilds the two example CSVs | seconds |
| `build_pack.py` | Builds `Honeytoken_Project_Pack.pdf` from the documents in reading order (needs pandoc and wkhtmltopdf) | seconds |

You do **not** need to run these: the results are already saved. Run them only to reproduce the numbers. To edit a hand-written document, edit its template in `docs_src/` and run `make_docs.py`; editing `docs/` directly will be overwritten.

## 5. Results (outputs, never inputs; `results/<tier>/` with tiers realistic, hard, standard)
| File | Contents |
|---|---|
| `summary.csv` | Detector comparison (keyword, HMAC, ML, proposed, strict HMAC, hybrid), mean and std over 5 seeds |
| `model_comparison.csv`, `model_comparison_all.csv` | Five-model scores: accuracy, precision, recall, F1, ROC-AUC, FPR, FNR, train time, latency (mean/std and per seed) |
| `model_loo.csv`, `model_loo_pivot.csv`, `leave_one_out.csv` | Recall when each attack type is held out of training |
| `ablation.csv` | Score when one feature group is removed |
| `feature_importance.csv` | Random Forest importances |
| `per_category.csv` | Recall per attack type, false alarms per benign type, for every detector |
| `group_cv.csv`, `group_cv_all.csv` | Template-grouped versus random cross-validation (realistic only) |
| `shuffle_check.json` | Score with shuffled labels (should be near chance) |
| `dataset_seed0.csv` | The raw labelled dataset for seed 0: show this when asked "what is your data?" |
| `seed0_test_predictions.csv`, `pr_curve.csv`, `all_seeds.csv`, `headline.json` | Per-call predictions, curve data, raw per-seed rows, headline numbers |
| `monitor_log.jsonl` | The monitor's event log, shown in the dashboard's Event log tab |
| `figures/` | fig1 comparison, fig2 recall by attack, fig3 leave-one-out, fig4 importances, fig5 confusion matrices |
| `results/split_study.csv`, `split_study.json` | 80/20 versus 70/30 study |
| `results/external/*.csv` | External validation: per-detector scores (including strict and hybrid), per-category accuracy, seed-0 predictions |
| `results/llm/llm_summary.csv` | LLM judge scores (exists only after the Groq run) |
| `results/doc_facts.json` | Every number inserted into the documents by `make_docs.py` |

## 6. Data and models
| Path | What it is |
|---|---|
| `data_external/injecagent/` | The InjecAgent attacker cases and simulated responses used to build the external test (MIT licence included) |
| `models/rf_monitor.joblib` | The Random Forest saved by `train.py` |
| `llm_cache/llm_cache.jsonl` | Saved Groq answers keyed by a hash of the call (token ids masked), so demos run offline (exists only after the Groq run) |
| `examples/my_calls_dashboard.csv`, `examples/my_calls_notebook.csv` | 12-row labelled example calls for the CSV upload. Tokens are valid only under the matching demo key, so use the dashboard file in the dashboard and the notebook file in the notebook |
| `docs_src/` | Templates of the hand-written documents |

## 7. Documents (`docs/`)
| File | Use |
|---|---|
| `REPORT.md` | The project report (generated; tables come from results) |
| `DEMO_SCRIPT.md` | Six-minute demo script, reviewer hands-on guide, expected outputs, rehearsal checklist |
| `SPLIT_STUDY.md` | Why 80/20 |
| `EXTERNAL_VALIDATION.md` | Real-benchmark test, what is real and what is mine, limits |
| `PROTOTYPE_INTEGRATION.md` | What was merged from the two earlier notebooks and what was left out |
| `FILE_GUIDE.md` | This page |

The same documents, in reading order, are in `Honeytoken_Project_Pack.pdf`.

## 8. Tests (`tests/`)
{{n_tests}} tests. `test_honeymon.py` checks tokens, detectors and the monitor. `test_lab.py` checks the dataset, the five models, the scenario library, the token comparison, example CSVs and the widget lab. `test_strict.py` checks the strict rule, the monitor's "caught by" output and the hybrid row. `test_llm.py` checks the LLM judge with a mocked API (no key, no network) and the practice examples. Run `python -m pytest tests`.
