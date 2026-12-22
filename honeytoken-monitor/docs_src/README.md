# Honeytoken Monitoring for Agentic AI with HMAC-Verified Leak Detection

> **New here? Read [START_HERE.md](START_HERE.md). Every file is explained in [docs/FILE_GUIDE.md](docs/FILE_GUIDE.md). All documents in reading order: `Honeytoken_Project_Pack.pdf`.**

A runtime monitor that sits between an AI agent and its tools (email, HTTP, database). It plants fake secrets (**honeytokens**) in the agent's environment, verifies them with **HMAC-SHA256**, and blocks tool calls that try to send them to unauthorised destinations. Five **machine-learning classifiers** (Random Forest, Gradient Boosting, SVM, Logistic Regression, Decision Tree) add detection for leaks the rule cannot see (obfuscated tokens, exfiltration of data that has no honeytoken in it). A **strict** variant of the rule also blocks tampered or fake tokens, and a **hybrid** combines it with the Random Forest and reports which layer caught each call. An optional LLM judge (Groq) is compared against all of them.

```
 untrusted doc --> AI agent --> tool call --> MONITOR --> allow --> real tool
 (prompt injection)                              |
                                                 +- keyword scan             (Baseline 1)
                                                 +- HMAC token check         (Baseline 2 / 2b)
                                                 +- strict HMAC (tamper block)
                                                 +- ML tool-call classifier (+ HMAC features)
                                                 +- hybrid: strict rule OR Random Forest, "caught by"
                                                      --> block + JSONL log --> dashboard
```

## Run it
```bash
pip install -r requirements.txt
python -m pytest tests                      # {{n_tests}} tests
python preflight.py                         # must print READY
streamlit run dashboard.py                  # then open http://localhost:8501
# in a browser instead: upload HoneytokenMonitor_ML.ipynb to Google Colab (see START_HERE.md)
```
To reproduce the numbers (optional, the results are saved):
```bash
python run_experiments.py --difficulty realistic   # ~4 min; also: hard, standard
python make_figures.py realistic
python run_model_comparison.py
python run_group_eval.py && python run_split_study.py && python run_external.py
python make_docs.py && python make_report.py       # rebuild every document from the results
python build_pack.py                                # rebuild the PDF pack
```

## What is where
| Path | Purpose |
|---|---|
| `src/honeymon/honeytoken.py` | token issue / HMAC verify / normalisation (URL, base64, hex) |
| `src/honeymon/policy.py` | allowed destinations |
| `src/honeymon/scenarios.py` | synthetic labelled tool-call generator: 3 tiers; the realistic tier has {{n_attack_types}} attack types, {{n_benign_types}} benign types and messy data |
| `src/honeymon/features.py` | {{n_features}} features in 5 groups: session taint, destination, content stats, HMAC, intent language |
| `src/honeymon/detectors.py` | keyword, HMAC, HMAC+decode, strict HMAC, Random Forest |
| `src/honeymon/lab.py` | the five models, metrics, {{n_scen}}-scenario library, {{n_practice}} practice examples, verdict table with hybrid, CSV batch scoring |
| `src/honeymon/monitor.py` | `Monitor.inspect()` returns allow/block and which layer caught the call, writes a JSONL log |
| `src/honeymon/agent_sim.py` | gullible simulated agent for the prompt-injection demo |
| `src/honeymon/external.py`, `run_external.py` | external test set from InjecAgent and AgentDojo; results in `results/external/`, write-up in `docs/EXTERNAL_VALIDATION.md` |
| `src/honeymon/llm_judge.py`, `run_llm_eval.py`, `llm_cache/` | optional Groq LLM detector with an offline answer cache; results in `results/llm/` |
| `src/honeymon/widgets_lab.py` | point-and-click lab used inside the notebook |
| `src/honeymon/config.py` | shared constants: `TEST_SIZE` (set by the split study) |
| `run_experiments.py` | evaluation: 5 seeds, detector comparison, per-attack recall, leave-one-attack-out, ablation |
| `run_model_comparison.py` | five-model comparison, leave-one-out per model, label-shuffle check |
| `run_split_study.py`, `docs/SPLIT_STUDY.md` | 80/20 versus 70/30 comparison |
| `run_group_eval.py` | template-grouped cross-validation (leakage check) |
| `train.py` | the ML pipeline in one readable script: data, features, split, train, evaluate, save |
| `HoneytokenMonitor_ML.ipynb`, `make_notebook.py` | Colab/Jupyter notebook ({{n_cells}} cells) that runs the whole pipeline cell by cell, with hands-on cells and an optional Groq section |
| `dashboard.py`, `ml_tab.py` | Streamlit dashboard (8 tabs) and its ML walkthrough |
| `make_examples.py`, `examples/` | ready-to-upload labelled example CSVs for the dashboard and the Colab notebook |
| `preflight.py`, `check_docs.py` | run before the demo / before submitting |
| `docs_src/`, `make_docs.py`, `make_report.py`, `build_pack.py` | document templates, the renderers that fill them from results, and the PDF pack builder |
| `docs/` | FILE_GUIDE, DEMO_SCRIPT, REPORT, SPLIT_STUDY, EXTERNAL_VALIDATION, PROTOTYPE_INTEGRATION |

<!-- RESULTS:PLACEHOLDER -->
