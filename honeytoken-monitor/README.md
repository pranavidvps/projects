# Honeytoken Monitoring for Agentic AI

> **Team project (Team 1).** This folder contains the machine-learning notebook only.
> The supporting `honeymon` Python package, result files and example CSVs that the
> notebook imports are not included here, so the notebook will not run on its own.
> The saved outputs show the results of the last full run.

## The problem

AI agents that read emails, web pages and databases can be tricked by injected
instructions into sending secrets to an attacker. This project plants **honeytokens**
(fake API keys that look like `sk-canary-<ID>-<TAG>`) and checks every outgoing
tool call (email, HTTP, database) to decide whether it is leaking data.

The token's `TAG` is the first 12 hex characters of `HMAC-SHA256(secret, ID)`, so a
monitor can verify a token without storing a list of issued tokens.

## What the notebook does

1. **Generates a synthetic dataset** of 2,000 agent tool calls (25% attacks). It
   includes hard cases on purpose: benign calls that look like attacks, attacks that
   look benign (encoded, split, paraphrased or low-and-slow leaks), missing values
   and messy text.
2. **Engineers 35 features** in six groups: session taint, destination (allow-list,
   look-alike domains, raw IPs), content statistics (entropy, base64/hex blobs, PII
   patterns), tool/method/SQL, instruction language and the HMAC check.
3. **Trains and compares five classifiers**: Logistic Regression, Decision Tree,
   Random Forest, Gradient Boosting and SVM. Each uses a scikit-learn pipeline that
   imputes missing values on training data only, plus balanced class weights.
4. **Tests whether the numbers can be trusted**:
   - train vs 5-fold cross-validation vs test, to check for overfitting
   - a label-shuffle sanity check, which should fall to chance
   - template-grouped splits (`StratifiedGroupKFold`), to catch memorised wording
   - leave-one-attack-type-out, to test attacks the model has never seen
   - 57 real benchmark calls from AgentDojo
5. **Compares against rule-based detectors** (keyword scan, HMAC rule, strict HMAC
   rule) and an **LLM judge** (an open-weight model via Groq, with no training).
6. **Interactive lab** (ipywidgets) for scoring your own example calls.

## Key results

| Detector | Synthetic test F1 | Real benchmark F1 | Real benchmark FPR |
|---|---:|---:|---:|
| Random Forest | **0.949** | 0.91 | 0.35 |
| Gradient Boosting | 0.944 | 0.88 | 0.38 |
| Hybrid (strict HMAC OR Random Forest) | n/a | **0.91** | 0.35 |
| HMAC rule alone | n/a | 0.00 | 0.00 |
| Keyword scan | n/a | 0.18 | 0.00 |

On the real calls the models catch most attacks, but they also block about a third of
normal calls, because real benign email often goes to outside domains. **Treat the
synthetic scores as an upper bound.** The HMAC rules caught none of the real benchmark
attacks, so on that data the ML signals did all of the detection.

The analysis also found a gap. A tampered or fake token fails HMAC verification, so
the plain HMAC rule lets it through. The strict rule closes that gap by blocking any
token-shaped string that fails verification.

## Stack

Python · scikit-learn · pandas · NumPy · Matplotlib · ipywidgets · Google Colab ·
AgentDojo · Groq API
