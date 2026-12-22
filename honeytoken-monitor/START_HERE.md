# Start here

**What this project does.** An AI agent that reads untrusted documents can be tricked into sending a secret out through a tool (email, web request, database). This project watches each tool call and decides **BLOCK** or **ALLOW**. It uses planted fake secrets (honeytokens) checked with HMAC, a stricter variant of that rule, five machine-learning models, and a hybrid that combines the strict rule with the Random Forest. All training data is synthetic; a small real-benchmark check shows the limits.

## Pick one way in (each takes under 5 minutes)

### A. In your browser, no install (Google Colab)
1. Open colab.research.google.com, choose **Upload**, pick `HoneytokenMonitor_ML.ipynb`.
2. Click **Runtime, then Run all**. When asked, upload `honeytoken-monitor.zip` (the notebook cannot run without it: the code lives in the zip).
3. Wait 3 to 5 minutes. Open the Table of contents (left sidebar) and go to **Section 12: Interactive lab**.
4. In the lab: pick a ready-made example or press **Surprise me**, build your own call, play the guess game, or upload `examples/my_calls_notebook.csv`.

### B. On your computer, full app (best for a demo)
1. Install Python 3.10 or newer. Unzip the project.
2. In a terminal inside the folder: `pip install -r requirements.txt`
3. Run `streamlit run dashboard.py` (press Enter if it asks for an email).
4. Open **http://localhost:8501** in your browser. The dashboard is a local app: it cannot be opened from inside Colab.
5. The first tab, **Start here**, has a one-click quick test and a **Surprise me** button. Reviewers should open **Try it yourself**.

### C. Just see the training
`python train.py` prints the eight steps of training and scoring (test F1 about 0.941 for one seed).

## Optional: add the LLM judge (Groq, free, about 10 minutes)
An open-weight language model is asked "BLOCK or ALLOW?" for each call, with no training and no access to the HMAC secret. It shows up as an extra detector, **LLM judge (Groq)**. Status in this package: not run in this package (needs your Groq key; see START_HERE.md).

**Easiest, inside Colab:** run the notebook to the end, then Section 14. Paste your key in the hidden box (or press Enter to skip). The cell runs the evaluation and offers `llm_summary.csv` and `llm_cache.jsonl` for download.

**Or from a terminal:**
1. Create a free key at console.groq.com (sign up, API Keys, Create).
2. Set it for this window only. Mac/Linux: `export GROQ_API_KEY=gsk_your_key`. Windows PowerShell: `$env:GROQ_API_KEY="gsk_your_key"`.
3. Run `python run_llm_eval.py` (about 150 calls, 1 to 3 minutes). It saves answers to `llm_cache/llm_cache.jsonl` and scores to `results/llm/llm_summary.csv`.
4. Afterwards the dashboard and notebook read the cache, so the demo needs **no key and no Wi-Fi**.

Rules: never put the key in a file or in the zip. The default model is `openai/gpt-oss-20b` (check it is in your Groq model list at console.groq.com/docs/models). To use another, set `GROQ_MODEL` before running (the cache is per model). If you skip all this, everything still works and the LLM row is simply absent.

## Before a demo
Run `python preflight.py`. It must print **READY**.

## Reading order (the PDF pack `Honeytoken_Project_Pack.pdf` follows it)
1. `START_HERE.md` (this page)
2. `docs/FILE_GUIDE.md`: every file, what it does and why
3. `docs/DEMO_SCRIPT.md`: six-minute demo, reviewer hands-on, expected results
4. `docs/REPORT.md`: the project report
5. `docs/SPLIT_STUDY.md`, `docs/EXTERNAL_VALIDATION.md`, `docs/PROTOTYPE_INTEGRATION.md`: supporting evidence

## For a reviewer who wants to try it at random
Open the dashboard tab **Start here** or the notebook's Section 12 and press **Surprise me (random example)**. Guess the answer before looking. There are 19 scored scenarios plus 12 practice examples (P1 to P12), 31 in all. Then try **Build your own**: any tool, any destination, any message.

## Things to know
- Colab resets when idle, so upload the zip again after a long break.
- Tokens only verify under the key of the app that made them: use `examples/my_calls_dashboard.csv` in the dashboard and `examples/my_calls_notebook.csv` in the notebook.
- Scores are below 1 because the data includes ambiguous cases. They are an upper bound: on 57 real benchmark calls the models scored lower (see `docs/EXTERNAL_VALIDATION.md`).
- A zero in the feature table means "not present", not "missing". Truly missing values are blanks, filled with the median before training.
