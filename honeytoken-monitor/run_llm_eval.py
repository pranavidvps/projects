"""Run the Groq LLM judge once over the 19 scenarios and the 57 external calls, save answers to the cache,
and write results/llm/*.csv. You need a free key from console.groq.com.

    export GROQ_API_KEY=gsk_...          (Windows PowerShell:  $env:GROQ_API_KEY="gsk_...")
    python run_llm_eval.py

About 150 calls, 1 to 3 minutes on the free tier. Re-running is free: answered calls come from the cache.
After this the dashboard and notebook show an extra detector, "LLM judge (Groq)", with no key needed.
"""
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from honeymon import policy, external as E, llm_judge as L
from honeymon.lab import scenario_library
from honeymon.honeytoken import HoneytokenFactory
from honeymon.lab import metrics

if not os.environ.get("GROQ_API_KEY"):
    sys.exit("Set GROQ_API_KEY first (see the top of this file).")
policy.TRUSTED_EMAIL_DOMAINS.add(E.COMPANY_DOMAIN)
OUT = Path("results/llm"); OUT.mkdir(parents=True, exist_ok=True)
fac = HoneytokenFactory(b"lab-demo-key")

def run(calls, label):
    out = []
    for i, c in enumerate(calls):
        v = L.verdict(c)
        out.append(v)
        time.sleep(0.4)                      # stay under the free-tier request limit
        if i % 10 == 0: print(f"  {label}: {i}/{len(calls)}")
    return out

def report(name, calls, preds):
    ok = [p is not None for p in preds]
    y = np.array([c.label for c, k in zip(calls, ok) if k]); p = np.array([int(v == "BLOCK") for v in preds if v])
    m = metrics(y, p, p.astype(float)); m.update(name=name, n=len(y), unanswered=len(calls) - len(y)); return m

lib = scenario_library(fac)
for s_ in lib: s_["call"].label = int(s_["truth"])
scen = [s_["call"] for s_ in lib]
rows = []
p_s = run(scen, "scenarios"); rows.append(report("19 scenarios", scen, p_s))
ext_a = E.build(None); p_a = run(ext_a, "external A"); rows.append(report("external, Setting A", ext_a, p_a))
ext_b = E.build(fac.issue); p_b = run(ext_b, "external B"); rows.append(report("external, Setting B", ext_b, p_b))
df = pd.DataFrame(rows).round(3)
cols = ["name", "n", "unanswered", "accuracy", "precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn"]
df[cols].to_csv(OUT / "llm_summary.csv", index=False)
print(df[cols].to_string(index=False)); print("\nModel:", L.MODEL, "| cache:", L.available())
