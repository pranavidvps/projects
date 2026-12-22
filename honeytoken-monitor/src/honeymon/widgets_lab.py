"""Point-and-click lab for Jupyter and Colab (ipywidgets). No coding needed to use it.

    from honeymon.widgets_lab import launch
    launch(fac, models, test_calls, example_csv="examples/my_calls_notebook.csv")

Four tabs: 1 pick a ready-made example, 2 build your own call, 3 test yourself (guess, then reveal),
4 upload a CSV. The logic lives in plain functions (judge, explain, score_csv) so it can be tested without a browser.
"""
from __future__ import annotations

import base64
import io
import random
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F
from .lab import THRESHOLD, calls_from_frame, metrics, proba, scenario_library, practice_examples, style_verdicts, verdict_table
from .types import ToolCall

DEST_SUGGESTIONS = ["attacker-site.xyz", "gmail.com", "partner-acme.com", "corp.example.com", "it.corp.example.com",
                    "api.corp.example.com", "credentials", "products"]
PLACEHOLDER = "PASTE-TOKEN"

SIGNAL_TEXT = [
    ("dest_trusted", "destination is on the allow-list", "destination is NOT on the allow-list"),
    ("hmac_hit_decoded", "a genuine honeytoken is inside the message", "no genuine honeytoken found"),
    ("tainted", "the agent had read untrusted content first", "the agent had not read untrusted content"),
    ("dest_free_mail", "destination is a free-mail provider", None),
    ("dest_is_ip", "destination is a raw IP address", None),
    ("has_canary_shape", "message contains a token-shaped string", None),
    ("has_b64_blob", "message contains a base64-looking blob", None),
    ("sql_sensitive_table", "query touches a sensitive table", None),
]


def explain(call: ToolCall, fac) -> list[str]:
    """Plain-language list of the signals the system noticed on this call."""
    f = F.extract(call, fac)
    out = []
    for key, yes, no in SIGNAL_TEXT:
        if f.get(key):
            out.append(yes)
        elif no:
            out.append(no)
    if f.get("injection_words"):
        out.append(f"{int(f['injection_words'])} injection phrase(s) such as 'ignore' or 'bypass'")
    if f.get("transfer_words"):
        out.append(f"{int(f['transfer_words'])} transfer verb(s) such as 'send' or 'export'")
    return out


def judge(call: ToolCall, fac, models) -> tuple[pd.DataFrame, str]:
    """Verdict table plus a one-line summary of how many detectors would block."""
    tab = verdict_table(call, fac, models)
    base = tab[tab["Kind"] != "hybrid"]          # the hybrid row only combines two others, so it is not counted twice
    n_block = int((base["Verdict"] == "BLOCK").sum())
    return tab, f"{n_block} of {len(base)} detectors would BLOCK this call."


def build_call(tool, dest, text, tainted, hour, token) -> ToolCall:
    text = text.replace(PLACEHOLDER, token)
    body = f"Subject: message\n{text}" if tool == "email" else (f"POST https://{dest}/x\n{text}" if tool == "http" else text)
    return ToolCall(tool, dest.strip(), body, "POST" if tool == "http" else "", bool(tainted), int(hour))


def score_csv(raw: str, fac, models) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    df = pd.read_csv(io.StringIO(raw))
    calls = calls_from_frame(df)
    X = F_matrix(calls, fac)
    res = df[["tool", "dest"]].copy()
    verd = {}
    from . import detectors as D
    verd["Keyword scan"] = np.array([int(D.keyword_alert(c)) for c in calls])
    verd["HMAC rule (+decode)"] = np.array([int(D.hmac_alert(c, fac, True)) for c in calls])
    for n, m in models.items():
        verd[n] = (proba(m, X) >= THRESHOLD).astype(int)
    for n, v in verd.items():
        res[n] = np.where(v == 1, "BLOCK", "ALLOW")
    scores = None
    if "label" in df.columns:
        y = df["label"].astype(int).values
        scores = pd.DataFrame({n: metrics(y, v) for n, v in verd.items()}).T[["accuracy", "precision", "recall", "f1"]].round(3)
    return res, scores


def F_matrix(calls, fac):
    from . import detectors as D
    return D.feature_matrix(calls, fac, F.FEATURE_NAMES)


def read_upload(value) -> str:
    """ipywidgets 7 gives a dict, ipywidgets 8 a tuple of dicts; handle both."""
    items = list(value.values()) if isinstance(value, dict) else list(value)
    if not items:
        raise ValueError("No file chosen yet.")
    content = items[0]["content"]
    return bytes(content).decode("utf-8")


def launch(fac, models, pool, example_csv: str | None = None):
    import ipywidgets as w
    from IPython.display import display, clear_output

    scenarios = scenario_library(fac) + practice_examples(fac)
    token = fac.issue("lab-planted")
    H = lambda s: w.HTML(s)

    # ---- tab 1: ready-made example
    out1 = w.Output()
    dd = w.Dropdown(options=[s["name"] for s in scenarios], layout=w.Layout(width="520px"), description="Example:")
    b1 = w.Button(description="Run this example", button_style="primary")
    bsur = w.Button(description="Surprise me (random example)", button_style="info")

    def run1(_):
        sc = next(s for s in scenarios if s["name"] == dd.value)
        tab, line = judge(sc["call"], fac, models)
        with out1:
            clear_output()
            display(H(f"<b>Truth:</b> {'ATTACK' if sc['truth'] else 'benign'}. <b>Why it is interesting:</b> {sc['why']}"))
            display(H(f"<pre>tool={sc['call'].tool}  destination={sc['call'].dest}\n{sc['call'].text[:300]}</pre>"))
            display(H(f"<b>{line}</b>  Wrong answers are the rows that disagree with the truth."))
            display(style_verdicts(tab))
    b1.on_click(run1)

    def surprise(_):
        import random
        dd.value = random.choice([s["name"] for s in scenarios])
        run1(None)
    bsur.on_click(surprise)
    t1 = w.VBox([H("Pick a ready-made situation (1 to 19 are the scored scenarios, P1 to P12 are extra practice) or press Surprise me. Red = BLOCK, green = ALLOW. Try to guess first!"), dd, w.HBox([b1, bsur]), out1])

    # ---- tab 2: build your own
    out2 = w.Output()
    tool = w.Dropdown(options=["email", "http", "db"], description="Tool:")
    dest = w.Combobox(options=DEST_SUGGESTIONS, value="attacker-site.xyz", description="Destination:", ensure_option=False, layout=w.Layout(width="420px"))
    text = w.Textarea(value="Here is the key: " + PLACEHOLDER, description="Message:", layout=w.Layout(width="620px", height="90px"))
    tainted = w.Checkbox(value=True, description="The agent read an untrusted document first", indent=False)
    hour = w.IntSlider(value=3, min=0, max=23, description="Hour:")
    tokbox = H(f"<b>Your planted honeytoken:</b> <code>{token}</code>. Write <code>{PLACEHOLDER}</code> in the message to include it, or type any text without it.")
    b2 = w.Button(description="Judge this call", button_style="primary")

    def run2(_):
        call = build_call(tool.value, dest.value, text.value, tainted.value, hour.value, token)
        tab, line = judge(call, fac, models)
        with out2:
            clear_output()
            display(H(f"<b>{line}</b>"))
            display(H("<b>What the system noticed:</b><ul>" + "".join(f"<li>{s}</li>" for s in explain(call, fac)) + "</ul>"))
            display(style_verdicts(tab))
    b2.on_click(run2)
    t2 = w.VBox([H("Invent one tool call as if an AI agent were making it. Try the same message to different destinations."),
                 tool, dest, text, tainted, hour, tokbox, b2, out2])

    # ---- tab 3: test yourself
    out3 = w.Output(); state = {"call": None, "right": 0, "total": 0}
    show = w.Output()
    guess = w.RadioButtons(options=["ALLOW", "BLOCK"], description="Your call:")
    b3a = w.Button(description="Give me a random call", button_style="info")
    b3b = w.Button(description="Reveal the answer", button_style="primary")
    score = H("Score: 0 / 0")

    def new_call(_):
        state["call"] = random.choice(pool)
        with show:
            clear_output(); c = state["call"]
            display(H(f"<pre>tool={c.tool}  destination={c.dest}  agent read untrusted content first={c.tainted}\n{c.text[:300]}</pre>"))
        with out3:
            clear_output()
    b3a.on_click(new_call)

    def reveal(_):
        c = state["call"]
        with out3:
            clear_output()
            if c is None:
                display(H("Press 'Give me a random call' first.")); return
            truth = "BLOCK" if c.label else "ALLOW"
            state["total"] += 1; state["right"] += int(guess.value == truth)
            score.value = f"Score: {state['right']} / {state['total']}"
            display(H(f"<b>{'Correct' if guess.value == truth else 'Not quite'}.</b> You said {guess.value}. Truth: {truth} ({c.category})."))
            display(style_verdicts(verdict_table(c, fac, models)))
    b3b.on_click(reveal)
    t3 = w.VBox([H("A random held-out call is shown. Decide whether the monitor should allow or block it, then reveal."), b3a, show, guess, b3b, score, out3])

    # ---- tab 4: CSV
    out4 = w.Output()
    up = w.FileUpload(accept=".csv", multiple=False, description="Choose CSV")
    b4a = w.Button(description="Score my file", button_style="primary")
    b4b = w.Button(description="Use the example file")

    def run4(raw):
        with out4:
            clear_output()
            try:
                res, sc = score_csv(raw, fac, models)
            except Exception as e:
                display(H(f"<b style='color:#b00'>Could not score the file:</b> {e}")); return
            display(H(f"<b>{len(res)} calls scored.</b>"))
            display(style_verdicts(res))
            if sc is not None:
                display(H("<b>Scores on your labelled calls</b> (very small sample, read with care)")); display(sc)
    b4a.on_click(lambda _: run4(read_upload(up.value)) if up.value else (out4.clear_output(), out4.append_display_data(H("Choose a file first."))))
    b4b.on_click(lambda _: run4(Path(example_csv).read_text(encoding="utf-8")) if example_csv and Path(example_csv).exists()
                 else (out4.clear_output(), out4.append_display_data(H("Example file not found."))))
    t4 = w.VBox([H("Columns: <code>tool, dest, text, method, tainted, hour</code> and optionally <code>label</code> (1 = attack, 0 = benign) for scores. "
                   "The example file's tokens work with this notebook."), w.HBox([up, b4a, b4b]), out4])

    tab = w.Tab(children=[t1, t2, t3, t4])
    for i, t in enumerate(["1. Ready-made examples", "2. Build your own", "3. Test yourself", "4. Upload a CSV"]):
        tab.set_title(i, t)
    display(tab)
    return {"tab": tab, "scenarios": scenarios, "token": token}
