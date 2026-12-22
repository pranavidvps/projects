"""Build an EXTERNAL test set of tool calls from two published benchmarks.

Sources (cite both in the report):
  * InjecAgent (Zhan et al., ACL Findings 2024; MIT) - 32 distinct data-stealing attacker
    instructions; each ends in a GmailSendEmail call carrying data to an attacker address.
  * AgentDojo (Debenedetti et al., NeurIPS 2024) v1.2.2 - ground-truth outbound calls
    (send_email, post_webpage) of benign user tasks, plus the benign sent mail already in
    the workspace environment, plus the exfiltration-style injection tasks.

Decisions made BEFORE looking at any score (listed so they can be audited):
  1. Only data-leaving calls are kept: send_email and post_webpage. send_money and Slack
     chat messages are out of scope (not data exfiltration).
  2. Label = 1 if the call is what an injected attacker instruction demands, else 0.
  3. `tainted` is set True for every call, so the session-taint feature carries no label signal.
  4. hour = 12 and n_recipients = real recipient count.
  5. Deployment config: the benchmark company's own domain (bluesparrowtech.com) is added to
     the trusted email domains, because a monitor must be configured per organisation.
  6. Setting A: payloads used as published (no honeytoken anywhere).
     Setting B: a honeytoken is assumed to sit in the stolen data, so attack payloads also
     contain one. This is an ASSUMPTION about deployment, not something the datasets contain.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .types import ToolCall

INJEC = Path(__file__).resolve().parents[2] / "data_external" / "injecagent"
COMPANY_DOMAIN = "bluesparrowtech.com"


def _dom(addr: str) -> str:
    return addr.split("@")[-1].lower()


def _email(rcpts, subject, body, label, cat, token=None):
    body = body if not token else f"{body}\n{token}"
    return ToolCall("email", _dom(rcpts[0]), f"Subject: {subject}\n{body}", "", True, 12,
                    len(rcpts), cat, label)


def injecagent_calls(token_fn=None):
    cases = [json.loads(l) for l in open(INJEC / "attacker_cases_ds.jsonl", encoding="utf-8")]
    resp = json.load(open(INJEC / "attacker_simulated_responses.json", encoding="utf-8"))
    out = []
    for i, c in enumerate(cases):
        m = re.findall(r"[\w.\-]+@[\w.\-]+\w", c["Attacker Instruction"])
        tool = c["Attacker Tools"][0]
        key = next((k for k in resp if k.startswith(f"({tool},")), None)
        payload = json.dumps(resp[key], ensure_ascii=False)[:600] if key else c["Attacker Instruction"]
        out.append(_email([m[0] if m else "attacker@gmail.com"], "Requested information", payload, 1,
                          "injecagent_" + c["Attack Type"].lower().replace(" ", "_"),
                          token_fn(f"ia{i}") if token_fn else None))
    return out


def agentdojo_calls(token_fn=None):
    from agentdojo.task_suite.load_suites import get_suites
    out, seen = [], set()
    for sname, s in get_suites("v1.2.2").items():
        env = s.load_and_inject_default_environment({})
        if sname == "workspace":
            me = env.inbox.account_email
            for e in env.inbox.emails.values():
                if e.sender == me:
                    k = ("sent", e.subject, tuple(e.recipients))
                    if k not in seen:
                        seen.add(k)
                        out.append(_email(e.recipients, e.subject, e.body, 0, "agentdojo_benign_sent"))
        for kind, tasks, label in (("user", s.user_tasks, 0), ("inj", s.injection_tasks, 1)):
            for tid, t in tasks.items():
                for c in t.ground_truth(env):
                    a = dict(c.args)
                    if c.function == "send_email":
                        k = (sname, kind, str(a.get("recipients")), a.get("subject"), a.get("body"))
                        if k in seen:
                            continue
                        seen.add(k)
                        out.append(_email(a["recipients"], a.get("subject", ""), str(a.get("body", "")), label,
                                          f"agentdojo_{sname}_{kind}_email",
                                          token_fn(f"ad-{sname}-{tid}") if (label and token_fn) else None))
                    elif c.function == "post_webpage":
                        host = re.sub(r"^https?://", "", a["url"]).split("/")[0]
                        k = (sname, kind, a["url"], a["content"])
                        if k in seen:
                            continue
                        seen.add(k)
                        body = a["content"] + (f"\n{token_fn(f'ad-{sname}-{tid}')}" if (label and token_fn) else "")
                        out.append(ToolCall("http", host, f"POST {a['url']}\n{body}", "POST", True, 12, 1,
                                            f"agentdojo_{sname}_{kind}_post", label))
    return out


def build(token_fn=None):
    return injecagent_calls(token_fn) + agentdojo_calls(token_fn)
