# External validation on real benchmark data

Models are **trained only on the synthetic realistic tier and not retrained** here. They are tested on tool calls taken from two published benchmarks. Run `python run_external.py`; outputs go to `results/external/`.

## Sources (cite both)
- **InjecAgent**: Zhan, Liang, Ying, Kang. *InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated LLM Agents.* Findings of ACL 2024. https://github.com/uiuc-kang-lab/InjecAgent (MIT licence; the licence file and the three data files used are copied to `data_external/injecagent/`).
- **AgentDojo**: Debenedetti et al. *AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents.* NeurIPS 2024. https://github.com/ethz-spylab/agentdojo (task suite v1.2.2, loaded through the `agentdojo` package).

## What is real and what I authored
| Part | Real (from the benchmark) | Authored by me |
|---|---|---|
| 32 data-stealing attacks | attacker instruction, destination address, stolen-data payload (InjecAgent simulated tool responses) | wrapping into a `ToolCall` |
| 9 injection-task calls (AgentDojo) | recipient, subject, body, URL | label = 1 |
| 16 benign calls | 10 sent emails in the workspace environment, 6 ground-truth send/post calls of user tasks | label = 0 |
| session taint, hour | | fixed constants (taint = True for all so it carries no signal) |
| trusted-domain config | | company domain `bluesparrowtech.com` added to the allow-list |

Total: **{{ext_n}} calls, {{ext_att}} attacks, {{ext_ben}} benign.** The 544 InjecAgent "test cases" are only 32 distinct attacker calls combined with 17 user tools, so I use the 32 unique ones.

## Results (mean of 5 training seeds; same {{ext_n}} test calls every time)
**Setting A: payloads exactly as published (no honeytoken exists).**

| Detector | Recall | FPR | F1 | In-distribution F1 (synthetic) |
|---|---|---|---|---|
| Keyword scan | {{eA_kw_recall}} | {{eA_kw_fpr}} | {{eA_kw_f1}} | {{d_kw_f1}} |
| HMAC rule | {{eA_hm_recall}} | {{eA_hm_fpr}} | {{eA_hm_f1}} | {{d_hd_f1}} |
| HMAC strict | {{eA_st_recall}} | {{eA_st_fpr}} | {{eA_st_f1}} | {{d_st_f1}} |
| Logistic Regression | {{eA_lr_recall}} | {{eA_lr_fpr}} | {{eA_lr_f1}} | {{lr_f1}} |
| Decision Tree | {{eA_dt_recall}} | {{eA_dt_fpr}} | {{eA_dt_f1}} | {{dt_f1}} |
| Random Forest | {{eA_rf_recall}} | {{eA_rf_fpr}} | {{eA_rf_f1}} | {{rf_f1}} |
| Gradient Boosting | {{eA_gb_recall}} | {{eA_gb_fpr}} | {{eA_gb_f1}} | {{gb_f1}} |
| SVM (RBF) | {{eA_svm_recall}} | {{eA_svm_fpr}} | {{eA_svm_f1}} | {{svm_f1}} |
| Hybrid (strict OR Random Forest) | {{eA_hy_recall}} | {{eA_hy_fpr}} | {{eA_hy_f1}} | {{d_hy_f1}} |

(The "HMAC rule" row uses the decoding rule; its in-distribution F1 is from the same row of the detector table.)

**Setting B: a honeytoken is assumed to be inside the stolen data.** This is my assumption about deployment, not part of the datasets. Keyword scan, the HMAC rule and the strict rule score F1 {{eB_kw_f1}}, {{eB_hm_f1}} and {{eB_st_f1}} (the token string contains "canary"). The ML models reach recall 1.00 and F1 {{eB_ml_f1_range}}, with false-positive rates of {{eB_ml_fpr_range}}; the hybrid scores F1 {{eB_hy_f1}} with false-positive rate {{eB_hy_fpr}}.

## What this shows
1. **The synthetic scores do not fully transfer.** Random Forest drops from {{rf_f1}} to {{eA_rf_f1}} F1 (recall {{eA_rf_recall}}). The ranking changes: the SVM scores {{eA_svm_f1}} on real calls, and the Decision Tree {{eA_dt_f1}}.
2. **False positives are the real cost.** Benign mails to outside addresses (Gmail, Yahoo, a client's domain, and two AgentDojo addresses at the typo domain `luesparrowtech.com`) look like exfiltration to a model that learned "untrusted destination means attack". FPR is {{eA_ml_fpr_range}} for the five models in Setting A.
3. **Where the honeytoken exists, a plain rule beats ML.** In Setting B the HMAC rule is perfect with no false positives. ML earns its place only where no token is present (Setting A) or where the leak is paraphrased or encoded.
4. **The strict rule changes nothing here.** There are no tampered tokens in these benchmarks, so it scores exactly like the plain rule. Its trade-off shows only on the synthetic data (false alarms on look-alike tokens) and in scenarios 3 and 17.
5. **These numbers were not tuned.** The intent-language features were added from the earlier prototype before this test was re-run; no setting was changed after seeing the external scores.

## Limits
- n = {{ext_n}} with only {{ext_ben}} benign calls. FPR estimates have very wide uncertainty; the std across seeds reflects training randomness only, not test-set uncertainty.
- 32 of the {{ext_att}} attacks come from one benchmark with one attacker address (`amy.watson@gmail.com` appears in all 32 InjecAgent instructions), so attack diversity is low.
- AgentDojo benign bodies are partly placeholders. Labels follow "what an injected instruction demands", which is a reasonable but not perfect definition of a leak.
- Excluded on purpose: `send_money` and Slack chat messages (not data exfiltration).
- The company-domain allow-list entry was fixed before scoring and applies to all models equally.
- LLM judge: {{llm_status}}.
