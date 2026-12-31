# Governed lending pipeline

AI governance across **data → model → inference** for a mortgage fast-track agent, on real public
**HMDA** applications (Delaware). Trained on 2019; deployed on 96,000 applications from 2021 and 2023.
AI Governance and Risk Management course project, FAST-NUCES Karachi. Sanjinee.

The agent **approves** low-risk applications and **refers** everything else to a credit officer with reasons.
**It never declines.** No LLM or generative model is used anywhere.


**Live dashboard:** [Dashboard](https://github.com/SanjineeCoder/LendGuard-Governed-Mortgage-Fast-Track-Agent/)

[![Open the dashboard](https://img.shields.io/badge/dashboard-open-e4002b)](https://github.com/SanjineeCoder/LendGuard-Governed-Mortgage-Fast-Track-Agent/)

## Results on the same 96,000 applications

| | A ungoverned | B governed model, no production controls | C governed pipeline |
|---|---|---|---|
| Validation AUC (2019) | 1.00 (leakage) | 0.90 | 0.90 |
| Automated decisions | 100% | 61% | 22% |
| Wrong approvals (lender denied) | 19,686 | 4,010 (6.8%, over appetite) | 986 (4.6%) |
| Declined by the machine | 0 | 0 | 0 |
| Race: AIR / equal opportunity | 1.00 / 1.00 | 0.81 / 0.91 | 0.79 / 0.90 |
| Unit-bug window: auto-approved | 2,000 | 1,429 | 0 |
| Decisions in the audit log | 0 | 0 | 96,000 |

The ungoverned pipeline looks perfect in validation because it learned from fields filled in *after* the
decision (denial reasons, pricing). At application time they are empty and it approves everyone.
The governed pipeline pays for safety in automation, and it records the risk-versus-fairness trade-off as a
human decision (see the report, section VI-C).

## The three stages

| Stage | Controls | Code |
|---|---|---|
| Data | provenance manifest (SHA-256); one role per column (21 inputs; protected, proxy and post-decision columns excluded); automated leakage and proxy scans; data contract; historical-bias report | `lendgov/schema.py`, `lendgov/data.py` |
| Model | naive Bayes, logistic regression, LightGBM; isotonic calibration; Kamiran–Calders reweighing; validation gate (AUC, calibration, risk appetite, fairness, inputs, reason codes); less-discriminatory-alternative test; registry with named approval | `lendgov/models.py` |
| Inference | approve or refer only; batch and record validation; risk, calibration, fairness and drift monitors; kill switch; challenger retraining through the same gate and approval | `lendgov/inference.py` |
| All | hash-chained audit log, no protected attributes, decisions reconstructable from the raw files | `lendgov/audit.py`, `lendgov/verify.py` |

## Run it

```
make install     # numpy, pandas, scikit-learn, lightgbm, matplotlib, pytest
make all         # evaluate -> docs -> dashboard -> verify -> test -> report
```

| Target | What it does |
|---|---|
| `make evaluate` | full pipeline, governed vs ungoverned, drills, audit checks, sensitivity (about 3 min) |
| `make docs` | datasheet, model card, model inventory, monitoring plan, risk register (`docs/governance/`) |
| `make dashboard` | `results/dashboard.html` and `docs/index.html` (GitHub Pages) |
| `make verify` | re-verify all 96,078 audit-log entries |
| `make test` / `make check` | 66 tests / with branch coverage |
| `make report` | figures, tables and the IEEE PDF (`report/`) |
| `python3 show_training.py` | prints training, testing and all 48 deployment windows as they happen (about 1 min) |

**Notebooks** (`notebooks/`): `governed_lending_pipeline.ipynb` is the full presentation of the project, run end to end
with every output and chart saved; `governed_lending_walkthrough.ipynb` is a short stage-by-stage tour.

## Repository

```
lendgov/            the governed pipeline (schema, data, models, inference, audit, evaluation, documents, dashboard)
tests/              pytest suite
data_raw/           the three HMDA files and their source queries and hashes
results/            results.json, model_registry.json, audit_log.jsonl.gz (+ head digest), dashboard.html
docs/governance/    generated governance documents
docs/index.html     the dashboard for GitHub Pages
notebooks/          presentation notebook and short walkthrough
show_training.py    console view of training, testing and deployment
report/             IEEE report (PDF and LaTeX source), figures, tables
```

## Honest limits

HMDA has lender decisions, not repayment, so the model learns past lending, biases included. One small US market,
no credit scores, no application dates. Approvals in the experiments come from a simulated committee that approves
exactly what passes the gate. The code was developed with an AI coding assistant and reviewed and tested by the author.
