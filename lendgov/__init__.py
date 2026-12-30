"""Governed lending pipeline: AI governance across data -> model -> inference, on real HMDA mortgage data.

AI Governance and Risk Management course project (FAST-NUCES). No LLM or generative AI is used anywhere.

    schema.py      what each HMDA column is: allowed feature, protected attribute, proxy, post-decision (leaky), dropped
    data.py        data stage: provenance manifest, data contract and quality gate, leakage and proxy scans,
                   representativeness report, cleaning, time-based splits
    models.py      model stage: candidate models, calibration, fairness metrics, validation gate, model registry with
                   named approval, reason codes
    audit.py       hash-chained, append-only audit log shared by every stage
    inference.py   inference stage: the loan agent (approve or refer, never auto-decline), input validation, monitors for
                   drift, calibration and fairness, kill switch, champion/challenger retraining with approval
    evaluation.py  governed vs ungoverned pipelines on the same data
    documents.py   datasheet, model card and risk register generated from the code and results
    dashboard.py   one HTML page showing the whole governed pipeline
"""
