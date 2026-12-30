"""Inference stage governance: the loan agent in production, its monitors and its pre-agreed responses.

The agent sees each application and does one of two things:
  APPROVE   P(deny) <= the approved threshold, the inputs pass validation and automation is switched on
  REFER     everything else, to a credit officer, with reason codes (what pushed the risk up) or the validation flag
It never declines on its own: every adverse decision is a human's (EU AI Act Art. 14 human oversight).

Controls, in the order they act:
  approved model only   the agent loads a model through the registry, which refuses anything not approved
  batch quality gate    the data contract on each incoming window; a failure is a data incident and the whole window
                        goes to people
  record validation     out-of-range values, categories never seen in training or a missing key field: that
                        application is referred
  kill switch           HUMAN_ONLY mode: every application is referred
  audit log             one hash-chained entry per decision: application id, input digest, model id, P(deny),
                        decision, reasons or flag; nothing protected
Monitors, on each window once its outcomes are known (lender decisions, one window later):
  drift          population stability index (PSI) of P(deny) against the validation reference (warning signal)
  risk           wrong auto-approval rate against the risk appetite (+1 point tolerance)
  calibration    mean predicted vs observed denial rate (tolerance 3 points)
  fairness       equal opportunity >= 0.80 and AIR >= 0.70 per lens, over the last FAIRNESS_WINDOWS windows of the
                 current model, judged only once FAIRNESS_MIN_WINDOWS windows exist (one window of ~200 applicants per group is
                 too noisy to stop automation on; earlier it is a warning), in a separate audit
                 view that the decision path never sees
Responses (pre-agreed playbook, every step logged):
  risk, calibration or fairness alarm -> kill switch (HUMAN_ONLY) and a retraining request
  RETRAIN_WINDOWS windows of human decisions later -> a challenger is trained on them, passes the same validation
                 gate, and replaces the champion only with a named human approval; then automation resumes
  data quality gate fails             -> that window goes to people (incident); the model is not blamed
Design note: a first version answered alarms by tightening the threshold. On 2021 data that kept wrong approvals in
appetite but dropped the race AIR to about 0.4, because a lower cut-off widens the gap between groups with different
base rates. It was replaced by the kill switch.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .data import quality_report, record_violations
from .models import GATE, RISK_APPETITE, Model, Registry, ece, group_rates
from .schema import CATEGORICAL, NUMERIC

WINDOW = 2000
PSI_WARN, PSI_ALARM = 0.10, 0.25
CALIBRATION_GAP = 0.03
FAIRNESS_WINDOWS = 5
FAIRNESS_MIN_WINDOWS = 3       # no fairness alarm on less than 3 windows (6,000 applications) of evidence
KEY_FIELDS = ("loan_amount", "income")   # no automated approval without income (ability-to-repay)

NORMAL, HUMAN_ONLY = "normal", "human_only"
APPROVE, REFER = "approve", "refer"


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    r = np.histogram(np.clip(reference, edges[0], edges[-1]), edges)[0] / len(reference)
    c = np.histogram(np.clip(current, edges[0], edges[-1]), edges)[0] / len(current)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def input_digest(row: Dict[str, Any]) -> str:
    """Type-stable fingerprint of one application's model inputs (numbers as floats, missing as null)."""
    clean = {}
    for k, v in row.items():
        if k in NUMERIC:
            v = None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
        clean[k] = v
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class Window:
    index: int
    year: int
    ids: List[str]
    p: np.ndarray
    decision: np.ndarray
    flags: List[str]
    mode: str
    model_id: str
    quality_passed: bool


class LoanAgent:
    def __init__(self, registry: Registry, model_id: str, log, reference_p: np.ndarray,
                 appetite: float = RISK_APPETITE):
        self.registry = registry
        self.appetite = appetite
        self.log = log
        self.mode = NORMAL
        self.decisions = 0
        self._load(model_id, reference_p)

    def _load(self, model_id: str, reference_p: np.ndarray) -> None:
        self.model: Model = self.registry.deployable(model_id)       # refuses unapproved models
        self.model_id = model_id
        self.reference_p = reference_p
        self.known = {f: set(self.model.encoder.categories[f]) for f in self.model.encoder.categorical}
        self.history: List[Tuple[np.ndarray, np.ndarray, pd.DataFrame]] = []

    # ------------------------------------------------------------------ deciding
    def validate_records(self, X: pd.DataFrame) -> List[str]:
        viol = record_violations(X).to_numpy()
        unseen = np.full(len(X), "", dtype=object)
        for f in CATEGORICAL:
            if f in self.known:
                bad = ~X[f].isin(self.known[f]).to_numpy()
                unseen[bad] = unseen[bad] + f + ";"
        missing = X[list(KEY_FIELDS)].isna().any(axis=1).to_numpy()
        out = []
        for i in range(len(X)):
            if viol[i]:
                out.append("out of range: " + viol[i])
            elif unseen[i]:
                out.append("unseen category: " + unseen[i].rstrip(";"))
            elif missing[i]:
                out.append("missing key field")
            else:
                out.append("")
        return out

    def decide(self, X: pd.DataFrame, ids: Sequence[str], index: int, year: int, controls: bool = True) -> Window:
        q = quality_report(X) if controls else {"passed": True, "failed": []}
        incident = not q["passed"]
        if incident:
            self.log.append("inference", "data_incident", {"window": index, "failed": q["failed"],
                                                           "response": "window referred to people"})
        p = self.model.predict(X)
        record_flags = self.validate_records(X) if controls else [""] * len(X)
        mode = HUMAN_ONLY if incident else self.mode
        flags = []
        for f in record_flags:
            flags.append("data incident" if incident else "kill switch" if mode == HUMAN_ONLY else f)
        ok = np.array([f == "" for f in flags])
        decision = np.where(ok & (p <= self.model.threshold), APPROVE, REFER).astype(object)
        need = np.flatnonzero((decision == REFER) & ok)
        reasons: Dict[int, List] = {}
        if len(need):
            for j, r in zip(need, self.model.reasons(X.iloc[need])):
                reasons[int(j)] = r
        records = X.to_dict("records")
        for i in range(len(X)):
            self.log.append("inference", "decision", {
                "application": ids[i], "input": input_digest(records[i]), "model": self.model_id, "mode": mode,
                "p_deny": round(float(p[i]), 5), "threshold": self.model.threshold, "decision": decision[i],
                "flag": flags[i] or None, "reasons": [r[0] for r in reasons.get(i, [])]})
        self.decisions += len(X)
        return Window(index, year, list(ids), p, decision, flags, mode, self.model_id, q["passed"])

    # ------------------------------------------------------------------ monitoring
    def monitor(self, w: Window, y: np.ndarray, audit: pd.DataFrame) -> Dict[str, Any]:
        auto = w.decision == APPROVE
        wrong = float(y[auto].mean()) if auto.sum() >= 30 else None
        drift = psi(self.reference_p, w.p)
        gap = float(w.p.mean() - y.mean())
        automated = w.mode == NORMAL and w.quality_passed
        if automated:
            self.history = (self.history + [(auto, y, audit)])[-FAIRNESS_WINDOWS:]
        eo, air = {}, {}
        if automated and self.history:
            A = np.concatenate([h[0] for h in self.history])
            Y = np.concatenate([h[1] for h in self.history])
            G = pd.concat([h[2] for h in self.history], ignore_index=True)
            air = {k: v["ratio"] for k, v in group_rates(A, G).items()}
            eo = {k: v["ratio"] for k, v in group_rates(A, G, mask=(Y == 0)).items()}
        alarms, warnings = [], []
        if w.quality_passed:
            if drift >= PSI_ALARM:
                warnings.append("drift")
            if automated and wrong is not None and wrong > self.appetite + GATE["appetite_slack"]:
                alarms.append("risk")
            if abs(gap) > CALIBRATION_GAP:
                alarms.append("calibration")
            unfair = automated and (any(r is not None and r < GATE["eo"] for r in eo.values())
                                    or any(r is not None and r < GATE["air_floor"] for r in air.values()))
            if unfair:
                (alarms if len(self.history) >= FAIRNESS_MIN_WINDOWS else warnings).append("fairness")
            if automated and not unfair and any(r is not None and r < GATE["four_fifths"] for r in air.values()):
                warnings.append("four-fifths")
        report = {"window": w.index, "year": w.year, "mode": w.mode, "model": w.model_id, "n": len(y),
                  "auto_rate": round(float(auto.mean()), 4),
                  "wrong_auto_rate": None if wrong is None else round(wrong, 4),
                  "denied_auto_approved": int((auto & (y == 1)).sum()),
                  "deny_rate": round(float(y.mean()), 4), "mean_p": round(float(w.p.mean()), 4),
                  "ece": round(ece(y, w.p), 4), "psi": round(drift, 4), "air": air, "equal_opportunity": eo,
                  "quality_passed": w.quality_passed, "alarms": alarms, "warnings": warnings,
                  "flagged_records": int(sum(1 for f in w.flags if f and f not in ("kill switch", "data incident")))}
        self.log.append("inference", "monitor", report)
        return report

    def set_mode(self, mode: str, reason: str) -> None:
        if mode != self.mode:
            self.log.append("governance", "mode_change", {"from": self.mode, "to": mode, "reason": reason})
            self.mode = mode

    def promote(self, model_id: str, reference_p: np.ndarray) -> None:
        old = self.model_id
        self._load(model_id, reference_p)
        self.log.append("governance", "champion_replaced", {"old": old, "new": model_id})
        self.set_mode(NORMAL, "approved challenger deployed")


def simulated_committee(record: Dict[str, Any], validation: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Stand-in for the Model Risk Committee in experiments: approves exactly the models that pass the gate, and
    records the fairness acknowledgement the registry demands when AIR is below four-fifths. A real deployment
    replaces this with people; the registry records whoever approved."""
    if not validation["passed"]:
        return None
    ack = ""
    if validation["four_fifths_review"]:
        ack = ("AIR below 0.80 for " + ", ".join(validation["four_fifths_review"]) + "; accepted because equal "
               "opportunity >= 0.80, the agent never declines (referred applicants get a human decision), "
               "reweighing is applied and the less discriminatory alternative was tested")
    return {"approver": "Model Risk Committee (simulated)", "role": "second line of defence",
            "rationale": "passed every validation gate check on held-out data", "fairness_acknowledgement": ack}
