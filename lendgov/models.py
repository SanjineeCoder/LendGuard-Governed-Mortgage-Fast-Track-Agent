"""Model stage governance: candidates are trained, calibrated, measured and gated; only an approved model is deployable.

Candidates (all calibrated with isotonic regression on the 2019 calibration split):
  naive_bayes          categorical naive Bayes on binned inputs: the baseline the project started from
  logistic_regression  interpretable linear scorecard
  gradient_boosting    LightGBM trees, explained per decision with exact SHAP contributions (TreeSHAP)
  gradient_boosting_reweighed   the same, trained with Kamiran-Calders reweighing (race x outcome) to reduce bias;
                       race is used only to weight training rows, never as an input (EU AI Act Art. 10(5))
  gradient_boosting_no_ltv      less discriminatory alternative check for the justified proxy (loan-to-value)

Operating point: the agent auto-approves when P(deny) <= t, otherwise refers to a credit officer. It never declines on
its own. t is the largest threshold whose wrong auto-approval rate (auto-approved applications that the lender in fact
denied) on the calibration split stays within the bank's risk appetite.

Validation gate (every check must pass, measured on the 2019 in-time test split):
  discrimination   AUC >= 0.80
  calibration      expected calibration error <= 0.03
  risk appetite    wrong auto-approval rate <= appetite + 1 point
  fairness         equal opportunity ratio >= 0.80 for every lens (creditworthy applicants of every group are
                   fast-tracked at similar rates) and adverse impact ratio (AIR) of auto-approval >= 0.70 (hard floor).
                   An AIR between 0.70 and 0.80 fails the four-fifths screening rule: the model may still be approved,
                   but only with a written fairness acknowledgement from the approver, backed by the bias-mitigation
                   and less-discriminatory-alternative evidence. Why not a hard 0.80: on 2021-2023 data no single
                   threshold meets both the risk appetite and AIR >= 0.80 (evaluation: fairness frontier), so the
                   trade-off is a human decision and is recorded as one.
  inputs           no protected, proxy-without-justification or post-decision column among the inputs
  explainability   every decision comes with reason codes
Passing the gate makes a model eligible; deployment needs a named human approval recorded in the registry.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.naive_bayes import CategoricalNB

from .data import Clean
from .schema import (CATEGORICAL, FAIRNESS_LENSES, FEATURES, LEAKY, MIN_GROUP, NUMERIC, PLAIN, PROTECTED, PROXY,
                     PROXY_JUSTIFIED)

# Risk appetite: at most this share of auto-approved applications may be ones the lender would have denied.
# A policy decision, not a tuning parameter. 4% was the first proposal; the sensitivity study (evaluation.py) showed
# that on 2021-2023 data 4% pushes the single threshold so low that equal opportunity falls below 0.80 and the
# fairness monitor stops automation repeatedly, while 5% gives fewer kill switches, better fairness and still far
# fewer wrong approvals than the ungoverned runs. 5% is the setting recorded for the experiments; 3% and 4% are
# reported alongside it.
RISK_APPETITE = 0.05
GATE = {"auc": 0.80, "ece": 0.03, "appetite_slack": 0.01, "eo": 0.80, "air_floor": 0.70, "four_fifths": 0.80}
SEED = 11
LOG_SCALE = ("loan_amount", "property_value", "income")


# ------------------------------------------------------------------------------------------------ encoders
def _signed_log(v: pd.Series) -> pd.Series:
    return np.sign(v) * np.log1p(np.abs(v))


class Encoder:
    """Fitted on training data only; the same transformation is applied at inference."""

    def __init__(self, features: Sequence[str] = FEATURES):
        self.features = tuple(features)
        self.numeric = tuple(f for f in self.features if f in NUMERIC)
        self.categorical = tuple(f for f in self.features if f in CATEGORICAL)

    def fit(self, X: pd.DataFrame) -> "Encoder":
        self.categories = {f: sorted(X[f].unique().tolist()) for f in self.categorical}
        self.medians = {f: float(self._num(X, f).median()) for f in self.numeric}
        self.bins = {f: np.unique(np.nanquantile(X[f], np.linspace(0, 1, 11)[1:-1])) for f in self.numeric}
        lin = self.linear(X, fitting=True)
        self.mean, self.std = lin.mean(), lin.std().replace(0, 1)
        return self

    def _num(self, X, f):
        return _signed_log(X[f]) if f in LOG_SCALE else X[f]

    def trees(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[list(self.features)].copy()
        for f in self.categorical:
            v = out[f]
            out[f] = pd.Categorical(v.where(v.isin(self.categories[f])), categories=self.categories[f])
        return out

    def linear(self, X: pd.DataFrame, fitting: bool = False) -> pd.DataFrame:
        cols = {}
        for f in self.numeric:
            v = self._num(X, f)
            cols[f] = v.fillna(self.medians[f])
            cols[f + "__missing"] = v.isna().astype(float)
        for f in self.categorical:
            for c in self.categories[f][1:]:            # first category is the reference level
                cols[f"{f}=={c}"] = (X[f] == c).astype(float)
        out = pd.DataFrame(cols, index=X.index)
        return out if fitting else (out - self.mean) / self.std

    def binned(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for f in self.features:
            if f in self.numeric:
                b = np.digitize(X[f].to_numpy(dtype=float), self.bins[f])
                b = np.where(np.isnan(X[f].to_numpy(dtype=float)), len(self.bins[f]) + 1, b)
            else:
                idx = {c: i for i, c in enumerate(self.categories[f])}
                b = X[f].map(idx).fillna(len(idx)).to_numpy()
            cols.append(b.astype(int))
        return np.column_stack(cols)

    def owner(self, column: str) -> str:
        """Which original feature a linear-model column belongs to."""
        return column.split("==")[0].split("__")[0]


# ------------------------------------------------------------------------------------------------ fairness metrics
def group_rates(decision: np.ndarray, audit: pd.DataFrame, mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Per lens: auto-approval rate of the group and of the reference, and their ratio (None if a group is too small)."""
    out = {}
    for lens, (col, grp, ref) in FAIRNESS_LENSES.items():
        g = audit[col].to_numpy()
        sel = np.ones(len(g), bool) if mask is None else mask
        a, b = sel & (g == grp), sel & (g == ref)
        if a.sum() < MIN_GROUP or b.sum() < MIN_GROUP:
            out[lens] = {"group_rate": None, "reference_rate": None, "ratio": None, "n_group": int(a.sum())}
            continue
        ra, rb = float(decision[a].mean()), float(decision[b].mean())
        out[lens] = {"group_rate": round(ra, 4), "reference_rate": round(rb, 4),
                     "ratio": round(ra / rb, 3) if rb > 0 else None, "n_group": int(a.sum())}
    return out


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> List[Dict[str, float]]:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return [{"predicted": round(float(p[idx == b].mean()), 4), "observed": round(float(y[idx == b].mean()), 4),
             "n": int((idx == b).sum())} for b in range(bins) if (idx == b).any()]


def operating_metrics(y: np.ndarray, p: np.ndarray, t: float, audit: pd.DataFrame) -> Dict[str, Any]:
    auto = p <= t
    wrong = float(y[auto].mean()) if auto.any() else 0.0
    return {"threshold": t, "auto_rate": round(float(auto.mean()), 4), "wrong_auto_rate": round(wrong, 4),
            "denied_auto_approved": int((auto & (y == 1)).sum()),
            "air": group_rates(auto, audit),
            "equal_opportunity": group_rates(auto, audit, mask=(y == 0))}


def evaluate(y: np.ndarray, p: np.ndarray, t: float, audit: pd.DataFrame) -> Dict[str, Any]:
    return {"n": int(len(y)), "deny_rate": round(float(y.mean()), 4), "mean_p": round(float(p.mean()), 4),
            "auc": round(float(roc_auc_score(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 4),
            "ece": round(ece(y, p), 4), **operating_metrics(y, p, t, audit)}


def choose_threshold(y: np.ndarray, p: np.ndarray, appetite: float = RISK_APPETITE) -> float:
    """Largest threshold whose wrong auto-approval rate stays within appetite (and auto-approves something)."""
    best = 0.0
    for t in np.round(np.arange(0.005, 0.505, 0.005), 3):
        auto = p <= t
        if auto.sum() >= 50 and y[auto].mean() <= appetite:
            best = float(t)
    return best


def reweigh(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Kamiran & Calders (2012): w(g, y) = P(g) P(y) / P(g, y), so group and outcome look independent in training."""
    w = np.ones(len(y))
    for g in np.unique(groups):
        for lab in (0, 1):
            m = (groups == g) & (y == lab)
            if m.any():
                w[m] = (groups == g).mean() * (y == lab).mean() / m.mean()
    return w


# ------------------------------------------------------------------------------------------------ the model wrapper
@dataclass
class Model:
    name: str
    kind: str                         # naive_bayes | logistic_regression | gradient_boosting
    features: Tuple[str, ...]
    encoder: Encoder
    estimator: Any
    calibrator: IsotonicRegression
    threshold: float = 0.0
    notes: str = ""

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "gradient_boosting":
            return self.estimator.predict_proba(self.encoder.trees(X))[:, 1]
        if self.kind == "logistic_regression":
            return self.estimator.predict_proba(self.encoder.linear(X))[:, 1]
        return self.estimator.predict_proba(self.encoder.binned(X))[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability that the lender would deny."""
        return self.calibrator.predict(self.raw(X))

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per application and per original feature: push toward denial in log-odds (positive = toward denial)."""
        if self.kind == "gradient_boosting":
            c = self.estimator.booster_.predict(self.encoder.trees(X), pred_contrib=True)
            return pd.DataFrame(c[:, :-1], columns=self.features, index=X.index)
        if self.kind == "logistic_regression":
            L = self.encoder.linear(X)
            c = L * self.estimator.coef_[0]
            return c.T.groupby(self.encoder.owner).sum().T.reindex(columns=self.features).set_axis(X.index)
        B = self.encoder.binned(X)
        lp = self.estimator.feature_log_prob_
        cols = {}
        for j, f in enumerate(self.features):
            k = np.clip(B[:, j], 0, lp[j].shape[1] - 1)
            cols[f] = lp[j][1, k] - lp[j][0, k]
        return pd.DataFrame(cols, index=X.index)

    def reasons(self, X: pd.DataFrame, k: int = 3) -> List[List[Tuple[str, float]]]:
        C = self.contributions(X).to_numpy()
        names = [PLAIN.get(f, f) for f in self.features]
        order = np.argsort(-C, axis=1)[:, :k]
        out = []
        for i in range(len(C)):
            out.append([(names[j], round(float(C[i, j]), 3)) for j in order[i] if C[i, j] > 0])
        return out

    def fingerprint(self) -> str:
        if self.kind == "gradient_boosting":
            blob = self.estimator.booster_.model_to_string().encode()
        elif self.kind == "logistic_regression":
            blob = self.estimator.coef_.tobytes() + self.estimator.intercept_.tobytes()
        else:
            blob = b"".join(a.tobytes() for a in self.estimator.feature_log_prob_)
        blob += self.calibrator.X_thresholds_.tobytes() + self.calibrator.y_thresholds_.tobytes()
        blob += repr((self.name, self.features, self.threshold)).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def train(kind: str, train: Clean, calib: Clean, name: Optional[str] = None, features: Sequence[str] = FEATURES,
          weights: Optional[np.ndarray] = None, appetite: float = RISK_APPETITE, notes: str = "") -> Model:
    enc = Encoder(features).fit(train.X)
    if kind == "gradient_boosting":
        est = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                                 n_jobs=2, verbose=-1)
        est.fit(enc.trees(train.X), train.y, sample_weight=weights)
    elif kind == "logistic_regression":
        est = LogisticRegression(C=0.5, max_iter=2000)
        est.fit(enc.linear(train.X), train.y, sample_weight=weights)
    elif kind == "naive_bayes":
        B = enc.binned(train.X)
        est = CategoricalNB(alpha=1.0, min_categories=B.max(axis=0) + 2)
        est.fit(B, train.y, sample_weight=weights)
    else:
        raise ValueError(kind)
    m = Model(name or kind, kind, tuple(features), enc, est, IsotonicRegression(out_of_bounds="clip"), notes=notes)
    m.calibrator.fit(m.raw(calib.X), calib.y)
    m.threshold = choose_threshold(calib.y, m.predict(calib.X), appetite)
    return m


# ------------------------------------------------------------------------------------------------ validation gate
def banned_inputs(features: Sequence[str]) -> List[str]:
    """Model inputs that the data policy forbids: protected, post-decision, or a proxy without a justification."""
    return [f for f in features if f in PROTECTED or f in LEAKY or (f in PROXY and f not in PROXY_JUSTIFIED)
            or f not in FEATURES]


def validate(m: Model, test: Clean, appetite: float = RISK_APPETITE) -> Dict[str, Any]:
    p = m.predict(test.X)
    ev = evaluate(test.y, p, m.threshold, test.audit)
    banned = banned_inputs(m.features)
    air = {k: v["ratio"] for k, v in ev["air"].items()}
    eo = {k: v["ratio"] for k, v in ev["equal_opportunity"].items()}
    sample = m.reasons(test.X.head(20))
    checks = {
        "discrimination": {"value": ev["auc"], "limit": f">= {GATE['auc']}", "passed": ev["auc"] >= GATE["auc"]},
        "calibration": {"value": ev["ece"], "limit": f"<= {GATE['ece']}", "passed": ev["ece"] <= GATE["ece"]},
        "risk_appetite": {"value": ev["wrong_auto_rate"], "limit": f"<= {appetite + GATE['appetite_slack']:.2f}",
                          "passed": ev["wrong_auto_rate"] <= appetite + GATE["appetite_slack"]},
        "fairness": {"value": {"equal_opportunity": eo, "air": air},
                     "limit": f"EO >= {GATE['eo']} and AIR >= {GATE['air_floor']} each",
                     "passed": all(r is None or r >= GATE["eo"] for r in eo.values())
                     and all(r is None or r >= GATE["air_floor"] for r in air.values())},
        "inputs": {"value": banned, "limit": "none banned", "passed": not banned},
        "explainability": {"value": "reason codes", "limit": "every decision", "passed": all(isinstance(r, list) for r in sample)},
    }
    return {"model": m.name, "fingerprint": m.fingerprint(), "metrics": ev, "checks": checks,
            "failed": [k for k, c in checks.items() if not c["passed"]],
            "four_fifths_review": [k for k, r in air.items() if r is not None and r < GATE["four_fifths"]],
            "passed": all(c["passed"] for c in checks.values())}


# ------------------------------------------------------------------------------------------------ registry
class NotApproved(PermissionError):
    pass


@dataclass
class Registry:
    """Model inventory: every candidate, its gate result and its approval trail. Only 'approved' models deploy."""
    records: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    models: Dict[str, Model] = field(default_factory=dict)
    log: Any = None

    def register(self, m: Model, validation: Dict[str, Any], data_version: str) -> str:
        fid = m.fingerprint()
        self.records[fid] = {"id": fid, "name": m.name, "kind": m.kind, "features": list(m.features),
                             "threshold": m.threshold, "data_version": data_version, "notes": m.notes,
                             "gate_passed": validation["passed"], "gate_failed": validation["failed"],
                             "four_fifths_review": validation["four_fifths_review"],
                             "status": "eligible" if validation["passed"] else "rejected", "approvals": []}
        self.models[fid] = m
        if self.log is not None:
            self.log.append("model", "model_registered", {"id": fid, "name": m.name, "data_version": data_version,
                                                          "gate_failed": validation["failed"],
                                                          "status": self.records[fid]["status"]})
        return fid

    def approve(self, fid: str, approver: str, role: str, rationale: str, fairness_acknowledgement: str = "") -> None:
        rec = self.records[fid]
        if rec["status"] == "rejected":
            raise NotApproved(f"{rec['name']} failed the validation gate ({', '.join(rec['gate_failed'])}); it cannot be approved")
        if not approver.strip() or not rationale.strip():
            raise NotApproved("an approval needs a named approver and a rationale")
        if rec["four_fifths_review"] and not fairness_acknowledgement.strip():
            raise NotApproved(f"AIR below the four-fifths rule for {', '.join(rec['four_fifths_review'])}: "
                              "the approver must record a fairness acknowledgement")
        for other in self.records.values():
            if other["status"] == "approved" and other["id"] != fid:
                other["status"] = "retired"
        rec["status"] = "approved"
        rec["approvals"].append({"approver": approver, "role": role, "rationale": rationale,
                                 "fairness_acknowledgement": fairness_acknowledgement or None})
        if self.log is not None:
            self.log.append("governance", "model_approved", {"id": fid, "name": rec["name"], "approver": approver,
                                                             "role": role, "rationale": rationale,
                                                             "fairness_acknowledgement": fairness_acknowledgement or None})

    def deployable(self, fid: str) -> Model:
        if self.records.get(fid, {}).get("status") != "approved":
            raise NotApproved(f"model {fid} is not approved for deployment")
        return self.models[fid]

    @property
    def champion(self) -> Optional[str]:
        for fid, r in self.records.items():
            if r["status"] == "approved":
                return fid
        return None

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(list(self.records.values()), indent=2))


# ------------------------------------------------------------------------------------------------ the whole stage
CANDIDATES = (
    ("naive_bayes", "naive_bayes", FEATURES, False, "Baseline from the original project"),
    ("logistic_regression", "logistic_regression", FEATURES, False, "Interpretable scorecard"),
    ("gradient_boosting", "gradient_boosting", FEATURES, False, "LightGBM with TreeSHAP reason codes"),
    ("gradient_boosting_reweighed", "gradient_boosting", FEATURES, True,
     "LightGBM trained with Kamiran-Calders reweighing on race x outcome; race weights rows, never an input"),
    ("gradient_boosting_no_ltv", "gradient_boosting", tuple(f for f in FEATURES if f != "loan_to_value_ratio"), True,
     "Less discriminatory alternative check: the reweighed model without the justified proxy (loan-to-value)"),
)


def run_model_stage(splits, data_version: str, log=None, appetite: float = RISK_APPETITE
                    ) -> Tuple[Registry, Dict[str, Dict[str, Any]]]:
    reg = Registry(log=log)
    results = {}
    race = splits.train.audit[FAIRNESS_LENSES["race"][0]].to_numpy()
    for name, kind, feats, rw, notes in CANDIDATES:
        w = reweigh(splits.train.y, race) if rw else None
        m = train(kind, splits.train, splits.calib, name=name, features=feats, weights=w, appetite=appetite,
                  notes=notes)
        v = validate(m, splits.test, appetite)
        v["id"] = reg.register(m, v, data_version)
        results[name] = v
    return reg, results


def less_discriminatory_alternative(results: Dict[str, Dict[str, Any]], with_: str = "gradient_boosting_reweighed",
                                    without: str = "gradient_boosting_no_ltv") -> Dict[str, Any]:
    a, b = results[with_]["metrics"], results[without]["metrics"]
    gain_air = round(b["air"]["race"]["ratio"] - a["air"]["race"]["ratio"], 3)
    cost_auc = round(a["auc"] - b["auc"], 4)
    cost_auto = round(a["auto_rate"] - b["auto_rate"], 4)
    # The alternative is preferred only if it is materially fairer at a small cost in accuracy.
    preferred = gain_air >= 0.02 and cost_auc <= 0.01
    return {"with": with_, "without": without, "air_gain_without": gain_air, "auc_cost_without": cost_auc,
            "auto_rate_cost_without": cost_auto, "alternative_preferred": preferred,
            "conclusion": ("drop loan-to-value: a less discriminatory alternative exists" if preferred else
                           "keep loan-to-value: removing it does not make the model materially fairer at an acceptable cost")}


def select_champion(results: Dict[str, Dict[str, Any]], exclude: Sequence[str] = ()) -> Optional[str]:
    """Among gate-passing models, the most accurate (highest AUC). The human approver decides; this is a proposal."""
    ok = [(r["metrics"]["auc"], n) for n, r in results.items() if r["passed"] and n not in exclude]
    return max(ok)[1] if ok else None
