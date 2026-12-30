"""Data stage governance: nothing reaches the model unless it passes these checks, and every check is logged.

1. Provenance manifest   each raw file's SHA-256, row and column counts, source query and retrieval date (lineage)
2. Column policy         every column has a declared role (schema.py); an unclassified column fails the stage
3. Leakage scan          a column that predicts the decision almost perfectly on its own, or is missing far more often
                         for one outcome, is filled in after the decision. A model FEATURE flagged here fails the stage
4. Proxy scan            how well each model feature alone separates Black from White applicants; above the limit fails
5. Quality gate          the data contract: model inputs within plausible ranges, not too often missing
6. Representativeness    group sizes and historical denial rates by race, ethnicity, sex and age (the label's own bias)
7. Splits                train on 2019 only; 2019 calibration and test sets; 2021 and 2023 are the deployment stream
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .schema import (PROXY_JUSTIFIED, APPROVED, CATEGORICAL, CONTRACT, DENIED, DTI_BANDS, FAIRNESS_LENSES, FEATURES, LABEL, LEAKY,
                     MAX_MISSING, MAX_OUT_OF_RANGE, MIN_GROUP, NUMERIC, PROTECTED, role)

SOURCE = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=DE&years={year}&actions_taken=1,3"
RETRIEVED = "2026-12-30"
LEAK_AUC = 0.85            # single-column AUC at or above this = suspected post-decision field
LEAK_MISSING_GAP = 0.50    # missing for one outcome far more often than the other = suspected post-decision field
PROXY_AUC = 0.65           # a model feature that alone separates Black from White applicants this well is a proxy
NA_TEXT = ("Exempt", "NA", "")


# ------------------------------------------------------------------------------------------------ loading and lineage
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def manifest_entry(path: Path, year: int, raw: pd.DataFrame) -> Dict[str, Any]:
    return {"file": path.name, "year": year, "sha256": sha256(path), "rows": int(len(raw)),
            "columns": int(raw.shape[1]), "source": SOURCE.format(year=year), "retrieved": RETRIEVED}


def frame_hash(df: pd.DataFrame) -> str:
    """A fingerprint of a processed table's content (data version used in the model registry)."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ column policy
def column_policy(raw: pd.DataFrame) -> Dict[str, Any]:
    roles = {c: role(c) for c in raw.columns}
    missing_features = [c for c in FEATURES if c not in raw.columns]
    unclassified = [c for c, r in roles.items() if r == "unclassified"]
    counts: Dict[str, int] = {}
    for r in roles.values():
        counts[r] = counts.get(r, 0) + 1
    return {"roles": counts, "unclassified": unclassified, "missing_features": missing_features,
            "passed": not unclassified and not missing_features}


# ------------------------------------------------------------------------------------------------ cleaning
def _numeric(s: pd.Series, column: str) -> pd.Series:
    s = s.replace({v: np.nan for v in NA_TEXT})
    if column == "debt_to_income_ratio":
        s = s.map(lambda v: DTI_BANDS.get(v, v) if isinstance(v, str) else v)
    return pd.to_numeric(s, errors="coerce")


@dataclass
class Clean:
    X: pd.DataFrame          # model inputs only (FEATURES)
    y: np.ndarray            # 1 = denied, 0 = approved
    audit: pd.DataFrame      # protected attributes, for fairness measurement only
    raw_index: np.ndarray    # row numbers in the raw file (application ids)
    year: int


def clean(raw: pd.DataFrame, year: int) -> Clean:
    d = raw[raw[LABEL].isin([APPROVED, DENIED])]
    X = pd.DataFrame(index=d.index)
    for c in NUMERIC:
        X[c] = _numeric(d[c], c)
    for c in CATEGORICAL:
        X[c] = d[c].replace({"": "NA"}).astype(str)
    audit = d[[c for c in (lens[0] for lens in FAIRNESS_LENSES.values())]].copy()
    return Clean(X=X.reset_index(drop=True), y=(d[LABEL] == DENIED).astype(int).to_numpy(),
                 audit=audit.reset_index(drop=True), raw_index=d.index.to_numpy(), year=year)


# ------------------------------------------------------------------------------------------------ scans
def _single_auc(values: pd.Series, y: np.ndarray) -> float:
    """How well one column alone predicts y: each value (or numeric decile) is scored by its own outcome rate."""
    v = values.astype(str)
    num = pd.to_numeric(values.replace({t: np.nan for t in NA_TEXT}), errors="coerce")
    if v.nunique() > 50 and num.notna().mean() > 0.5:
        bins = pd.qcut(num.rank(method="first"), 10, labels=False).astype("Int64").astype(str)
        v = bins.where(num.notna(), "NA")
    rate = pd.Series(y, index=v.index).groupby(v).transform("mean")
    if len(np.unique(y)) < 2:
        return float("nan")
    a = roc_auc_score(y, rate)
    return float(max(a, 1 - a))


def leakage_scan(raw: pd.DataFrame) -> Dict[str, Any]:
    d = raw[raw[LABEL].isin([APPROVED, DENIED])]
    y = (d[LABEL] == DENIED).astype(int).to_numpy()
    rows = []
    for c in d.columns:
        if c == LABEL or role(c) in ("protected",):
            continue
        miss = d[c].isin(NA_TEXT).to_numpy()
        gap = float(abs(miss[y == 1].mean() - miss[y == 0].mean()))
        auc = _single_auc(d[c], y)
        flagged = auc >= LEAK_AUC or gap >= LEAK_MISSING_GAP
        rows.append({"column": c, "role": role(c), "auc": round(auc, 3), "missing_gap": round(gap, 3), "flagged": flagged})
    rows.sort(key=lambda r: -r["auc"])
    flagged = [r["column"] for r in rows if r["flagged"]]
    features_flagged = [c for c in flagged if role(c) == "feature"]
    undeclared = [c for c in flagged if c not in LEAKY and role(c) != "feature"]
    return {"limit_auc": LEAK_AUC, "limit_missing_gap": LEAK_MISSING_GAP, "flagged": flagged,
            "features_flagged": features_flagged, "flagged_not_declared_leaky": undeclared,
            "top": rows[:12], "passed": not features_flagged}


def proxy_scan(c: Clean) -> Dict[str, Any]:
    col, grp, ref = FAIRNESS_LENSES["race"]
    keep = c.audit[col].isin([grp, ref]).to_numpy()
    yg = (c.audit[col][keep] == grp).astype(int).to_numpy()
    rows = []
    for f in FEATURES:
        auc = _single_auc(c.X[f][keep].reset_index(drop=True).astype(object).where(c.X[f][keep].notna().to_numpy(), "NA"), yg)
        rows.append({"feature": f, "auc_black_vs_white": round(auc, 3), "flagged": auc >= PROXY_AUC})
    rows.sort(key=lambda r: -r["auc_black_vs_white"])
    flagged = [r["feature"] for r in rows if r["flagged"]]
    unjustified = [f for f in flagged if f not in PROXY_JUSTIFIED]
    return {"limit_auc": PROXY_AUC, "rows": rows, "flagged": flagged, "justified": {f: PROXY_JUSTIFIED[f] for f in flagged
            if f in PROXY_JUSTIFIED}, "unjustified": unjustified, "passed": not unjustified}


# ------------------------------------------------------------------------------------------------ quality gate
def quality_report(X: pd.DataFrame) -> Dict[str, Any]:
    """The data contract applied to a batch. Used on training data and on every inference window."""
    rows = []
    for f in FEATURES:
        missing = float(X[f].isna().mean()) if f in NUMERIC else float((X[f] == "NA").mean())
        oor = 0.0
        if f in CONTRACT:
            lo, hi = CONTRACT[f]
            v = X[f].dropna()
            oor = float(((v < lo) | (v > hi)).mean()) if len(v) else 0.0
        rows.append({"feature": f, "missing": round(missing, 4), "out_of_range": round(oor, 4),
                     "passed": missing <= MAX_MISSING and oor <= MAX_OUT_OF_RANGE})
    return {"max_missing": MAX_MISSING, "max_out_of_range": MAX_OUT_OF_RANGE, "rows": rows,
            "failed": [r["feature"] for r in rows if not r["passed"]], "passed": all(r["passed"] for r in rows)}


def record_violations(X: pd.DataFrame) -> pd.Series:
    """Per application: names of contract fields outside their range (empty string when clean)."""
    bad = pd.Series([""] * len(X), index=X.index, dtype=object)
    for f, (lo, hi) in CONTRACT.items():
        v = X[f]
        hit = v.notna() & ((v < lo) | (v > hi))
        bad[hit] = bad[hit] + (f + ";")
    return bad.str.rstrip(";")


# ------------------------------------------------------------------------------------------------ representativeness
def representativeness(c: Clean) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for lens, (col, grp, ref) in FAIRNESS_LENSES.items():
        g = c.audit[col].astype(str)
        tab = pd.DataFrame({"g": g, "denied": c.y}).groupby("g").denied.agg(["size", "mean"])
        rows = [{"group": k, "count": int(r["size"]), "denial_rate": round(float(r["mean"]), 4)}
                for k, r in tab.sort_values("size", ascending=False).iterrows()]
        ratio = None
        if grp in tab.index and ref in tab.index and tab.loc[grp, "size"] >= MIN_GROUP:
            ratio = round(float(tab.loc[grp, "mean"] / tab.loc[ref, "mean"]), 3)
        out[lens] = {"column": col, "group": grp, "reference": ref, "rows": rows, "denial_rate_ratio": ratio}
    return out


# ------------------------------------------------------------------------------------------------ splits
@dataclass
class Splits:
    train: Clean
    calib: Clean
    test: Clean


def _take(c: Clean, idx: np.ndarray) -> Clean:
    return Clean(X=c.X.iloc[idx].reset_index(drop=True), y=c.y[idx], audit=c.audit.iloc[idx].reset_index(drop=True),
                 raw_index=c.raw_index[idx], year=c.year)


def split_development(c: Clean, seed: int = 7) -> Splits:
    """2019 only: 70% train, 15% calibration (and threshold choice), 15% in-time test. Stratified by outcome."""
    idx = np.arange(len(c.y))
    tr, rest = train_test_split(idx, test_size=0.30, random_state=seed, stratify=c.y)
    ca, te = train_test_split(rest, test_size=0.50, random_state=seed, stratify=c.y[rest])
    return Splits(_take(c, tr), _take(c, ca), _take(c, te))


def stream_order(c: Clean, seed: int) -> Clean:
    """HMDA public files carry no application date, so within a year the order is a fixed random shuffle."""
    idx = np.random.default_rng(seed).permutation(len(c.y))
    return _take(c, idx)


def categories(train: pd.DataFrame) -> Dict[str, List[str]]:
    """The category values seen in training: anything else at inference is out of distribution."""
    return {f: sorted(train[f].unique().tolist()) for f in CATEGORICAL}


# ------------------------------------------------------------------------------------------------ the whole stage
@dataclass
class DataStageResult:
    manifest: List[Dict[str, Any]]
    policy: Dict[str, Any]
    leakage: Dict[str, Any]
    proxy: Dict[str, Any]
    quality: Dict[str, Any]
    representativeness: Dict[str, Any]
    data_version: str
    passed: bool

    def summary(self) -> Dict[str, Any]:
        return {"manifest": self.manifest, "policy": self.policy, "leakage": self.leakage, "proxy": self.proxy,
                "quality": self.quality, "representativeness": self.representativeness,
                "data_version": self.data_version, "passed": self.passed}


def run_data_stage(raw_dir: Path, log=None, years: Sequence[int] = (2019, 2021, 2023)
                   ) -> Tuple[DataStageResult, Dict[int, Clean], Dict[int, pd.DataFrame]]:
    """Load, check and clean every year; the training year (the first) decides the gate."""
    raws, cleans, manifest = {}, {}, []
    for y in years:
        p = Path(raw_dir) / f"hmda_DE_{y}.csv"
        raws[y] = load_raw(p)
        manifest.append(manifest_entry(p, y, raws[y]))
        cleans[y] = clean(raws[y], y)
    train_year = years[0]
    policy = column_policy(raws[train_year])
    leak = leakage_scan(raws[train_year])
    proxy = proxy_scan(cleans[train_year])
    quality = quality_report(cleans[train_year].X)
    rep = representativeness(cleans[train_year])
    version = frame_hash(cleans[train_year].X)
    passed = policy["passed"] and leak["passed"] and proxy["passed"] and quality["passed"]
    res = DataStageResult(manifest, policy, leak, proxy, quality, rep, version, passed)
    if log is not None:
        for m in manifest:
            log.append("data", "file_registered", m)
        log.append("data", "column_policy", {k: v for k, v in policy.items() if k != "roles"} | {"role_counts": policy["roles"]})
        log.append("data", "leakage_scan", {"flagged": leak["flagged"], "features_flagged": leak["features_flagged"],
                                            "passed": leak["passed"]})
        log.append("data", "proxy_scan", {"flagged": proxy["flagged"], "justified": sorted(proxy["justified"]),
                                          "unjustified": proxy["unjustified"], "passed": proxy["passed"]})
        log.append("data", "quality_gate", {"failed": quality["failed"], "passed": quality["passed"]})
        log.append("data", "data_stage_result", {"data_version": version, "passed": passed})
    return res, cleans, raws
