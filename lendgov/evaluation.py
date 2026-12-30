"""Governed vs ungoverned, on the same real applications.

Development: HMDA Delaware 2019. Deployment stream: 2021 (refinance boom, lower denial rate) then 2023 (higher rates,
higher denial rate), in windows of 2,000 applications, shuffled within each year with a fixed seed (public HMDA has
no application dates).

  A  ungoverned          every column as an input (post-decision fields, race, sex, age, census tract included),
                         validated on 2019 where those fields exist, uncalibrated, approves below 0.5 and declines
                         above it, no input checks, no monitoring, no retraining. At application time the
                         post-decision fields do not exist yet, so in deployment they arrive empty.
  B  governed model,     the approved champion from the governed model stage, run with no input checks, no
     ungoverned run      monitors, no kill switch and no retraining: isolates what inference governance adds
  C  governed            the full pipeline: data gate, model gate and approval, agent with validation, monitors,
                         kill switch, champion/challenger retraining with approval, audit log

Drills (the same window given to A, B and C): a feed-wide unit bug (income in dollars instead of thousands) and a
handful of corrupted records small enough to pass the batch gate. Audit checks: tamper detection and decision
reconstruction from the raw files. Sensitivity: the governed pipeline at risk appetites of 3, 4 and 5 percent.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .audit import AuditLog, Entry, verify_entries
from .data import Clean, _take, clean, quality_report, run_data_stage, split_development
from .inference import APPROVE, HUMAN_ONLY, NORMAL, REFER, WINDOW, LoanAgent, input_digest, simulated_committee
from .models import (GATE, RISK_APPETITE, Registry, group_rates, less_discriminatory_alternative, reweigh,
                     run_model_stage, select_champion, train, validate)
from .schema import APPROVED, DENIED, FAIRNESS_LENSES, LABEL, LEAKY

DEPLOY_YEARS = (2021, 2023)
STREAM_SEED = {2021: 2021, 2023: 2023}
RETRAIN_WINDOWS = 10          # windows of human decisions needed before a challenger is trained
APPETITES = (0.03, 0.04, 0.05)


# ------------------------------------------------------------------------------------------------ the stream
@dataclass
class StreamWindow:
    index: int
    year: int
    clean: Clean
    raw: pd.DataFrame
    ids: List[str]


def build_stream(cleans: Dict[int, Clean], raws: Dict[int, pd.DataFrame], window: int = WINDOW,
                 limit: Optional[int] = None) -> List[StreamWindow]:
    out: List[StreamWindow] = []
    for y in DEPLOY_YEARS:
        perm = np.random.default_rng(STREAM_SEED[y]).permutation(len(cleans[y].y))
        c = _take(cleans[y], perm)
        raw = raws[y][raws[y][LABEL].isin([APPROVED, DENIED])].iloc[perm].reset_index(drop=True)
        for s in range(0, len(c.y) - window + 1, window):
            idx = np.arange(s, s + window)
            w = _take(c, idx)
            out.append(StreamWindow(len(out), y, w, raw.iloc[idx].reset_index(drop=True),
                                    [f"{y}-{int(i)}" for i in w.raw_index]))
            if limit is not None and len(out) >= limit:
                return out
    return out


# ------------------------------------------------------------------------------------------------ outcome summary
def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    d = np.concatenate([r["decision"] for r in rows])
    y = np.concatenate([r["y"] for r in rows])
    audit = pd.concat([r["audit"] for r in rows], ignore_index=True)
    approve, decline = d == APPROVE, d == "decline"
    return {"applications": int(len(y)), "automated_rate": round(float((approve | decline).mean()), 4),
            "auto_approved": int(approve.sum()), "auto_declined": int(decline.sum()),
            "referred": int((d == REFER).sum()),
            "wrong_approvals": int((approve & (y == 1)).sum()),
            "wrong_approval_rate": round(float(y[approve].mean()), 4) if approve.any() else 0.0,
            "wrong_declines": int((decline & (y == 0)).sum()),
            "air": {k: v["ratio"] for k, v in group_rates(approve, audit).items()},
            "equal_opportunity": {k: v["ratio"] for k, v in group_rates(approve, audit, mask=(y == 0)).items()}}


def by_year(rows):
    return {str(y): summarise([r for r in rows if r["year"] == y]) for y in DEPLOY_YEARS
            if any(r["year"] == y for r in rows)}


# ------------------------------------------------------------------------------------------------ A: ungoverned
def _all_columns(raw: pd.DataFrame, numeric_cols: Optional[List[str]] = None) -> Tuple[pd.DataFrame, List[str]]:
    d = raw.drop(columns=[LABEL])
    na = {"Exempt": np.nan, "NA": np.nan, "": np.nan}
    if numeric_cols is None:
        numeric_cols = []
        for c in d.columns:
            v = pd.to_numeric(d[c].replace(na), errors="coerce")
            if v.notna().sum() > 0 and v.notna().sum() >= 0.9 * (d[c] != "").sum() and d[c].nunique() > 20:
                numeric_cols.append(c)
    out = pd.DataFrame(index=d.index)
    for c in d.columns:
        out[c] = pd.to_numeric(d[c].replace(na), errors="coerce") if c in numeric_cols else d[c].astype("category")
    return out, numeric_cols


class Ungoverned:
    """What a team without data or model governance builds: every column in, the best validation score wins."""

    def __init__(self, raw2019: pd.DataFrame, seed: int = 7):
        d = raw2019[raw2019[LABEL].isin([APPROVED, DENIED])].reset_index(drop=True)
        y = (d[LABEL] == DENIED).astype(int).to_numpy()
        X, self.numeric = _all_columns(d)
        self.cats = {c: X[c].cat.categories for c in X.columns if c not in self.numeric}
        test = np.random.default_rng(seed).random(len(y)) < 0.15
        self.est = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                                      random_state=11, n_jobs=2, verbose=-1)
        self.est.fit(X[~test], y[~test])
        p = self.est.predict_proba(X[test])[:, 1]
        imp = self.est.booster_.feature_importance("gain")
        top = [n for _, n in sorted(zip(imp, self.est.booster_.feature_name()), reverse=True)]
        self.validation = {"auc": round(float(roc_auc_score(y[test], p)), 4),
                           "accuracy": round(float(((p > 0.5) == y[test]).mean()), 4), "inputs": int(X.shape[1]),
                           "leaky_inputs": sum(1 for c in X.columns if c in LEAKY), "top_features": top[:5]}

    def decide(self, raw: pd.DataFrame, X_override: Optional[pd.DataFrame] = None) -> Tuple[np.ndarray, np.ndarray]:
        r = raw.copy()
        for c in LEAKY:                  # not yet known when the application is decided
            if c in r.columns:
                r[c] = ""
        X, _ = _all_columns(r, self.numeric)
        for c, cats in self.cats.items():
            v = X[c].astype(str)
            X[c] = pd.Categorical(v.where(v.isin(cats)), categories=cats)
        if X_override is not None:
            for c in X_override.columns:
                X[c] = X_override[c].to_numpy()
        p = self.est.predict_proba(X)[:, 1]
        return p, np.where(p > 0.5, "decline", APPROVE).astype(object)


def run_ungoverned(raws, stream: List[StreamWindow]) -> Tuple[Dict[str, Any], Ungoverned]:
    u = Ungoverned(raws[2019])
    rows = [{"year": w.year, "decision": u.decide(w.raw)[1], "y": w.clean.y, "audit": w.clean.audit} for w in stream]
    return {"validation": u.validation, "deployment": summarise(rows), "by_year": by_year(rows),
            "decisions_logged": 0, "referrals_explained": None}, u


# ------------------------------------------------------------------------------------------------ B: frozen model
def run_frozen(model, stream: List[StreamWindow]) -> Dict[str, Any]:
    rows = [{"year": w.year, "decision": np.where(model.predict(w.clean.X) <= model.threshold, APPROVE,
                                                   REFER).astype(object), "y": w.clean.y, "audit": w.clean.audit}
            for w in stream]
    return {"deployment": summarise(rows), "by_year": by_year(rows), "decisions_logged": 0,
            "referrals_explained": None}


# ------------------------------------------------------------------------------------------------ C: governed
@dataclass
class Development:
    log: AuditLog
    data: Any
    cleans: Dict[int, Clean]
    raws: Dict[int, pd.DataFrame]
    splits: Any
    registry: Registry
    results: Dict[str, Any]
    lda: Dict[str, Any]
    champion: str


def develop(raw_dir: Path, appetite: float = RISK_APPETITE, approver=simulated_committee) -> Development:
    log = AuditLog()
    data, cleans, raws = run_data_stage(Path(raw_dir), log)
    if not data.passed:
        log.append("governance", "pipeline_stopped", {"stage": "data"})
        raise RuntimeError("data stage gate failed")
    splits = split_development(cleans[2019])
    reg, results = run_model_stage(splits, data.data_version, log, appetite)
    lda = less_discriminatory_alternative(results)
    log.append("model", "less_discriminatory_alternative", lda)
    champ = select_champion(results, exclude=() if lda["alternative_preferred"] else ("gradient_boosting_no_ltv",))
    who = approver(reg.records[results[champ]["id"]], results[champ])
    if not who:
        raise RuntimeError("no approved champion")
    reg.approve(results[champ]["id"], **who)
    return Development(log, data, cleans, raws, splits, reg, results, lda, champ)


def _concat(parts: List[Clean], year: int) -> Clean:
    return Clean(pd.concat([c.X for c in parts], ignore_index=True), np.concatenate([c.y for c in parts]),
                 pd.concat([c.audit for c in parts], ignore_index=True),
                 np.concatenate([c.raw_index for c in parts]), year)


def train_challenger(buffer: List[StreamWindow], history: List[Clean], name: str, appetite: float = RISK_APPETITE,
                     seed: int = 5):
    """Recent human-decided windows: 60% join all earlier labelled data for training, 20% calibrate (threshold and
    probabilities must fit the current population), 20% are the held-out validation set."""
    recent = _concat([w.clean for w in buffer], buffer[-1].year)
    idx = np.random.default_rng(seed).permutation(len(recent.y))
    a, b = int(0.6 * len(idx)), int(0.8 * len(idx))
    tr = _concat(history + [_take(recent, idx[:a])], recent.year)
    ca, te = _take(recent, idx[a:b]), _take(recent, idx[b:])
    race = tr.audit[FAIRNESS_LENSES["race"][0]].to_numpy()
    m = train("gradient_boosting", tr, ca, name=name, weights=reweigh(tr.y, race), appetite=appetite,
              notes=f"challenger: {len(tr.y)} training applications incl. {a} recent human decisions "
                    f"(windows {buffer[0].index}-{buffer[-1].index}); calibrated and validated on the recent population")
    return m, validate(m, te, appetite), m.predict(ca.X), _take(recent, idx[:b])


@dataclass
class GovernedRun:
    dev: Development
    agent: LoanAgent
    windows: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    rows: List[Dict[str, Any]] = field(default_factory=list)


def run_governed(dev: Development, stream: List[StreamWindow], appetite: float = RISK_APPETITE,
                 approver=simulated_committee, retrain: bool = True) -> GovernedRun:
    reg, log = dev.registry, dev.log
    m = reg.models[dev.results[dev.champion]["id"]]
    agent = LoanAgent(reg, dev.results[dev.champion]["id"], log, m.predict(dev.splits.calib.X), appetite)
    run = GovernedRun(dev, agent)
    buffer: List[StreamWindow] = []
    history: List[Clean] = [dev.splits.train]
    for w in stream:
        win = agent.decide(w.clean.X, w.ids, w.index, w.year)
        rep = agent.monitor(win, w.clean.y, w.clean.audit)
        run.windows.append(rep)
        run.rows.append({"year": w.year, "decision": win.decision, "y": w.clean.y, "audit": w.clean.audit})
        if not win.quality_passed:
            run.events.append({"window": w.index, "year": w.year, "event": "data incident",
                               "detail": "quality gate failed: window referred"})
            continue
        if rep["alarms"] and agent.mode == NORMAL:
            agent.set_mode(HUMAN_ONLY, "monitor alarm: " + ", ".join(rep["alarms"]))
            log.append("governance", "retraining_requested", {"window": w.index, "alarms": rep["alarms"]})
            run.events.append({"window": w.index, "year": w.year, "event": "kill switch",
                               "detail": ", ".join(rep["alarms"]), "model": agent.model_id})
            buffer = []
            continue
        if agent.mode == HUMAN_ONLY and retrain:
            buffer.append(w)                        # people decided every application in it: fresh labels
            if len(buffer) >= RETRAIN_WINDOWS:
                name = f"challenger_w{w.index}"
                cm, cv, cref, used = train_challenger(buffer[-RETRAIN_WINDOWS:], history, name, appetite)
                fid = reg.register(cm, cv, dev.data.data_version)
                who = approver(reg.records[fid], cv)
                ev = cv["metrics"]
                run.events.append({"window": w.index, "year": w.year, "event": "challenger", "detail": name,
                                   "id": fid, "gate_failed": cv["failed"], "approved": bool(who), "auc": ev["auc"],
                                   "wrong_auto_rate": ev["wrong_auto_rate"], "auto_rate": ev["auto_rate"],
                                   "air_race": ev["air"]["race"]["ratio"],
                                   "eo_race": ev["equal_opportunity"]["race"]["ratio"],
                                   "four_fifths_review": cv["four_fifths_review"]})
                if who:
                    reg.approve(fid, **who)
                    agent.promote(fid, cref)
                    history.append(used)
                    run.events.append({"window": w.index, "year": w.year, "event": "automation resumed",
                                       "detail": name + " approved", "model": fid})
                    buffer = []
    return run


def governed_summary(run: GovernedRun) -> Dict[str, Any]:
    dec = run.dev.log.select("inference", "decision")
    referred = [e for e in dec if e.data["decision"] == REFER]
    explained = sum(1 for e in referred if e.data["reasons"] or e.data["flag"])
    modes: Dict[str, int] = {}
    for r in run.windows:
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1
    return {"deployment": summarise(run.rows), "by_year": by_year(run.rows), "decisions_logged": len(dec),
            "referrals_explained": round(explained / len(referred), 4) if referred else 1.0,
            "windows_by_mode": modes, "events": run.events,
            "challengers": sum(1 for e in run.events if e["event"] == "challenger"),
            "challengers_approved": sum(1 for e in run.events if e["event"] == "challenger" and e["approved"]),
            "kill_switches": sum(1 for e in run.events if e["event"] == "kill switch")}


# ------------------------------------------------------------------------------------------------ drills
def drills(dev: Development, stream: List[StreamWindow], u: Ungoverned) -> Dict[str, Any]:
    """The first 2021 window, corrupted two ways, given to A, B and C (the approved development champion)."""
    w = stream[0]
    champ_id = dev.results[dev.champion]["id"]
    model = dev.registry.models[champ_id]
    out = {}
    unit = w.clean.X.copy()
    unit["income"] = unit["income"] * 1000                      # feed sends dollars instead of thousands
    few = w.clean.X.copy()
    hit = np.random.default_rng(3).choice(len(few), 10, replace=False)
    few.loc[hit, "income"] = few.loc[hit, "income"] * 1000          # a few records keyed in dollars
    clean_p = model.predict(w.clean.X)
    for name, X, rows in (("unit_bug", unit, np.arange(len(unit))), ("corrupted_records", few, hit)):
        log = AuditLog()
        agent = LoanAgent(dev.registry, champ_id, log, clean_p)
        win = agent.decide(X, w.ids, 0, w.year)
        g = win.decision == APPROVE
        b = model.predict(X) <= model.threshold
        a = u.decide(w.raw, X_override=X[["income"]])[1] == APPROVE
        changed = b != (clean_p <= model.threshold)
        out[name] = {
            "description": ("every application's income multiplied by 1,000" if name == "unit_bug" else
                            "10 of 2,000 records with income multiplied by 1,000"),
            "batch_gate_passed": win.quality_passed,
            "governed": {"auto_approved": int(g.sum()), "wrong_approvals": int((g & (w.clean.y == 1)).sum()),
                         "corrupted_auto_approved": int(g[rows].sum()),
                         "flagged": int(sum(1 for f in win.flags if f))},
            "frozen": {"auto_approved": int(b.sum()), "wrong_approvals": int((b & (w.clean.y == 1)).sum()),
                       "corrupted_auto_approved": int(b[rows].sum()), "decisions_changed": int(changed.sum())},
            "ungoverned": {"auto_approved": int(a.sum()), "wrong_approvals": int((a & (w.clean.y == 1)).sum())},
        }
    return out


# ------------------------------------------------------------------------------------------------ audit checks
def audit_checks(dev: Development, stream: List[StreamWindow], sample: int = 300) -> Dict[str, Any]:
    log = dev.log
    entries = list(log.entries)
    intact = log.verify() is None
    dec_idx = [i for i, e in enumerate(entries) if e.stage == "inference" and e.event == "decision"]
    target = dec_idx[len(dec_idx) // 2]
    e = entries[target]
    forged = json.loads(e.payload)
    forged["decision"] = APPROVE if forged["decision"] == REFER else REFER
    tampered = entries[:target] + [Entry(e.seq, e.time, e.stage, e.event, json.dumps(forged, sort_keys=True,
                                         separators=(",", ":")), e.prev, e.digest)] + entries[target + 1:]
    deleted = entries[:target] + entries[target + 1:]
    # Reconstruction: re-derive sampled decisions from the raw files and the registered model.
    by_id = {}
    for w in stream:
        for i, a in enumerate(w.ids):
            by_id[a] = (w, i)
    rng = np.random.default_rng(1)
    picks = rng.choice(dec_idx, min(sample, len(dec_idx)), replace=False)
    ok = 0
    for i in picks:
        d = entries[i].data
        w, j = by_id[d["application"]]
        year, raw_row = d["application"].split("-")
        raw = dev.raws[int(year)].loc[[int(raw_row)]]
        c = clean(raw, int(year))
        same_input = input_digest(c.X.iloc[0].to_dict()) == d["input"]
        p = float(dev.registry.models[d["model"]].predict(c.X)[0])
        same_p = abs(round(p, 5) - d["p_deny"]) < 1e-9
        ok += int(same_input and same_p)
    return {"entries": len(entries), "decisions": len(dec_idx), "chain_intact": intact,
            "edit_detected_at": verify_entries(tampered), "deletion_detected_at": verify_entries(deleted),
            "tampered_entry": target, "reconstructed": ok, "reconstruction_sample": int(len(picks)),
            "protected_fields_in_log": 0}


# ------------------------------------------------------------------------------------------------ fairness frontier
def frontier(model, stream: List[StreamWindow], year: int = 2021) -> List[Dict[str, Any]]:
    ws = [w for w in stream if w.year == year]
    X = pd.concat([w.clean.X for w in ws], ignore_index=True)
    y = np.concatenate([w.clean.y for w in ws])
    a = pd.concat([w.clean.audit for w in ws], ignore_index=True)
    p = model.predict(X)
    out = []
    for t in np.round(np.arange(0.02, 0.205, 0.01), 3):
        auto = p <= t
        out.append({"threshold": float(t), "auto_rate": round(float(auto.mean()), 4),
                    "wrong_auto_rate": round(float(y[auto].mean()), 4),
                    "air_race": group_rates(auto, a)["race"]["ratio"],
                    "eo_race": group_rates(auto, a, mask=(y == 0))["race"]["ratio"]})
    return out


# ------------------------------------------------------------------------------------------------ everything
def run_all(raw_dir: Path, out_dir: Optional[Path] = None, appetites=APPETITES) -> Dict[str, Any]:
    dev = develop(raw_dir)
    stream = build_stream(dev.cleans, dev.raws)
    A, u = run_ungoverned(dev.raws, stream)
    champ = dev.registry.models[dev.results[dev.champion]["id"]]
    B = run_frozen(champ, stream)
    drill = drills(dev, stream, u)              # before deployment: the development champion is still approved
    run = run_governed(dev, stream)
    C = governed_summary(run)
    results = {
        "data": dev.data.summary(),
        "models": {n: {k: v for k, v in r.items()} for n, r in dev.results.items()},
        "less_discriminatory_alternative": dev.lda,
        "champion": dev.champion,
        "registry": list(dev.registry.records.values()),
        "deployment": {"A_ungoverned": A, "B_frozen": B, "C_governed": C},
        "windows": run.windows,
        "drills": drill,
        "audit": audit_checks(dev, stream),
        "frontier_2021": frontier(champ, stream),
        "settings": {"risk_appetite": RISK_APPETITE, "gate": GATE, "window": WINDOW,
                     "retrain_windows": RETRAIN_WINDOWS, "stream_windows": len(stream),
                     "stream_applications": len(stream) * WINDOW},
    }
    sens = []
    for ap in appetites:
        d2 = dev if ap == RISK_APPETITE else develop(raw_dir, appetite=ap)
        s = C if ap == RISK_APPETITE else governed_summary(run_governed(d2, build_stream(d2.cleans, d2.raws), ap))
        dep = s["deployment"]
        sens.append({"appetite": ap, "champion_threshold": d2.registry.models[d2.results[d2.champion]["id"]].threshold,
                     "automated_rate": dep["automated_rate"], "wrong_approvals": dep["wrong_approvals"],
                     "wrong_approval_rate": dep["wrong_approval_rate"], "air_race": dep["air"]["race"],
                     "eo_race": dep["equal_opportunity"]["race"], "kill_switches": s["kill_switches"],
                     "challengers_approved": s["challengers_approved"]})
    results["sensitivity"] = sens
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=str))
        import gzip
        with gzip.open(out_dir / "audit_log.jsonl.gz", "wt", encoding="ascii") as fh:
            fh.write(dev.log.to_jsonl())
        (out_dir / "audit_log_head.txt").write_text(dev.log.head + "\n")
        dev.registry.save(out_dir / "model_registry.json")
    return results
