import numpy as np
import pandas as pd
import pytest

from lendgov.audit import AuditLog
from lendgov.inference import (APPROVE, FAIRNESS_MIN_WINDOWS, HUMAN_ONLY, NORMAL, REFER, LoanAgent, input_digest,
                               psi, simulated_committee)
from lendgov.models import NotApproved
from lendgov.schema import PROTECTED


@pytest.fixture
def agent(dev, champion):
    return LoanAgent(dev.registry, dev.results[dev.champion]["id"], AuditLog(), champion.predict(dev.splits.calib.X))


def test_agent_refuses_unapproved_model(dev, champion):
    with pytest.raises(NotApproved):
        LoanAgent(dev.registry, dev.results["naive_bayes"]["id"], AuditLog(), np.zeros(10))


def test_agent_never_declines_and_logs_every_decision(agent, stream):
    w = stream[0]
    win = agent.decide(w.clean.X, w.ids, 0, w.year)
    assert set(win.decision) <= {APPROVE, REFER}
    dec = agent.log.select("inference", "decision")
    assert len(dec) == len(w.ids)
    for e in dec:
        assert not set(e.data) & set(PROTECTED)
        if e.data["decision"] == REFER:
            assert e.data["reasons"] or e.data["flag"]
        else:
            assert e.data["p_deny"] <= e.data["threshold"]


def test_kill_switch_refers_everything(agent, stream):
    agent.set_mode(HUMAN_ONLY, "test")
    w = stream[1]
    win = agent.decide(w.clean.X, w.ids, 1, w.year)
    assert (win.decision == REFER).all() and set(win.flags) == {"kill switch"}
    assert agent.log.select("governance", "mode_change")


def test_data_incident_refers_window_and_is_logged(agent, stream):
    w = stream[0]
    X = w.clean.X.copy()
    X["income"] = X["income"] * 1000
    win = agent.decide(X, w.ids, 0, w.year)
    assert not win.quality_passed and (win.decision == REFER).all()
    assert agent.log.select("inference", "data_incident")
    rep = agent.monitor(win, w.clean.y, w.clean.audit)
    assert rep["alarms"] == []          # a data incident is not blamed on the model
    assert agent.mode == NORMAL


def test_record_validation_refers_bad_records(agent, stream):
    w = stream[0]
    X = w.clean.X.copy()
    X.loc[0, "loan_to_value_ratio"] = 9000
    X.loc[1, "aus-1"] = "never-seen"
    X.loc[2, "income"] = np.nan
    flags = agent.validate_records(X)
    assert flags[0].startswith("out of range") and flags[1].startswith("unseen category")
    assert flags[2] == "missing key field"
    win = agent.decide(X, w.ids, 0, w.year)
    assert (win.decision[:3] == REFER).all()


def test_monitor_risk_alarm(agent, stream):
    w = stream[0]
    win = agent.decide(w.clean.X, w.ids, 0, w.year)
    y = w.clean.y.copy()
    y[win.decision == APPROVE] = 1          # every auto-approval turns out bad
    rep = agent.monitor(win, y, w.clean.audit)
    assert "risk" in rep["alarms"]


def test_fairness_needs_warm_up(agent, stream):
    w = stream[0]
    audit = w.clean.audit.copy()
    win = agent.decide(w.clean.X, w.ids, 0, w.year)
    col = "derived_race"
    black = (audit[col] == "Black or African American").to_numpy()
    dec = win.decision.copy()
    dec[black] = REFER                       # no Black applicant fast-tracked: grossly unfair
    win.decision = dec
    for i in range(FAIRNESS_MIN_WINDOWS):
        rep = agent.monitor(win, w.clean.y, audit)
        if i < FAIRNESS_MIN_WINDOWS - 1:
            assert "fairness" in rep["warnings"] and "fairness" not in rep["alarms"]
    assert "fairness" in rep["alarms"]


def test_promote_resets_history_and_mode(agent, dev, champion, stream):
    agent.set_mode(HUMAN_ONLY, "test")
    agent.history = [1, 2]
    agent.promote(dev.results[dev.champion]["id"], champion.predict(dev.splits.calib.X))
    assert agent.mode == NORMAL and agent.history == []
    assert agent.log.select("governance", "champion_replaced")


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.random(5000)
    assert psi(a, rng.random(5000)) < 0.02
    assert psi(a, rng.random(5000) ** 4) > 0.25
    assert psi(np.zeros(10), np.zeros(10)) == 0.0


def test_input_digest_is_type_stable():
    assert input_digest({"income": 98, "aus-1": "1"}) == input_digest({"income": 98.0, "aus-1": "1"})
    assert input_digest({"income": float("nan")}) == input_digest({"income": None})


def test_simulated_committee_follows_the_gate(dev):
    nb = dev.results["naive_bayes"]
    assert simulated_committee({}, nb) is None
    lr = dev.results["logistic_regression"]
    who = simulated_committee({}, lr)
    assert who and who["fairness_acknowledgement"]
