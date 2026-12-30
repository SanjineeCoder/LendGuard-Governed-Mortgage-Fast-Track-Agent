import numpy as np
import pandas as pd
import pytest

from lendgov.models import (GATE, RISK_APPETITE, NotApproved, Registry, choose_threshold, ece, group_rates, reweigh,
                            validate)
from lendgov.schema import FAIRNESS_LENSES


def test_reweighing_makes_group_and_outcome_independent():
    rng = np.random.default_rng(0)
    g = rng.choice(["a", "b"], 5000, p=[0.8, 0.2])
    y = (rng.random(5000) < np.where(g == "b", 0.4, 0.2)).astype(int)
    w = reweigh(y, g)
    for grp in ("a", "b"):
        m = g == grp
        assert abs(np.average(y[m], weights=w[m]) - y.mean()) < 1e-9


def test_threshold_respects_appetite():
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    t = choose_threshold(y, p, 0.05)
    assert y[p <= t].mean() <= 0.05 and t > 0


def test_ece_is_zero_for_perfect_calibration():
    p = np.repeat([0.1, 0.5, 0.9], 1000)
    y = np.concatenate([np.r_[np.ones(100), np.zeros(900)], np.r_[np.ones(500), np.zeros(500)],
                        np.r_[np.ones(900), np.zeros(100)]])
    assert ece(y, p) < 1e-9


def test_group_rates_and_small_groups():
    col, grp, ref = FAIRNESS_LENSES["race"]
    audit = pd.DataFrame({c: ["x"] * 300 for c, _, _ in FAIRNESS_LENSES.values()})
    audit[col] = [grp] * 150 + [ref] * 150
    d = np.r_[np.ones(60), np.zeros(90), np.ones(120), np.zeros(30)].astype(bool)
    r = group_rates(d, audit)["race"]
    assert r["ratio"] == pytest.approx(0.4 / 0.8, abs=1e-3)
    assert group_rates(d, audit)["sex"]["ratio"] is None


def test_naive_bayes_fails_the_gate_and_boosting_passes(dev):
    assert not dev.results["naive_bayes"]["passed"]
    assert "fairness" in dev.results["naive_bayes"]["failed"]
    assert dev.results["gradient_boosting_reweighed"]["passed"]
    assert dev.champion == "gradient_boosting_reweighed"


def test_reweighing_improves_fairness_without_losing_accuracy(dev):
    a, b = dev.results["gradient_boosting"]["metrics"], dev.results["gradient_boosting_reweighed"]["metrics"]
    assert b["air"]["race"]["ratio"] > a["air"]["race"]["ratio"]
    assert b["auc"] >= a["auc"] - 0.005


def test_less_discriminatory_alternative_is_documented(dev):
    lda = dev.lda
    assert lda["alternative_preferred"] is False
    assert "keep loan-to-value" in lda["conclusion"]


def test_champion_is_calibrated_and_explains(dev, champion):
    m = dev.results[dev.champion]["metrics"]
    assert m["auc"] >= GATE["auc"] and m["ece"] <= GATE["ece"]
    assert m["wrong_auto_rate"] <= RISK_APPETITE + GATE["appetite_slack"]
    X = dev.splits.test.X.head(50)
    for r in champion.reasons(X, k=3):
        assert len(r) <= 3 and all(v > 0 for _, v in r)
    c = champion.contributions(X)
    assert list(c.columns) == list(champion.features)


def test_every_model_kind_gives_reasons(dev):
    X = dev.splits.test.X.head(5)
    for name in ("naive_bayes", "logistic_regression"):
        m = dev.registry.models[dev.results[name]["id"]]
        assert len(m.reasons(X)) == 5
        assert m.contributions(X).shape == (5, len(m.features))


def test_input_policy_bans_protected_leaky_and_unknown():
    from lendgov.models import banned_inputs
    from lendgov.schema import FEATURES
    assert banned_inputs(FEATURES) == []
    assert banned_inputs(("income", "interest_rate", "derived_race", "census_tract", "mystery")) == [
        "interest_rate", "derived_race", "census_tract", "mystery"]


def test_gate_fails_a_model_with_a_banned_input(dev, champion, monkeypatch):
    import lendgov.models as M
    monkeypatch.setattr(M, "banned_inputs", lambda f: ["interest_rate"])
    v = validate(champion, dev.splits.test)
    assert "inputs" in v["failed"] and not v["passed"]


def test_registry_refuses_rejected_and_unapproved(dev):
    reg = dev.registry
    nb = dev.results["naive_bayes"]["id"]
    with pytest.raises(NotApproved):
        reg.approve(nb, "Someone", "role", "because")
    with pytest.raises(NotApproved):
        reg.deployable(nb)
    lr = dev.results["logistic_regression"]["id"]
    with pytest.raises(NotApproved):
        reg.deployable(lr)


def test_approval_needs_name_rationale_and_fairness_acknowledgement(dev):
    reg = Registry(records={k: dict(v) for k, v in dev.registry.records.items()}, models=dev.registry.models)
    lr = dev.results["logistic_regression"]["id"]
    assert reg.records[lr]["four_fifths_review"]
    with pytest.raises(NotApproved):
        reg.approve(lr, " ", "role", "reason")
    with pytest.raises(NotApproved):
        reg.approve(lr, "Approver", "role", "reason")             # no fairness acknowledgement
    reg.approve(lr, "Approver", "role", "reason", fairness_acknowledgement="accepted with evidence")
    assert reg.champion == lr
    assert reg.deployable(lr)


def test_approval_retires_previous_champion(dev):
    reg = Registry(records={k: dict(v) for k, v in dev.registry.records.items()}, models=dev.registry.models)
    old = reg.champion
    gb = dev.results["gradient_boosting"]["id"]
    reg.approve(gb, "Approver", "role", "reason")
    assert reg.records[old]["status"] == "retired" and reg.champion == gb


def test_model_stage_is_logged(dev):
    events = [e.event for e in dev.log.entries if e.stage in ("model", "governance")]
    assert events.count("model_registered") >= 5 and "model_approved" in events


def test_fingerprint_is_stable(champion):
    assert champion.fingerprint() == champion.fingerprint()
