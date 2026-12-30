import json
from pathlib import Path

import pytest

from lendgov.evaluation import Ungoverned, drills, frontier, run_frozen, summarise

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def ungoverned(dev):
    return Ungoverned(dev.raws[2019])


def test_ungoverned_looks_perfect_because_it_leaks(ungoverned):
    v = ungoverned.validation
    assert v["auc"] > 0.99 and v["leaky_inputs"] > 10
    assert "denial_reason-1" in v["top_features"]


def test_ungoverned_collapses_at_application_time(ungoverned, stream):
    w = stream[0]
    p, d = ungoverned.decide(w.raw)
    assert (d != "refer").all()                 # it decides everything itself
    s = summarise([{"year": w.year, "decision": d, "y": w.clean.y, "audit": w.clean.audit}])
    assert s["wrong_approval_rate"] > 0.15


def test_frozen_model_makes_no_record(dev, champion, stream):
    b = run_frozen(champion, stream)
    assert b["decisions_logged"] == 0 and b["deployment"]["applications"] == len(stream) * 2000


def test_drills(dev, stream, ungoverned):
    r = drills(dev, stream, ungoverned)
    u = r["unit_bug"]
    assert not u["batch_gate_passed"] and u["governed"]["auto_approved"] == 0
    assert u["frozen"]["corrupted_auto_approved"] > 0
    c = r["corrupted_records"]
    assert c["batch_gate_passed"] and c["governed"]["corrupted_auto_approved"] == 0


def test_frontier_shows_the_trade_off(champion, stream):
    f = frontier(champion, stream)
    assert f[0]["wrong_auto_rate"] <= f[-1]["wrong_auto_rate"]
    assert f[0]["air_race"] <= f[-1]["air_race"]


def test_saved_results_match_the_story():
    p = ROOT / "results" / "results.json"
    if not p.exists():
        pytest.skip("run `make evaluate` first")
    r = json.loads(p.read_text())
    A, B, C = (r["deployment"][k]["deployment"] for k in ("A_ungoverned", "B_frozen", "C_governed"))
    assert C["wrong_approvals"] < B["wrong_approvals"] < A["wrong_approvals"]
    assert C["auto_declined"] == 0 and B["auto_declined"] == 0
    assert r["deployment"]["C_governed"]["decisions_logged"] == C["applications"]
    assert r["deployment"]["C_governed"]["referrals_explained"] == 1.0
    a = r["audit"]
    assert a["chain_intact"] and a["edit_detected_at"] == a["tampered_entry"]
    assert a["reconstructed"] == a["reconstruction_sample"]


@pytest.fixture(scope="module")
def governed(raw_dir, monkeypatch_module):
    import lendgov.evaluation as E
    monkeypatch_module.setattr(E, "RETRAIN_WINDOWS", 2)
    d = E.develop(raw_dir)
    s = E.build_stream(d.cleans, d.raws, limit=8)
    return d, s, E.run_governed(d, s)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_governed_loop_kills_retrains_and_needs_approval(governed):
    from lendgov.evaluation import governed_summary
    d, s, run = governed
    g = governed_summary(run)
    kinds = [e["event"] for e in g["events"]]
    assert kinds[0] == "kill switch"                          # 2021 starts outside the risk appetite
    assert "challenger" in kinds
    for e in g["events"]:
        if e["event"] == "challenger":
            assert e["approved"] == (e["gate_failed"] == [])
    assert g["decisions_logged"] == 8 * 2000 and g["referrals_explained"] == 1.0
    assert g["deployment"]["auto_declined"] == 0
    assert d.log.verify() is None
    approvals = d.log.select("governance", "model_approved")
    assert len(approvals) == 1 + g["challengers_approved"]


def test_rejecting_approver_keeps_automation_off(raw_dir, monkeypatch_module):
    import lendgov.evaluation as E
    d = E.develop(raw_dir)
    s = E.build_stream(d.cleans, d.raws, limit=6)
    run = E.run_governed(d, s, approver=lambda rec, v: None)
    assert all(r["mode"] == "human_only" for r in run.windows[1:])
    assert not d.log.select("governance", "champion_replaced")


def test_audit_checks_detect_tampering_and_reconstruct(governed):
    from lendgov.evaluation import audit_checks
    d, s, run = governed
    a = audit_checks(d, s, sample=50)
    assert a["chain_intact"] and a["edit_detected_at"] == a["tampered_entry"] == a["deletion_detected_at"]
    assert a["reconstructed"] == 50


def test_development_stops_without_an_approver(raw_dir):
    import lendgov.evaluation as E
    with pytest.raises(RuntimeError):
        E.develop(raw_dir, approver=lambda rec, v: None)
