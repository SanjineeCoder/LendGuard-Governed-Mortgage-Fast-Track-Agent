import json

import pytest

from lendgov.audit import GENESIS, AuditLog, Entry, ProtectedAttributeInLog, TamperedLog, verify_entries


def make(n=5):
    t = iter(range(1000))
    log = AuditLog(clock=lambda: f"t{next(t)}")
    for i in range(n):
        log.append("inference", "decision", {"application": f"a{i}", "p_deny": 0.1 * i})
    return log


def test_chain_links_and_verifies():
    log = make()
    assert log.verify() is None
    assert log.entries[0].prev == GENESIS
    for a, b in zip(log.entries, log.entries[1:]):
        assert b.prev == a.digest
    assert log.head == log.entries[-1].digest


def test_empty_log_head_is_genesis():
    assert AuditLog().head == GENESIS


def _forge(e, payload):
    return Entry(e.seq, e.time, e.stage, e.event, json.dumps(payload, sort_keys=True, separators=(",", ":")),
                 e.prev, e.digest)


def test_edit_is_detected_at_the_entry():
    es = list(make().entries)
    es[2] = _forge(es[2], {"application": "a2", "p_deny": 0.0})
    assert verify_entries(es) == 2


def test_deletion_and_reordering_are_detected():
    es = list(make().entries)
    assert verify_entries(es[:2] + es[3:]) == 2
    assert verify_entries([es[1], es[0]] + es[2:]) == 0


def test_protected_attributes_are_refused_anywhere_in_a_payload():
    log = make(1)
    with pytest.raises(ProtectedAttributeInLog):
        log.append("inference", "decision", {"derived_race": "White"})
    with pytest.raises(ProtectedAttributeInLog):
        log.append("inference", "decision", {"x": [{"applicant_age": "35-44"}]})
    assert len(log) == 1


def test_unknown_stage_is_refused():
    with pytest.raises(ValueError):
        AuditLog().append("training", "x", {})


def test_jsonl_round_trip_and_tamper_on_load(tmp_path):
    log = make()
    p = tmp_path / "log.jsonl"
    log.save(p)
    back = AuditLog.from_jsonl(p.read_text())
    assert [e.digest for e in back.entries] == [e.digest for e in log.entries]
    lines = p.read_text().splitlines()
    lines[1] = lines[1].replace("a1", "zz")
    with pytest.raises(TamperedLog):
        AuditLog.from_jsonl("\n".join(lines))


def test_select_filters():
    log = make(3)
    log.append("governance", "mode_change", {"to": "human_only"})
    assert len(log.select("inference")) == 3
    assert len(log.select(event="mode_change")) == 1
    assert log.entries[0].data["application"] == "a0"
