import numpy as np
import pandas as pd

from lendgov import schema
from lendgov.data import (DTI_BANDS, column_policy, frame_hash, quality_report, record_violations, sha256,
                          split_development)


def test_every_hmda_column_has_one_role(data_stage):
    res, cleans, raws, _ = data_stage
    groups = [schema.FEATURES, schema.PROTECTED, schema.PROXY, schema.LEAKY, schema.OTHER]
    flat = [c for g in groups for c in g]
    assert len(flat) == len(set(flat)), "a column is in two roles"
    for raw in raws.values():
        assert column_policy(raw)["unclassified"] == []


def test_features_exclude_protected_proxy_and_leaky():
    for f in schema.FEATURES:
        assert schema.role(f) == "feature"
    assert not set(schema.FEATURES) & (set(schema.PROTECTED) | set(schema.PROXY) | set(schema.LEAKY))


def test_unclassified_column_fails_policy():
    raw = pd.DataFrame({c: ["1"] for c in schema.FEATURES} | {"mystery": ["x"]})
    pol = column_policy(raw)
    assert pol["unclassified"] == ["mystery"] and not pol["passed"]


def test_manifest_hashes_match_files(data_stage, raw_dir):
    res = data_stage[0]
    for m in res.manifest:
        assert m["sha256"] == sha256(raw_dir / m["file"])
        assert "ffiec.cfpb.gov" in m["source"]


def test_leakage_scan_finds_post_decision_fields_and_no_feature(data_stage):
    leak = data_stage[0].leakage
    for c in ("denial_reason-1", "interest_rate", "rate_spread", "total_loan_costs"):
        assert c in leak["flagged"]
    assert leak["features_flagged"] == [] and leak["passed"]
    assert leak["flagged_not_declared_leaky"] == []


def test_proxy_scan_requires_justification(data_stage):
    proxy = data_stage[0].proxy
    assert "loan_to_value_ratio" in proxy["flagged"]
    assert set(proxy["flagged"]) <= set(schema.PROXY_JUSTIFIED)
    assert proxy["passed"]


def test_representativeness_shows_historical_gap(data_stage):
    rep = data_stage[0].representativeness
    assert rep["race"]["denial_rate_ratio"] > 1.5      # Black applicants denied far more often in 2019


def test_quality_gate_passes_real_years_and_catches_unit_bug(data_stage):
    cleans = data_stage[1]
    for c in cleans.values():
        assert quality_report(c.X)["passed"]
    X = cleans[2021].X.head(2000).copy()
    X["income"] = X["income"] * 1000
    q = quality_report(X)
    assert not q["passed"] and q["failed"] == ["income"]


def test_record_violations_name_the_field():
    X = pd.DataFrame({f: [np.nan, np.nan] for f in schema.NUMERIC})
    X.loc[0, "loan_to_value_ratio"] = 9000
    X.loc[1, "income"] = 50
    v = record_violations(X)
    assert v[0] == "loan_to_value_ratio" and v[1] == ""


def test_cleaning(data_stage):
    c = data_stage[1][2019]
    assert set(np.unique(c.y)) == {0, 1}
    assert list(c.X.columns) == list(schema.FEATURES)
    assert set(c.audit.columns) <= set(schema.PROTECTED)
    assert set(c.X["debt_to_income_ratio"].dropna().unique()) & set(DTI_BANDS.values())
    assert c.X["income"].dtype.kind == "f"


def test_development_split_is_stratified_and_disjoint(data_stage):
    c = data_stage[1][2019]
    sp = split_development(c)
    ids = [set(s.raw_index) for s in (sp.train, sp.calib, sp.test)]
    assert sum(len(i) for i in ids) == len(c.y) and not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert abs(sp.train.y.mean() - sp.test.y.mean()) < 0.01


def test_data_version_is_stable(data_stage):
    res, cleans = data_stage[0], data_stage[1]
    assert res.data_version == frame_hash(cleans[2019].X)


def test_data_stage_is_logged(data_stage):
    log = data_stage[3]
    events = [e.event for e in log.entries]
    assert events.count("file_registered") == 3 and "leakage_scan" in events and "data_stage_result" in events
    assert log.verify() is None
