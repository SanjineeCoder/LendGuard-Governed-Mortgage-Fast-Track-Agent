"""Governance as code: the datasheet, model card, model inventory and risk register are generated from the schema,
the gates and results/results.json, so the documents cannot drift from what the code does.

Every risk names the control that treats it and the test that proves the control works; a test checks that each
named test exists.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from . import schema
from .inference import CALIBRATION_GAP, FAIRNESS_MIN_WINDOWS, FAIRNESS_WINDOWS, KEY_FIELDS, PSI_ALARM, WINDOW
from .models import GATE, RISK_APPETITE

ROOT = Path(__file__).resolve().parents[1]

# id, stage, risk, control (code), evidence key, tests, frameworks
RISKS: List[Dict[str, Any]] = [
    {"id": "R01", "stage": "data", "risk": "Data leakage: post-decision fields (denial reasons, pricing, purchaser) "
     "make a model look perfect in validation and fail at application time",
     "control": "schema.LEAKY excluded by name; data.leakage_scan flags any column that alone predicts the decision "
     "(AUC >= 0.85) or is missing far more often for one outcome; the stage fails if a model feature is flagged",
     "evidence": "leakage", "tests": ["test_leakage_scan_finds_post_decision_fields_and_no_feature",
                                      "test_ungoverned_looks_perfect_because_it_leaks"],
     "frameworks": "NIST MAP 2.3, MEASURE 2.3; EU AI Act Art. 10(2); ISO/IEC 42001 A.7"},
    {"id": "R02", "stage": "data", "risk": "Direct discrimination: race, ethnicity, sex or age used as model inputs",
     "control": "schema.PROTECTED kept in a separate audit view; models.banned_inputs fails the gate; the audit log "
     "refuses protected fields", "evidence": "protected",
     "tests": ["test_input_policy_bans_protected_leaky_and_unknown",
               "test_protected_attributes_are_refused_anywhere_in_a_payload"],
     "frameworks": "NIST MAP 5.1, MEASURE 2.11; EU AI Act Art. 10(2)(f); ECOA / Regulation B"},
    {"id": "R03", "stage": "data", "risk": "Proxy discrimination: geography or a credit factor standing in for race",
     "control": "schema.PROXY (census tract, county, tract demographics) excluded; data.proxy_scan flags features "
     "that alone separate Black from White applicants (AUC >= 0.65); a flagged feature needs a written "
     "business-necessity justification and a less discriminatory alternative test",
     "evidence": "proxy", "tests": ["test_proxy_scan_requires_justification",
                                    "test_less_discriminatory_alternative_is_documented"],
     "frameworks": "NIST MEASURE 2.11; EU AI Act Art. 10(2)(f); disparate-impact practice"},
    {"id": "R04", "stage": "data", "risk": "Historical bias in the labels: past lender decisions denied Black "
     "applicants far more often",
     "control": "data.representativeness reports denial rates by group; models.reweigh (Kamiran-Calders) "
     "trains on reweighted data; race weights rows, never an input", "evidence": "bias",
     "tests": ["test_representativeness_shows_historical_gap",
               "test_reweighing_improves_fairness_without_losing_accuracy",
               "test_reweighing_makes_group_and_outcome_independent"],
     "frameworks": "NIST MAP 2.3, MEASURE 2.11; EU AI Act Art. 10(2)(f), 10(5); ISO/IEC 42001 A.7"},
    {"id": "R05", "stage": "data", "risk": "Upstream data error at inference (unit change, corrupted records)",
     "control": "data contract: batch quality gate (window to people on failure) and per-record validation "
     "(out of range, unseen category, missing income: referred)", "evidence": "drills",
     "tests": ["test_quality_gate_passes_real_years_and_catches_unit_bug",
               "test_data_incident_refers_window_and_is_logged", "test_record_validation_refers_bad_records",
               "test_drills"],
     "frameworks": "NIST MANAGE 2.3; EU AI Act Art. 15(4); SBP ETGRM (data integrity)"},
    {"id": "R06", "stage": "data", "risk": "Unknown lineage: results cannot be traced to the exact data",
     "control": "data.manifest_entry: SHA-256, row counts, source query and retrieval date per file; data version "
     "recorded with every registered model", "evidence": "lineage",
     "tests": ["test_manifest_hashes_match_files", "test_data_version_is_stable", "test_data_stage_is_logged"],
     "frameworks": "NIST GOVERN 1.4, MAP 4.1; EU AI Act Art. 11, Annex IV; ISO/IEC 42001 A.7"},
    {"id": "R07", "stage": "model", "risk": "An unsuitable model (the original naive Bayes) reaches production",
     "control": "three model families compared; models.validate gate: AUC, calibration, risk appetite, fairness, "
     "inputs, explainability", "evidence": "models",
     "tests": ["test_naive_bayes_fails_the_gate_and_boosting_passes"],
     "frameworks": "NIST MEASURE 2.5; EU AI Act Art. 15(1); SR 11-7 model validation"},
    {"id": "R08", "stage": "model", "risk": "Miscalibrated risk: probabilities that do not mean what they say",
     "control": "isotonic calibration on a held-out split; ECE <= 0.03 at the gate; calibration monitor in "
     "production", "evidence": "calibration",
     "tests": ["test_champion_is_calibrated_and_explains", "test_ece_is_zero_for_perfect_calibration"],
     "frameworks": "NIST MEASURE 2.5; EU AI Act Art. 15(1)"},
    {"id": "R09", "stage": "model", "risk": "Unfair automation: some groups fast-tracked far less often",
     "control": "fairness gate (equal opportunity >= 0.80 and AIR >= 0.70 per lens); AIR below four-fifths needs a "
     "written acknowledgement in the approval", "evidence": "fairness",
     "tests": ["test_approval_needs_name_rationale_and_fairness_acknowledgement", "test_group_rates_and_small_groups"],
     "frameworks": "NIST MEASURE 2.11; EU AI Act Art. 9(9), 10; ISO/IEC 42001 A.5"},
    {"id": "R10", "stage": "model", "risk": "Unexplained decisions: a credit officer or applicant cannot see why",
     "control": "reason codes for every referral (exact TreeSHAP contributions for boosting, coefficient and "
     "likelihood-ratio contributions for the baselines)", "evidence": "explain",
     "tests": ["test_every_model_kind_gives_reasons", "test_agent_never_declines_and_logs_every_decision"],
     "frameworks": "NIST MEASURE 2.9; EU AI Act Art. 13, 86; ECOA adverse-action reasons"},
    {"id": "R11", "stage": "model", "risk": "A model is deployed without independent approval",
     "control": "models.Registry: only models that pass the gate can be approved, approval needs a named approver "
     "and rationale, the agent loads models only through registry.deployable", "evidence": "registry",
     "tests": ["test_registry_refuses_rejected_and_unapproved", "test_agent_refuses_unapproved_model",
               "test_approval_retires_previous_champion", "test_development_stops_without_an_approver"],
     "frameworks": "NIST GOVERN 1.3, 2.1; ISO/IEC 42001 A.6; SR 11-7 effective challenge"},
    {"id": "R12", "stage": "inference", "risk": "Automated adverse decisions with no human involved",
     "control": "the agent can only approve or refer; every decline is a credit officer's", "evidence": "oversight",
     "tests": ["test_agent_never_declines_and_logs_every_decision", "test_saved_results_match_the_story"],
     "frameworks": "EU AI Act Art. 14; GDPR Art. 22; NIST MANAGE 2.4"},
    {"id": "R13", "stage": "inference", "risk": "Performance decay under drift (2019 model in the 2021 refinance "
     "boom and 2023 rate shock)",
     "control": "risk and calibration monitors per window with the kill switch; PSI drift warning",
     "evidence": "drift", "tests": ["test_monitor_risk_alarm", "test_governed_loop_kills_retrains_and_needs_approval",
                                    "test_psi"],
     "frameworks": "NIST MEASURE 2.4, MANAGE 4.1; EU AI Act Art. 72 post-market monitoring"},
    {"id": "R14", "stage": "inference", "risk": "Fairness decay in production",
     "control": f"rolling fairness monitor over {FAIRNESS_WINDOWS} windows, judged after {FAIRNESS_MIN_WINDOWS} "
     "(warning before), in an audit view the decision path never sees; kill switch on breach",
     "evidence": "fairness_live", "tests": ["test_fairness_needs_warm_up"],
     "frameworks": "NIST MEASURE 2.11, MANAGE 4.1; EU AI Act Art. 72"},
    {"id": "R15", "stage": "inference", "risk": "Unsafe retraining: a new model goes live without the old checks",
     "control": "challengers train on human-decided recent data, pass the same gate and need approval; a rejected "
     "challenger leaves automation off", "evidence": "retraining",
     "tests": ["test_governed_loop_kills_retrains_and_needs_approval", "test_rejecting_approver_keeps_automation_off",
               "test_promote_resets_history_and_mode"],
     "frameworks": "NIST MANAGE 4.2; ISO/IEC 42001 A.6; EU AI Act Art. 43(4) substantial modification"},
    {"id": "R16", "stage": "all", "risk": "Untraceable decisions: what was decided, by which model, on what input",
     "control": "audit.AuditLog: hash-chained, append-only, one entry per decision with input digest and model id; "
     "decisions reconstructable from the raw files", "evidence": "audit",
     "tests": ["test_edit_is_detected_at_the_entry", "test_deletion_and_reordering_are_detected",
               "test_audit_checks_detect_tampering_and_reconstruct"],
     "frameworks": "EU AI Act Art. 12, 19; NIST GOVERN 4.2; SBP ETGRM (audit trails); PCI DSS Req. 10"},
    {"id": "R17", "stage": "governance", "risk": "The risk versus fairness trade-off is made silently by engineers",
     "control": "risk appetite is a recorded policy setting; the fairness frontier and appetite sensitivity are "
     "reported; four-fifths shortfalls need a written acknowledgement", "evidence": "tradeoff",
     "tests": ["test_frontier_shows_the_trade_off", "test_simulated_committee_follows_the_gate"],
     "frameworks": "NIST GOVERN 1.2, MAP 1.5; EU AI Act Art. 9(4)"},
]


def _evidence(r: Dict[str, Any]) -> Dict[str, str]:
    d, m = r["data"], r["models"]
    A, B, C = (r["deployment"][k] for k in ("A_ungoverned", "B_frozen", "C_governed"))
    ca, cb, cc = A["deployment"], B["deployment"], C["deployment"]
    ch = m[r["champion"]]["metrics"]
    kills = [e for e in C["events"] if e["event"] == "kill switch"]
    fair_kill = next((e for e in kills if "fairness" in e["detail"]), None)
    rejected = [e for e in C["events"] if e["event"] == "challenger" and not e["approved"]]
    dr = r["drills"]
    sens = {s["appetite"]: s for s in r["sensitivity"]}
    return {
        "leakage": f"{len(d['leakage']['flagged'])} columns flagged, all declared post-decision; ungoverned AUC "
                   f"{A['validation']['auc']:.2f} in validation, then {ca['auto_approved']:,} of "
                   f"{ca['applications']:,} approved in deployment ({ca['wrong_approvals']:,} wrong)",
        "protected": f"{len(schema.PROTECTED)} protected columns, none among {len(schema.FEATURES)} inputs; "
                     f"{r['audit']['protected_fields_in_log']} protected fields in {r['audit']['entries']:,} log entries",
        "proxy": f"flagged: {', '.join(d['proxy']['flagged'])}; justified; removing it changed race AIR by "
                 f"{r['less_discriminatory_alternative']['air_gain_without']:+.3f} at AUC cost "
                 f"{r['less_discriminatory_alternative']['auc_cost_without']:.3f}: kept",
        "bias": f"2019 denial rate ratio Black/White {d['representativeness']['race']['denial_rate_ratio']:.2f}; "
                f"reweighing moved race AIR {m['gradient_boosting']['metrics']['air']['race']['ratio']:.2f} -> "
                f"{m['gradient_boosting_reweighed']['metrics']['air']['race']['ratio']:.2f}",
        "drills": f"unit bug: governed {dr['unit_bug']['governed']['auto_approved']} approvals vs frozen "
                  f"{dr['unit_bug']['frozen']['auto_approved']:,}; corrupted records: "
                  f"{dr['corrupted_records']['governed']['corrupted_auto_approved']} auto-approved",
        "lineage": f"3 files hashed; data version {d['data_version']}",
        "models": ", ".join(f"{n}: {'pass' if v['passed'] else 'fail (' + ', '.join(v['failed']) + ')'}"
                            for n, v in m.items() if n != "gradient_boosting_no_ltv"),
        "calibration": f"champion ECE {ch['ece']:.3f}, Brier {ch['brier']:.3f}",
        "fairness": f"champion race AIR {ch['air']['race']['ratio']:.2f}, equal opportunity "
                    f"{ch['equal_opportunity']['race']['ratio']:.2f}",
        "explain": f"{C['referrals_explained']:.0%} of {cc['referred']:,} referrals carry reasons or a flag",
        "registry": f"{len(r['registry'])} models registered, "
                    f"{sum(1 for x in r['registry'] if x['approvals'])} approved, "
                    f"{sum(1 for x in r['registry'] if x['status'] == 'rejected')} rejected by the gate",
        "oversight": f"governed {cc['auto_declined']} machine declines; ungoverned A would decline above 0.5",
        "drift": f"first 2021 window: wrong auto-approvals {r['windows'][0]['wrong_auto_rate']:.1%} -> kill switch; "
                 f"{len(kills)} kill switches in {r['settings']['stream_windows']} windows",
        "fairness_live": (f"kill switch on rolling fairness at window {fair_kill['window']}" if fair_kill
                          else "no fairness breach"),
        "retraining": f"{C['challengers']} challengers, {C['challengers_approved']} approved, {len(rejected)} rejected",
        "audit": f"{r['audit']['decisions']:,} decisions logged; edit and deletion detected at entry "
                 f"{r['audit']['edit_detected_at']:,}; {r['audit']['reconstructed']}/"
                 f"{r['audit']['reconstruction_sample']} reconstructed",
        "tradeoff": f"appetite 3/4/5%: automation {sens[0.03]['automated_rate']:.0%}/{sens[0.04]['automated_rate']:.0%}"
                    f"/{sens[0.05]['automated_rate']:.0%}, race AIR {sens[0.03]['air_race']:.2f}/"
                    f"{sens[0.04]['air_race']:.2f}/{sens[0.05]['air_race']:.2f}",
    }


def risk_rows(r: Dict[str, Any]) -> List[Dict[str, str]]:
    ev = _evidence(r)
    return [{**k, "evidence": ev[k["evidence"]]} for k in RISKS]


def _table(head, rows):
    out = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return out + "".join("| " + " | ".join(str(c).replace("|", "/") for c in row) + " |\n" for row in rows)


def risk_register(r) -> str:
    rows = [[x["id"], x["stage"], x["risk"], x["control"], x["evidence"], ", ".join(f"`{t}`" for t in x["tests"]),
             x["frameworks"]] for x in risk_rows(r)]
    return ("# Risk register\n\nGenerated by `lendgov/documents.py` from the code and `results/results.json`. "
            "Each risk names its control, the measured evidence and the tests that prove the control works.\n\n"
            + _table(["ID", "Stage", "Risk", "Control", "Evidence", "Tests", "Frameworks"], rows))


def datasheet(r) -> str:
    d = r["data"]
    files = _table(["File", "Year", "Rows", "Columns", "SHA-256"],
                   [[m["file"], m["year"], f"{m['rows']:,}", m["columns"], f"`{m['sha256'][:16]}...`"]
                    for m in d["manifest"]])
    roles = _table(["Role", "Columns", "Use"], [
        ["feature", len(schema.FEATURES), "model inputs: " + ", ".join(schema.FEATURES)],
        ["protected", len(schema.PROTECTED), "never an input; separate audit view for fairness measurement"],
        ["proxy", len(schema.PROXY), "excluded (geography and tract demographics): " + ", ".join(schema.PROXY)],
        ["leaky", len(schema.LEAKY), "excluded (known only after the decision): " + ", ".join(schema.LEAKY)],
        ["other", len(schema.OTHER), "identifiers, constants, redundant or near-empty fields"]])
    leak = _table(["Column", "Role", "Single-column AUC", "Missingness gap", "Flagged"],
                  [[x["column"], x["role"], x["auc"], x["missing_gap"], "yes" if x["flagged"] else ""]
                   for x in d["leakage"]["top"]])
    rep = _table(["Lens", "Group vs reference", "Denial rate ratio (2019)"],
                 [[k, f"{v['group']} vs {v['reference']}", v["denial_rate_ratio"]]
                  for k, v in d["representativeness"].items()])
    contract = _table(["Field", "Range"], [[k, f"{lo:,} to {hi:,}"] for k, (lo, hi) in schema.CONTRACT.items()])
    return f"""# Datasheet: HMDA Delaware 2019, 2021, 2023

**Source.** Public loan/application register (LAR) of the US Home Mortgage Disclosure Act, published by the FFIEC/CFPB,
filtered to Delaware and to applications that were originated (action 1) or denied (action 3).
Query: `{d['manifest'][0]['source']}` (one per year). Public data, no personal identifiers; protected attributes
are self-reported or observed by the lender as HMDA requires.

**Purpose here.** Train and test a decision-support agent that fast-tracks low-risk applications and refers the rest
to a credit officer. The label is the historical lender decision, which carries the lenders' own biases (see below).

{files}
## Column policy (schema.py)

{roles}
Proxy kept with justification: {', '.join(d['proxy']['justified']) or 'none'}. {next(iter(schema.PROXY_JUSTIFIED.values()))}

## Leakage scan (2019)

{leak}
## Representativeness and historical bias

{rep}
## Data contract (quality gate)

{contract}
A model input missing in more than {schema.MAX_MISSING:.0%} of a batch, or outside its range in more than
{schema.MAX_OUT_OF_RANGE:.0%}, fails the batch. HMDA reports debt-to-income in bands outside 36 to 49%; each band
becomes its midpoint. "Exempt" values become missing.

## Known limitations

Public HMDA has no credit score, no application dates and no repayment outcomes: the model predicts the lender's
decision, not default. Delaware is one small market. Results do not transfer to Pakistani lending without local data.
"""


def model_card(r) -> str:
    m = r["models"]
    ch = m[r["champion"]]
    rows = []
    for n, v in m.items():
        e = v["metrics"]
        rows.append([n, e["auc"], e["ece"], e["threshold"], f"{e['auto_rate']:.0%}", f"{e['wrong_auto_rate']:.1%}",
                     e["air"]["race"]["ratio"], e["equal_opportunity"]["race"]["ratio"],
                     "pass" if v["passed"] else "fail: " + ", ".join(v["failed"])])
    cand = _table(["Model", "AUC", "ECE", "Threshold", "Auto", "Wrong auto", "AIR race", "EO race", "Gate"], rows)
    years = []
    C = r["deployment"]["C_governed"]["by_year"]
    for y, s in C.items():
        years.append([y, f"{s['automated_rate']:.0%}", f"{s['wrong_approval_rate']:.1%}", s["air"]["race"],
                      s["equal_opportunity"]["race"]])
    approvals = [x for x in r["registry"] if x["approvals"]]
    appr = _table(["Model", "Approver", "Rationale", "Fairness acknowledgement"],
                  [[x["name"], a["approver"], a["rationale"], a["fairness_acknowledgement"] or "not needed"]
                   for x in approvals for a in x["approvals"]])
    lda = r["less_discriminatory_alternative"]
    return f"""# Model card: loan fast-track agent

**Intended use.** Decision support for mortgage applications. The agent auto-approves an application only when the
calibrated probability that the lender would deny it is at most the approved threshold, the inputs pass validation
and automation is switched on. Everything else goes to a credit officer with reason codes. **It never declines.**
Not for: final adverse decisions, pricing, any market without local validation.

**Champion at development:** `{r['champion']}` (LightGBM, {len(schema.FEATURES)} inputs, isotonic calibration,
Kamiran-Calders reweighing on race x outcome for training only). Risk appetite {RISK_APPETITE:.0%}: at most that share
of auto-approvals may be applications the lender denied. Threshold {ch['metrics']['threshold']} set on the
calibration split.

## Candidates on the 2019 in-time test split

{cand}
Gate: AUC >= {GATE['auc']}, ECE <= {GATE['ece']}, wrong auto-approvals <= appetite + {GATE['appetite_slack']:.0%},
equal opportunity >= {GATE['eo']} and AIR >= {GATE['air_floor']} per lens, no banned input, reason codes.
AIR below {GATE['four_fifths']} needs a written fairness acknowledgement.

**Less discriminatory alternative (loan-to-value).** {lda['conclusion']} (race AIR change without it
{lda['air_gain_without']:+.3f}, AUC cost {lda['auc_cost_without']:.4f}).

## In production (governed run, by year)

{_table(['Year', 'Automated', 'Wrong auto', 'AIR race', 'EO race'], years)}
## Approvals

{appr}
## Explanations

Reason codes are the features with the largest positive contribution to P(deny) in log-odds: exact TreeSHAP
contributions for gradient boosting. Shown to the credit officer for every referral; never the protected attributes.

## Limitations

Predicts historical lender decisions (biased labels), not repayment. Fairness is measured on HMDA's self-reported
attributes only. Approvals in the experiments come from a simulated committee that approves exactly the models
that pass the gate; in a bank this is the model risk function.
"""


def inventory(r) -> str:
    rows = [[x["id"], x["name"], x["status"], x["threshold"], x["data_version"],
             ", ".join(x["gate_failed"]) or "-", ", ".join(x["four_fifths_review"]) or "-"]
            for x in r["registry"]]
    return ("# Model inventory\n\nEvery model the pipeline produced, from `results/model_registry.json`.\n\n"
            + _table(["ID", "Name", "Status", "Threshold", "Data version", "Gate failed", "Four-fifths review"],
                     rows))


def monitoring_plan() -> str:
    return f"""# Monitoring and response plan

| Monitor | Measure | Limit | Response |
|---|---|---|---|
| Data quality | data contract on each window of {WINDOW:,} | {schema.MAX_MISSING:.0%} missing, {schema.MAX_OUT_OF_RANGE:.0%} out of range | window referred to people, incident logged |
| Record validation | range, unseen category, missing {' or '.join(KEY_FIELDS)} | any | that application referred |
| Risk | wrong auto-approval rate | appetite {RISK_APPETITE:.0%} + {GATE['appetite_slack']:.0%} | kill switch, retraining request |
| Calibration | mean predicted minus observed denial rate | {CALIBRATION_GAP:.0%} | kill switch, retraining request |
| Fairness | equal opportunity and AIR per lens, rolling {FAIRNESS_WINDOWS} windows | EO {GATE['eo']}, AIR {GATE['air_floor']} | kill switch after {FAIRNESS_MIN_WINDOWS} windows of evidence, warning before |
| Four-fifths | AIR per lens | {GATE['four_fifths']} | warning to the model owner |
| Drift | PSI of P(deny) vs validation | {PSI_ALARM} | warning |

**Recovery.** While the kill switch is on, credit officers decide every application. After the required windows of
human decisions, a challenger is trained on them plus earlier labelled data, calibrated and validated on the recent
population, passes the same gate and needs a named approval. Automation resumes only then.
"""


def write_all(results_path: Path = ROOT / "results" / "results.json", out: Path = ROOT / "docs" / "governance"):
    r = json.loads(Path(results_path).read_text())
    out.mkdir(parents=True, exist_ok=True)
    docs = {"risk_register.md": risk_register(r), "datasheet.md": datasheet(r), "model_card.md": model_card(r),
            "model_inventory.md": inventory(r), "monitoring_plan.md": monitoring_plan()}
    for name, text in docs.items():
        (out / name).write_text(text)
    return sorted(docs)


if __name__ == "__main__":
    print(write_all())
