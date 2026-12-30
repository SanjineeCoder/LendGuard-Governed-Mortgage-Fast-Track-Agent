"""Run the governed pipeline and print what happens at each stage: training, testing and deployment.

    python3 show_training.py
"""
from pathlib import Path

from lendgov.evaluation import build_stream, develop, run_governed
from lendgov.schema import FEATURES

print("1. DATA STAGE: loading and checking the HMDA files ...")
dev = develop(Path("data_raw"))           # data stage, then model stage, then approval
d = dev.data
for m in d.manifest:
    print(f"   {m['file']}: {m['rows']:,} rows, SHA-256 {m['sha256'][:16]}...")
print("   leakage columns found:", ", ".join(d.leakage["flagged"]))
print("   possible proxy for race:", ", ".join(d.proxy["flagged"]), "(kept with written justification)")
print(f"   inputs allowed: {len(FEATURES)}    data gate passed: {d.passed}")

sp = dev.splits
print(f"\n2. MODEL STAGE: 2019 split into train {len(sp.train.y):,} / calibrate {len(sp.calib.y):,} / "
      f"test {len(sp.test.y):,}")
print(f"   {'model':30}{'AUC':>7}{'ECE':>7}{'auto':>7}{'wrong':>7}{'AIR':>6}{'EO':>6}   gate (on the test split)")
for name, v in dev.results.items():
    m = v["metrics"]
    gate = "PASS" if v["passed"] else "FAIL: " + ", ".join(v["failed"])
    if v["passed"] and v["four_fifths_review"]:
        gate += " (needs fairness acknowledgement)"
    print(f"   {name:30}{m['auc']:7.3f}{m['ece']:7.3f}{m['auto_rate']:7.0%}{m['wrong_auto_rate']:7.1%}"
          f"{m['air']['race']['ratio']:6.2f}{m['equal_opportunity']['race']['ratio']:6.2f}   {gate}")
print("   less discriminatory alternative:", dev.lda["conclusion"])
print("   approved champion:", dev.champion)

print("\n3. INFERENCE STAGE: 96,000 applications (2021, then 2023) in windows of 2,000 ...")
stream = build_stream(dev.cleans, dev.raws)
run = run_governed(dev, stream)
events = {}
for e in run.events:
    events.setdefault(e["window"], []).append(e)
print(f"   {'win':>3} {'year':>4}  {'mode':<11}{'auto':>6}{'wrong':>7}{'EO race':>9}   alarms")
for w in run.windows:
    wrong = "    -" if w["wrong_auto_rate"] is None else f"{w['wrong_auto_rate']:5.1%}"
    eo = w["equal_opportunity"].get("race")
    eo = "    -" if eo is None else f"{eo:5.2f}"
    mode = "automation" if w["mode"] == "normal" else "human only"
    print(f"   {w['window']:>3} {w['year']:>4}  {mode:<11}{w['auto_rate']:6.0%}  {wrong}    {eo}   "
          f"{', '.join(w['alarms'])}")
    for e in events.get(w["window"], []):
        extra = ""
        if e["event"] == "challenger":
            extra = (f"AUC {e['auc']}, race AIR {e['air_race']}, EO {e['eo_race']} -> "
                     + ("APPROVED" if e["approved"] else "REJECTED: " + ", ".join(e["gate_failed"])))
        print(f"          >> {e['event'].upper()}: {e['detail']} {extra}")

dep = run.rows
total = sum(len(r["y"]) for r in dep)
approved = sum(int((r["decision"] == "approve").sum()) for r in dep)
wrong = sum(int(((r["decision"] == "approve") & (r["y"] == 1)).sum()) for r in dep)
print(f"\n   {total:,} applications: {approved:,} auto-approved, {wrong:,} of them the lender denied "
      f"({wrong / approved:.1%}), 0 declined by the machine, {len(dev.log):,} audit-log entries, "
      f"chain intact: {dev.log.verify() is None}")
