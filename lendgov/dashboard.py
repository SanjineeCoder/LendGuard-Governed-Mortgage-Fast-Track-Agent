"""Build the dashboard (one self-contained HTML page) from results/results.json and the start of the audit log.

    python -m lendgov.dashboard      writes results/dashboard.html and docs/index.html (GitHub Pages)
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict

from . import schema
from .documents import risk_rows
from .models import RISK_APPETITE

ROOT = Path(__file__).resolve().parents[1]
SEGMENT = 300


def build_data(results: Dict[str, Any], log_lines) -> Dict[str, Any]:
    r = results
    seg = [json.loads(line) for _, line in zip(range(SEGMENT), log_lines)]
    head = (ROOT / "results" / "audit_log_head.txt")
    dep = r["deployment"]
    return {
        "dep": {"A": dep["A_ungoverned"]["deployment"], "B": dep["B_frozen"]["deployment"],
                "C": dep["C_governed"]["deployment"]},
        "A": {"validation": dep["A_ungoverned"]["validation"]},
        "C": {k: v for k, v in dep["C_governed"].items() if k not in ("deployment", "by_year")},
        "data": r["data"], "models": r["models"], "champion": r["champion"],
        "lda": r["less_discriminatory_alternative"], "windows": r["windows"], "drills": r["drills"],
        "frontier": r["frontier_2021"], "sens": r["sensitivity"], "audit": r["audit"],
        "appetite": RISK_APPETITE, "nfeat": len(schema.FEATURES),
        "roles": [["feature", len(schema.FEATURES), "model inputs (application-time facts)"],
                  ["protected", len(schema.PROTECTED), "never an input; fairness audit view only"],
                  ["proxy", len(schema.PROXY), "excluded: geography and tract demographics"],
                  ["leaky", len(schema.LEAKY), "excluded: known only after the decision"],
                  ["other", len(schema.OTHER), "identifiers, constants, redundant fields"]],
        "segment": seg, "head": head.read_text().strip() if head.exists() else "",
        "risks": risk_rows(r),
    }


def render(data: Dict[str, Any]) -> str:
    tpl = (Path(__file__).with_name("dashboard_template.html")).read_text()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return tpl.replace("__DATA__", blob)


def main(results=ROOT / "results" / "results.json", log=ROOT / "results" / "audit_log.jsonl.gz"):
    r = json.loads(Path(results).read_text())
    with gzip.open(log, "rt", encoding="ascii") as fh:
        html = render(build_data(r, fh))
    for p in (ROOT / "results" / "dashboard.html", ROOT / "docs" / "index.html"):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html)
    (ROOT / "docs" / ".nojekyll").write_text("")
    return len(html)


if __name__ == "__main__":
    print(main())
