import json
import re
from pathlib import Path

import pytest

from lendgov.documents import RISKS, risk_rows, write_all

ROOT = Path(__file__).resolve().parents[1]


def test_every_named_test_exists():
    src = "".join(p.read_text() for p in (ROOT / "tests").glob("test_*.py"))
    defined = set(re.findall(r"^def (test_\w+)", src, re.M))
    for r in RISKS:
        for t in r["tests"]:
            assert t in defined, f"{r['id']} names a test that does not exist: {t}"


def test_register_covers_every_stage():
    assert {r["stage"] for r in RISKS} >= {"data", "model", "inference"}
    assert len({r["id"] for r in RISKS}) == len(RISKS)


def test_documents_build_from_results(tmp_path):
    p = ROOT / "results" / "results.json"
    if not p.exists():
        pytest.skip("run `make evaluate` first")
    names = write_all(p, tmp_path)
    assert names == ["datasheet.md", "model_card.md", "model_inventory.md", "monitoring_plan.md", "risk_register.md"]
    for r in risk_rows(json.loads(p.read_text())):
        assert r["evidence"]
    assert "never declines" in (tmp_path / "model_card.md").read_text()
