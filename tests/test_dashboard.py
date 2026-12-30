import gzip
import json
from pathlib import Path

import pytest

from lendgov.audit import Entry, verify_entries
from lendgov.dashboard import SEGMENT, build_data, render

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built():
    r, log = ROOT / "results" / "results.json", ROOT / "results" / "audit_log.jsonl.gz"
    if not (r.exists() and log.exists()):
        pytest.skip("run `make evaluate` first")
    with gzip.open(log, "rt", encoding="ascii") as fh:
        return build_data(json.loads(r.read_text()), fh)


def test_segment_is_the_verifiable_start_of_the_log(built):
    seg = [Entry(**e) for e in built["segment"]]
    assert len(seg) == SEGMENT and verify_entries(seg) is None


def test_page_embeds_data_safely(built):
    html = render(built)
    assert "__DATA__" not in html and html.count('id="payload"') == 1
    assert "</script" not in html.split('id="payload"')[1].split("</script>")[0]


def test_dashboard_numbers_come_from_results(built):
    assert built["dep"]["C"]["auto_declined"] == 0
    assert len(built["windows"]) == 48 and len(built["risks"]) == 17
