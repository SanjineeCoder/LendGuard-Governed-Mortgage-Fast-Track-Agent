"""Verify the full audit log offline:  python -m lendgov.verify [results/audit_log.jsonl.gz]

Re-computes every digest and link, compares the last digest with the separately kept head, and counts entries by
stage and event. Exit code 1 if anything fails."""
from __future__ import annotations

import gzip
import sys
from collections import Counter
from pathlib import Path

from .audit import AuditLog, TamperedLog

ROOT = Path(__file__).resolve().parents[1]


def main(path: str = str(ROOT / "results" / "audit_log.jsonl.gz")) -> int:
    p = Path(path)
    text = gzip.open(p, "rt", encoding="ascii").read() if p.suffix == ".gz" else p.read_text()
    try:
        log = AuditLog.from_jsonl(text)
    except TamperedLog as e:
        print(f"BROKEN: {e}")
        return 1
    head_file = p.parent / "audit_log_head.txt"
    head_ok = (not head_file.exists()) or head_file.read_text().strip() == log.head
    counts = Counter((e.stage, e.event) for e in log.entries)
    print(f"{len(log):,} entries, chain intact, head {'matches' if head_ok else 'DOES NOT MATCH'} {head_file.name}")
    for (stage, event), n in sorted(counts.items()):
        print(f"  {stage:<11} {event:<32} {n:>7,}")
    return 0 if head_ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
