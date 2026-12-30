from lendgov.audit import AuditLog
from lendgov.verify import main


def _log(tmp_path):
    log = AuditLog()
    for i in range(4):
        log.append("inference", "decision", {"application": f"a{i}"})
    p = tmp_path / "audit_log.jsonl"
    log.save(p)
    (tmp_path / "audit_log_head.txt").write_text(log.head + "\n")
    return p


def test_verify_accepts_intact_log(tmp_path, capsys):
    assert main(str(_log(tmp_path))) == 0
    assert "chain intact, head matches" in capsys.readouterr().out


def test_verify_rejects_edits_and_truncation(tmp_path):
    p = _log(tmp_path)
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n")           # cut the last entry: chain still valid, head differs
    assert main(str(p)) == 1
    p.write_text("\n".join([lines[0], lines[1].replace("a1", "a9")] + lines[2:]) + "\n")
    assert main(str(p)) == 1
