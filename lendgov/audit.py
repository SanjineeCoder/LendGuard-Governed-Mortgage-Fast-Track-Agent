"""An append-only, hash-chained audit log shared by every pipeline stage (data, model, inference).

Each entry holds the SHA-256 digest of the previous entry, and its own digest covers that link and its contents, so
editing, deleting or reordering any entry breaks the chain at that point. Tamper-evident, not tamper-proof: a rewrite
of the whole file, or cutting entries off the end, needs an external copy of the latest digest (`head`) to detect.

Separation rule: no entry may carry a protected attribute (race, ethnicity, sex, age). Fairness is measured in a
separate audit view (data.py), so decisions and their records never touch protected data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .schema import PROTECTED

GENESIS = "0" * 64
STAGES = ("data", "model", "inference", "governance")


class TamperedLog(ValueError):
    pass


class ProtectedAttributeInLog(ValueError):
    pass


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def _digest(body: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(body).encode("ascii")).hexdigest()


def _check(payload: Any, where: str = "payload") -> None:
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k) in PROTECTED:
                raise ProtectedAttributeInLog(f"{where}.{k}: protected attributes never enter the decision log")
            _check(v, f"{where}.{k}")
    elif isinstance(payload, (list, tuple)):
        for i, v in enumerate(payload):
            _check(v, f"{where}[{i}]")


@dataclass(frozen=True)
class Entry:
    seq: int
    time: str
    stage: str
    event: str
    payload: str           # canonical JSON
    prev: str
    digest: str

    @property
    def data(self) -> Dict[str, Any]:
        return json.loads(self.payload)

    def body(self) -> Dict[str, Any]:
        return {"seq": self.seq, "time": self.time, "stage": self.stage, "event": self.event,
                "payload": self.payload, "prev": self.prev}

    def as_dict(self) -> Dict[str, Any]:
        return {**self.body(), "digest": self.digest}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class AuditLog:
    def __init__(self, clock: Callable[[], str] = _now):
        self._clock = clock
        self._entries: List[Entry] = []

    @property
    def entries(self) -> Tuple[Entry, ...]:
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def head(self) -> str:
        return self._entries[-1].digest if self._entries else GENESIS

    def append(self, stage: str, event: str, payload: Dict[str, Any]) -> Entry:
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        _check(payload)
        body = {"seq": len(self._entries), "time": self._clock(), "stage": stage, "event": event,
                "payload": _canonical(payload), "prev": self.head}
        e = Entry(**body, digest=_digest(body))
        self._entries.append(e)
        return e

    def verify(self) -> Optional[int]:
        return verify_entries(self._entries)

    def select(self, stage: Optional[str] = None, event: Optional[str] = None) -> List[Entry]:
        return [e for e in self._entries if (stage is None or e.stage == stage) and (event is None or e.event == event)]

    def to_jsonl(self) -> str:
        return "".join(_canonical(e.as_dict()) + "\n" for e in self._entries)

    def save(self, path) -> None:
        with open(path, "w", encoding="ascii") as fh:
            fh.write(self.to_jsonl())

    @classmethod
    def from_jsonl(cls, text: str) -> "AuditLog":
        entries = [Entry(**json.loads(line)) for line in text.splitlines() if line.strip()]
        bad = verify_entries(entries)
        if bad is not None:
            raise TamperedLog(f"the chain breaks at entry {bad}")
        log = cls()
        log._entries = entries
        return log


def verify_entries(entries: Iterable[Entry]) -> Optional[int]:
    prev = GENESIS
    for i, e in enumerate(entries):
        if e.seq != i or e.prev != prev or _digest(e.body()) != e.digest:
            return i
        prev = e.digest
    return None
