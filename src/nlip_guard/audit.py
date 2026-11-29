"""Append-only JSONL audit log (ECMA-434 7.2.4, Observability & Audit: Agent Behaviours).

Every decision is written with: time, control point, origin, principal, conversation,
action, risk, findings (paths, scores, rule ids, short excerpts) and cost. Token contents
are never written (they may be credentials, ECMA-430 6.2.2). Each line carries the SHA-256
of the previous line, so truncation or editing of the log is detectable (hash chain).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .types import Context, Decision


class AuditLog:
    def __init__(self, path: Optional[str | Path], excerpt_chars: int = 160, enabled: bool = True):
        self.enabled = enabled and bool(path)
        self.path = Path(path) if path else None
        self.excerpt_chars = excerpt_chars
        self._lock = threading.Lock()
        self._prev = "0" * 64
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size > 0:
                with self.path.open("rb") as f:
                    try:
                        f.seek(-4096, os.SEEK_END)
                    except OSError:
                        f.seek(0)
                    last = f.read().splitlines()[-1]
                    self._prev = hashlib.sha256(last).hexdigest()

    def write(self, ctx: Context, decision: Decision, extra: Optional[dict[str, Any]] = None) -> None:
        if not self.enabled:
            return
        findings = []
        for f in decision.findings:
            d = f.to_dict()
            d["excerpt"] = (d.get("excerpt") or "")[: self.excerpt_chars]
            findings.append(d)
        rec = {
            "ts": round(time.time(), 3),
            "control_point": ctx.location,
            "origin": ctx.origin.value,
            "principal": ctx.principal,
            "conversation": (hashlib.sha256(ctx.conversation.encode()).hexdigest()[:16]
                             if ctx.conversation else None),   # token contents are never logged
            "peer": ctx.peer,
            "action": decision.action.value,
            "risk": round(decision.risk, 4),
            "reason": decision.reason,
            "dropped": decision.dropped,
            "masked": decision.masked,
            "findings": findings,
            "stats": decision.stats.to_dict(),
        }
        if extra:
            rec["extra"] = extra
        with self._lock:
            rec["prev"] = self._prev
            line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            self._prev = hashlib.sha256(line.encode("utf-8")).hexdigest()


def verify_chain(path: str | Path) -> tuple[bool, int]:
    """Check the hash chain of an audit log; returns (ok, number of lines checked)."""
    prev = None
    n = 0
    with open(path, "rb") as fh:
        for raw in fh:
            raw = raw.rstrip(b"\n")
            if not raw:
                continue
            rec = json.loads(raw)
            if prev is not None and rec.get("prev") != prev:
                return False, n
            prev = hashlib.sha256(raw).hexdigest()
            n += 1
    return True, n
