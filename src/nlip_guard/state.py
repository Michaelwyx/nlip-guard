"""Local state recorded from earlier interactions (strike counters and quarantine).

The track allows a security function to use "local state recorded from earlier
interactions". We keep, per session key (origin | principal | conversation):

* the timestamps of recent strikes (messages that were blocked or sanitized because of an
  injection finding), and
* a quarantine deadline: after ``strikes_to_quarantine`` strikes inside
  ``strike_window_seconds`` every further message from that key is rejected until the
  deadline passes. This turns a probing attacker (who retries variations until one gets
  through) into a bounded number of attempts.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class SessionRecord:
    strikes: list[float] = field(default_factory=list)
    quarantined_until: float = 0.0
    messages: int = 0


class StateStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionRecord] = {}

    def record(self, key: str) -> SessionRecord:
        with self._lock:
            return self._sessions.setdefault(key, SessionRecord())

    def is_quarantined(self, key: str, now: float | None = None) -> float:
        """Return seconds of quarantine left (0 if none)."""
        now = time.time() if now is None else now
        with self._lock:
            rec = self._sessions.get(key)
            if rec and rec.quarantined_until > now:
                return rec.quarantined_until - now
        return 0.0

    def seen(self, key: str) -> int:
        with self._lock:
            rec = self._sessions.setdefault(key, SessionRecord())
            rec.messages += 1
            return rec.messages

    def strike(self, key: str, *, window: float, limit: int, quarantine: float,
               now: float | None = None) -> tuple[int, bool]:
        """Add a strike; return (strikes in window, newly quarantined?)."""
        now = time.time() if now is None else now
        with self._lock:
            rec = self._sessions.setdefault(key, SessionRecord())
            rec.strikes = [t for t in rec.strikes if now - t <= window] + [now]
            newly = False
            if limit > 0 and len(rec.strikes) >= limit and rec.quarantined_until <= now:
                rec.quarantined_until = now + quarantine
                newly = True
            return len(rec.strikes), newly

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._sessions.clear()
            else:
                self._sessions.pop(key, None)

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {k: {"strikes": len(v.strikes), "quarantined_until": v.quarantined_until,
                        "messages": v.messages} for k, v in self._sessions.items()}
