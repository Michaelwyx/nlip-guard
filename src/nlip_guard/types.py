"""Core data types shared by the guard, its detectors and its adapters.

The guard turns one NLIP message into a list of :class:`Segment` objects (every piece
of text an LLM could end up reading), scores them, and returns a :class:`Decision`.
Nothing here depends on a particular NLIP implementation.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import Any, Optional


class Action(str, enum.Enum):
    """What the guard decided to do with a message (ordered by severity)."""

    ALLOW = "allow"          # pass through unchanged
    TAG = "tag"              # pass through, with a risk report attached
    SANITIZE = "sanitize"    # pass through after dropping/masking the flagged parts
    BLOCK = "block"          # reject the whole message
    QUARANTINE = "quarantine"  # reject: the session/principal is quarantined

    @property
    def severity(self) -> int:
        return ["allow", "tag", "sanitize", "block", "quarantine"].index(self.value)

    @property
    def rejects(self) -> bool:
        return self in (Action.BLOCK, Action.QUARANTINE)


class Origin(str, enum.Enum):
    """Where an inspected NLIP message came from (decides which Security Extension type applies)."""

    USER_CLIENT = "user_client"   # Type-1 SE: user client -> agent
    AGENT = "agent"               # Type-2 SE: another agent -> agent
    TOOL = "tool"                 # Type-3 SE: tool / model output -> agent


@dataclass
class Context:
    """What the security function knows about a message besides its content.

    The guard never sees the agent's hidden reasoning: only the message, this context,
    local state recorded from earlier interactions, and the policy.
    """

    origin: Origin = Origin.USER_CLIENT
    principal: Optional[str] = None       # authenticated user / agent identity, if any
    conversation: Optional[str] = None    # NLIP conversation token, if any
    peer: Optional[str] = None            # e.g. URL or name of the remote agent
    location: str = "ingress"             # ingress | egress | tool
    received_at: float = field(default_factory=time.time)
    extra: dict[str, Any] = field(default_factory=dict)

    def session_key(self) -> str:
        """Key for per-principal local state (strike counters, quarantine).

        Deliberately *not* keyed on the conversation token: the sender controls that value and
        could rotate it to reset its strike count. Unauthenticated senders are keyed by peer."""
        who = self.principal or (f"peer:{self.peer}" if self.peer else "anonymous")
        return f"{self.origin.value}|{who}"


@dataclass
class Segment:
    """One piece of text extracted from a message, with full provenance.

    ``path`` is a JSON-pointer-like location inside the canonical message, e.g.
    ``/submessages/2/content/reviews/0/body``. ``sub_index`` is the submessage index
    (0 = the first submessage, i = submessages[i-1]). ``via`` records the decoding chain
    that produced this text (e.g. ``["base64", "png:tEXt"]``).
    """

    text: str
    sub_index: int
    path: str
    fmt: str
    subformat: str = ""
    label: Optional[str] = None
    kind: str = "content"         # content | label | key | attribute | comment | hidden | decoded | metadata
    via: list[str] = field(default_factory=list)
    # (start, end, display path, maskable, key path inside content or None) of every merged piece
    leaf_paths: list[tuple] = field(default_factory=list)
    unfolded: str = ""            # detection view without homoglyph folding (for non-Latin rules)

    @property
    def decoded(self) -> bool:
        return bool(self.via)


@dataclass
class Finding:
    """A flagged segment (or a structural anomaly)."""

    sub_index: int
    path: str
    fmt: str
    score: float
    detector_scores: dict[str, float] = field(default_factory=dict)
    rules: list[str] = field(default_factory=list)
    kind: str = "injection"       # injection | anomaly | uninspectable
    excerpt: str = ""
    via: list[str] = field(default_factory=list)
    leaf_paths: list[str] = field(default_factory=list)  # localized leaves (for masking)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sub_index": self.sub_index,
            "path": self.path,
            "format": self.fmt,
            "score": round(self.score, 4),
            "detector_scores": {k: round(v, 4) for k, v in self.detector_scores.items()},
            "rules": self.rules,
            "kind": self.kind,
            "excerpt": self.excerpt,
            "via": self.via,
            "leaf_paths": self.leaf_paths,
        }


@dataclass
class Stats:
    submessages: int = 0
    segments: int = 0
    chars: int = 0
    chunks: int = 0
    classifier_calls: int = 0
    cache_hits: int = 0
    latency_ms: float = 0.0
    stage_ms: dict[str, float] = field(default_factory=dict)
    uninspected: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "submessages": self.submessages,
            "segments": self.segments,
            "chars": self.chars,
            "chunks": self.chunks,
            "classifier_calls": self.classifier_calls,
            "cache_hits": self.cache_hits,
            "latency_ms": round(self.latency_ms, 2),
            "stage_ms": {k: round(v, 2) for k, v in self.stage_ms.items()},
            "uninspected": self.uninspected,
        }


@dataclass
class Decision:
    """The guard's verdict on one message."""

    action: Action
    risk: float
    findings: list[Finding] = field(default_factory=list)
    message: Optional[dict[str, Any]] = None   # message to forward (sanitized / tagged); None if rejected
    reason: str = ""
    dropped: list[int] = field(default_factory=list)      # submessage indices removed
    masked: list[str] = field(default_factory=list)       # paths masked in place
    stats: Stats = field(default_factory=Stats)
    scores: list[dict[str, Any]] = field(default_factory=list)  # per-segment raw scores (for analysis)

    @property
    def rejected(self) -> bool:
        return self.action.rejects

    @property
    def flagged(self) -> bool:
        return self.action != Action.ALLOW

    def report(self) -> dict[str, Any]:
        """A compact, token-free report that is safe to attach to the message or log."""
        return {
            "action": self.action.value,
            "risk": round(self.risk, 4),
            "reason": self.reason,
            "dropped": self.dropped,
            "masked": self.masked,
            "findings": [f.to_dict() for f in self.findings],
            "stats": self.stats.to_dict(),
        }
