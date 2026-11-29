"""Client-side adapter for agent-to-agent calls (Type-2 Security Extension).

When an agent calls another agent over NLIP, the *response* is an incoming NLIP message:
the guard must inspect it before the agent processes it. ``GuardedNLIPClient`` posts a
message to a remote NLIP endpoint and passes the reply through the guard with
``origin=agent``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Optional

from ..guard import PromptInjectionGuard
from ..types import Context, Decision, Origin


@dataclass
class GuardedReply:
    message: Optional[dict[str, Any]]      # what the agent may process (None if rejected)
    decision: Optional[Decision]           # None when no guard is installed
    raw: Optional[dict[str, Any]]          # what the peer actually sent
    http_status: int
    seconds: float


class GuardedNLIPClient:
    def __init__(self, url: str, guard: Optional[PromptInjectionGuard] = None, *, peer: Optional[str] = None,
                 timeout: float = 30.0, principal: Optional[str] = None):
        self.url = url
        self.guard = guard
        self.peer = peer or url
        self.timeout = timeout
        self.principal = principal

    def send(self, message: dict[str, Any], *, conversation: Optional[str] = None) -> GuardedReply:
        import httpx

        t0 = time.perf_counter()
        r = httpx.post(self.url, json=message, timeout=self.timeout)
        body = r.content
        try:
            raw = json.loads(body)
        except ValueError:
            raw = None
        decision = None
        out = raw
        if self.guard is not None:
            ctx = Context(origin=Origin.AGENT, peer=self.peer, principal=self.principal,
                          conversation=conversation, location="ingress")
            decision = self.guard.inspect(body, ctx)
            out = None if decision.rejected else decision.message
        return GuardedReply(out, decision, raw, r.status_code, time.perf_counter() - t0)
