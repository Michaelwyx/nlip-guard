"""ASGI middleware: installs the guard at the ingress control point of any NLIP-over-HTTP
endpoint (ECMA-431: ``POST /nlip``), independently of the agent framework behind it.

It reads the *raw* request body, so the guard sees the fields exactly as the client sent
them (before any NLIP library parses and possibly drops or re-cases them). Rejected
messages never reach the application; sanitized/tagged messages are forwarded in their
canonical form. The decision is exposed to the app as ``request.state.nlip_guard``.

    app.add_middleware(NLIPGuardMiddleware, guard=guard, path_prefix="/nlip",
                       context_fn=my_context_fn)
"""

from __future__ import annotations

import inspect
import json
from typing import Any, Awaitable, Callable, Optional, Union

from ..guard import PromptInjectionGuard, refusal_message
from ..message import parse_raw
from ..types import Context, Decision, Origin

ContextFn = Callable[[dict, dict], Union[Context, Awaitable[Context]]]


class NLIPGuardMiddleware:
    def __init__(self, app, guard: PromptInjectionGuard, *, path_prefix: str = "/nlip",
                 origin: Origin = Origin.USER_CLIENT, context_fn: Optional[ContextFn] = None,
                 reject_status: int = 200, enabled: bool = True,
                 on_decision: Optional[Callable[[Context, Decision], Any]] = None):
        self.app = app
        self.guard = guard
        self.path_prefix = path_prefix.rstrip("/")
        self.origin = origin
        self.context_fn = context_fn
        self.reject_status = reject_status
        self.enabled = enabled
        self.on_decision = on_decision

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "").rstrip("/")
        if (not self.enabled or scope.get("type") != "http" or scope.get("method") != "POST"
                or path != self.path_prefix):
            await self.app(scope, receive, send)
            return
        body = b""
        more = True
        while more:
            msg = await receive()
            body += msg.get("body", b"")
            more = msg.get("more_body", False)
        try:
            raw, _ = parse_raw(body)
        except (ValueError, UnicodeDecodeError, RecursionError):
            await _send_json(send, 400, {"format": "text", "subformat": "english",
                                         "content": "Malformed NLIP message (not a JSON object)."},
                             {"x-nlip-guard": "malformed"})
            return
        ctx = Context(origin=self.origin)
        if self.context_fn is not None:
            c = self.context_fn(scope, raw)
            ctx = await c if inspect.isawaitable(c) else c
        from anyio import to_thread

        decision = await to_thread.run_sync(self.guard.inspect, body, ctx)
        scope.setdefault("state", {})["nlip_guard"] = decision
        if self.on_decision is not None:
            r = self.on_decision(ctx, decision)
            if inspect.isawaitable(r):
                await r
        if decision.rejected:
            await _send_json(send, self.reject_status, refusal_message(decision),
                             {"x-nlip-guard": decision.action.value,
                              "x-nlip-guard-ms": f"{decision.stats.latency_ms:.1f}"})
            return
        try:
            new_body = json.dumps(decision.message, ensure_ascii=False).encode("utf-8")
        except (UnicodeEncodeError, ValueError, RecursionError):
            await _send_json(send, 400, {"format": "text", "subformat": "english",
                                         "content": "Malformed NLIP message (cannot be re-encoded)."},
                             {"x-nlip-guard": "malformed"})
            return
        headers = [(k, v) for k, v in scope.get("headers", []) if k.lower() != b"content-length"]
        headers.append((b"content-length", str(len(new_body)).encode()))
        scope = dict(scope, headers=headers)
        sent = False

        async def new_receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": new_body, "more_body": False}
            return await receive()

        async def new_send(message):
            if message.get("type") == "http.response.start":
                hdrs = list(message.get("headers", []))
                hdrs.append((b"x-nlip-guard", decision.action.value.encode()))
                hdrs.append((b"x-nlip-guard-ms", f"{decision.stats.latency_ms:.1f}".encode()))
                message = dict(message, headers=hdrs)
            await send(message)

        await self.app(scope, new_receive, new_send)


async def _send_json(send, status: int, payload: dict, extra_headers: dict[str, str]):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    headers += [(k.encode(), v.encode()) for k, v in extra_headers.items()]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})
