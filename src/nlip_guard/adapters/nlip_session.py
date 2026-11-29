"""Adapter for the reference ``nlip_server`` package: wrap an NLIP_Application so every
session runs the guard before ``execute``. Use this when you cannot add ASGI middleware.

    from nlip_server.server import setup_server
    app = setup_server(GuardedApplication(MyApplication(), guard))

Note: ``nlip_server`` parses the request into ``nlip_sdk.NLIP_Message`` before sessions see
it (lower-case fields only, unknown fields dropped), so this adapter inspects the parsed
message. The ASGI middleware inspects the raw body and is preferred.
"""

from __future__ import annotations

import inspect
from typing import Callable, Optional

from ..guard import PromptInjectionGuard, refusal_message
from ..types import Context, Origin


async def _maybe(x):
    return await x if inspect.isawaitable(x) else x


def _bases():
    from nlip_server.server import NLIP_Application, NLIP_Session

    return NLIP_Application, NLIP_Session


def GuardedApplication(inner, guard: PromptInjectionGuard, *, origin: Origin = Origin.USER_CLIENT,
                       context_fn: Optional[Callable[[dict], Context]] = None):
    NLIP_Application, NLIP_Session = _bases()
    from nlip_sdk.nlip import NLIP_Message

    class _GuardedSession(NLIP_Session):
        def __init__(self, inner_session):
            self.inner = inner_session

        async def start(self):
            await _maybe(self.inner.start())

        async def stop(self):
            await _maybe(self.inner.stop())

        def get_correlator(self):
            return self.inner.get_correlator()

        async def execute(self, msg):
            from anyio import to_thread

            raw = msg.model_dump(mode="json", exclude_none=True)
            ctx = context_fn(raw) if context_fn else Context(origin=origin)
            decision = await to_thread.run_sync(guard.inspect, raw, ctx)
            self.last_decision = decision
            if decision.rejected:
                return NLIP_Message.model_validate(refusal_message(decision))
            return await _maybe(self.inner.execute(NLIP_Message.model_validate(decision.message)))

    class _GuardedApp(NLIP_Application):
        async def startup(self):
            await _maybe(inner.startup())

        async def shutdown(self):
            await _maybe(inner.shutdown())

        def create_session(self):
            return _GuardedSession(inner.create_session())

    return _GuardedApp()
