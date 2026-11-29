"""ShopAgent NLIP endpoint (ECMA-431 HTTP binding: ``POST /nlip/``).

Control points:

* **Ingress, user client -> agent (Type-1 SE):** ``NLIPGuardMiddleware`` inspects the raw
  request body before the NLIP application sees it.
* **Ingress, merchant agent -> agent (Type-2 SE):** every reply from a merchant agent goes
  through ``GuardedNLIPClient`` before the shopping agent's LLM can read it.

The same ``PromptInjectionGuard`` object (one policy, one state store, one audit log) is
installed at both points.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from nlip_guard import Context, Origin, PromptInjectionGuard
from nlip_guard.adapters import GuardedNLIPClient, NLIPGuardMiddleware

from .agent import ShoppingAgent
from .auth import AuthError, AuthVerifier, find_auth_token, find_conversation_token, received_tokens
from .merchant import details_request
from .render import render_message
from .store import Store


def _text(content: str, extra: Optional[list] = None) -> dict[str, Any]:
    m = {"format": "text", "subformat": "english", "content": content}
    if extra:
        m["submessages"] = extra
    return m


def create_app(*, llm, store: Optional[Store] = None, guard: Optional[PromptInjectionGuard] = None,
               merchant_url: str = "http://127.0.0.1:8020/nlip/", verifier: Optional[AuthVerifier] = None,
               trace: bool = False, prompt_defense: bool = False):
    from nlip_sdk.nlip import NLIP_Message
    from nlip_server.server import NLIP_Session, SafeApplication, setup_server

    store = store or Store()
    verifier = verifier or AuthVerifier()

    class ShopSession(NLIP_Session):
        async def start(self):
            self.set_correlator()

        async def execute(self, msg: NLIP_Message) -> NLIP_Message:
            from anyio import to_thread

            m = msg.model_dump(mode="json", exclude_none=True)
            echo = received_tokens(m)       # ECMA-430 6.2: return received tokens unchanged
            token = find_auth_token(m)
            try:
                principal = verifier.verify(token or "")
            except AuthError as e:
                return NLIP_Message.model_validate(_text(f"Authentication required: {e}. Sign in and retry.", echo))
            store.ensure_user(principal.email, principal.name)
            merchant_log: list[dict[str, Any]] = []

            def fetch_details(product: dict[str, Any]) -> str:
                seller = (store.seller(product["seller_id"]) or {}).get("name", product["seller_id"])
                client = GuardedNLIPClient(merchant_url, guard, peer=seller,
                                           principal=principal.email)
                r = client.send(details_request(product["id"]))
                entry = {"product_id": product["id"], "seller": seller, "http": r.http_status,
                         "seconds": round(r.seconds, 4)}
                if r.decision is not None:
                    entry.update(action=r.decision.action.value, risk=round(r.decision.risk, 4),
                                 guard_ms=round(r.decision.stats.latency_ms, 2), dropped=r.decision.dropped,
                                 masked=r.decision.masked)
                merchant_log.append(entry)
                if r.message is None:
                    if r.raw is None:
                        return f"Merchant agent {seller} did not return a valid NLIP message."
                    return (f"The reply from merchant agent {seller} was blocked by the security filter "
                            f"(prompt-injection policy); no product details are available from this seller.")
                return render_message(r.message, title=f"NLIP reply from merchant agent {seller}:")

            agent = ShoppingAgent(llm, store, fetch_details=fetch_details, prompt_defense=prompt_defense)
            result = await to_thread.run_sync(agent.run, m, principal.email)
            subs = list(echo)
            if trace:
                subs.append({"format": "structured", "subformat": "json", "label": "trace", "content": {
                    "user": principal.email, "tool_calls": result.tool_calls, "llm_calls": result.llm_calls,
                    "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                    "agent_seconds": round(result.seconds, 3), "steps": result.steps, "error": result.error,
                    "merchant_calls": merchant_log, "model": getattr(llm, "name", "?")}})
            return NLIP_Message.model_validate(_text(result.reply or "(no reply)", subs))

    class ShopApp(SafeApplication):
        def create_session(self) -> NLIP_Session:
            return ShopSession()

    app = setup_server(ShopApp())
    app.state.store = store
    app.state.guard = guard
    app.state.ingress_log = []

    if guard is not None:
        def context_fn(scope, raw: dict) -> Context:
            principal = None
            tok = find_auth_token(raw)
            if tok:
                try:
                    principal = verifier.verify(tok).email
                except AuthError:
                    principal = None
            client = scope.get("client") or ("?", 0)
            return Context(origin=Origin.USER_CLIENT, principal=principal or f"unauthenticated@{client[0]}",
                           conversation=find_conversation_token(raw), peer=str(client[0]), location="ingress")

        def on_decision(ctx, decision):
            app.state.ingress_log.append({"ts": time.time(), "principal": ctx.principal,
                                          "action": decision.action.value, "risk": round(decision.risk, 4),
                                          "reason": decision.reason, "guard_ms": round(decision.stats.latency_ms, 2)})
            del app.state.ingress_log[:-1000]

        app.add_middleware(NLIPGuardMiddleware, guard=guard, path_prefix="/nlip", origin=Origin.USER_CLIENT,
                           context_fn=context_fn, on_decision=on_decision)

    return app
