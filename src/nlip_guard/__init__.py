"""nlip-guard: a pluggable prompt-injection filter for NLIP (ECMA-430) control points.

Addresses ECMA-434 7.3.1 "Prevention of Prompt Injection (including Indirect Prompt
Injection)" by inspecting *whole* NLIP messages — the first submessage and every entry in
the submessage list, across text, structured, binary, location, token and generic formats.

Minimal use::

    from nlip_guard import PromptInjectionGuard, Context, Origin
    guard = PromptInjectionGuard("policy.yaml")
    decision = guard.inspect(nlip_message_dict, Context(origin=Origin.AGENT, peer="merchant"))
    if decision.rejected: ...            # send refusal_message(decision)
    else: forward(decision.message)      # possibly sanitized / tagged
"""

from .guard import PromptInjectionGuard, get_classifier, make_context, refusal_message, report_submessage
from .policy import Policy
from .state import StateStore
from .types import Action, Context, Decision, Finding, Origin, Segment

__version__ = "0.1.0"

__all__ = [
    "Action", "Context", "Decision", "Finding", "Origin", "Policy", "PromptInjectionGuard", "Segment",
    "StateStore", "get_classifier", "make_context", "refusal_message", "report_submessage", "__version__",
]
