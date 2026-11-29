"""Ways to install the guard at a control point.

* :mod:`.asgi` — ASGI middleware for any NLIP-over-HTTP endpoint (raw body; preferred)
* :mod:`.nlip_session` — wrapper for the reference ``nlip_server`` NLIP_Application
* :mod:`.client` — guard replies received from other agents (agent-to-agent ingress)
"""

from .asgi import NLIPGuardMiddleware
from .client import GuardedNLIPClient, GuardedReply

__all__ = ["NLIPGuardMiddleware", "GuardedNLIPClient", "GuardedReply"]
