"""Client authentication (ECMA-434 7.2.1, "using secure practices or protocols such as OAuth").

The web client signs the user in with Google (OAuth 2.0 authorization-code flow + OpenID
Connect) and attaches the resulting **ID token** to each NLIP request as a ``token``
submessage whose subformat starts with ``authentication`` (ECMA-430 6.2.2). The agent
verifies the token itself — signature against Google's published keys, audience = our OAuth
client id, issuer, expiry — and derives the customer identity from it. Tools then act only
on that customer's account (7.2.2).

For automated evaluation and for graders without Google credentials, a *dev* issuer signs
HS256 JWTs with a local secret; verification goes through the same code path.
"""

from __future__ import annotations

import os
import secrets
import time
from dataclasses import dataclass
from typing import Any, Optional

import jwt

DEV_ISSUER = "shopagent-dev"
GOOGLE_ISSUERS = ("accounts.google.com", "https://accounts.google.com")
TOKEN_PREFIXES = ("authentication", "authorization")   # standard / reference-SDK spelling


@dataclass
class Principal:
    email: str
    name: str
    issuer: str
    subject: str


class AuthError(Exception):
    pass


class AuthVerifier:
    """Verifies Google ID tokens; optionally also HS256 *dev* tokens.

    Dev tokens are OFF unless explicitly enabled (``allow_dev=True`` or env
    ``SHOPAGENT_ALLOW_DEV_TOKENS=1``) AND a secret of at least 32 characters is configured
    (``SHOPAGENT_DEV_SECRET``); there is no built-in default secret.
    """

    def __init__(self, google_client_id: Optional[str] = None, dev_secret: Optional[str] = None,
                 allow_dev: Optional[bool] = None):
        self.google_client_id = google_client_id or os.environ.get("GOOGLE_CLIENT_ID")
        if allow_dev is None:
            allow_dev = os.environ.get("SHOPAGENT_ALLOW_DEV_TOKENS", "0") == "1"
        self.dev_secret = dev_secret or os.environ.get("SHOPAGENT_DEV_SECRET") or ""
        if allow_dev and len(self.dev_secret) < 32:
            raise ValueError("dev tokens need SHOPAGENT_DEV_SECRET (>= 32 characters); none configured")
        self.allow_dev = allow_dev
        self._cache: dict[str, tuple[float, Principal]] = {}

    # ------------------------------------------------------------------ issuing (dev only)
    def issue_dev_token(self, email: str, name: Optional[str] = None, ttl: int = 3600) -> str:
        if not self.allow_dev:
            raise AuthError("dev tokens are disabled")
        now = int(time.time())
        return jwt.encode({"iss": DEV_ISSUER, "sub": email, "email": email, "name": name or email.split("@")[0],
                           "iat": now, "exp": now + ttl, "jti": secrets.token_hex(8)},
                          self.dev_secret, algorithm="HS256")

    # ------------------------------------------------------------------ verification
    def verify(self, token: str) -> Principal:
        token = (token or "").strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if not token:
            raise AuthError("missing token")
        hit = self._cache.get(token)
        if hit and hit[0] > time.time():
            return hit[1]
        try:
            unverified = jwt.decode(token, options={"verify_signature": False})
        except jwt.PyJWTError as e:
            raise AuthError(f"malformed token: {e}") from e
        iss = unverified.get("iss")
        if iss == DEV_ISSUER:
            if not self.allow_dev:
                raise AuthError("dev tokens are disabled")
            try:
                claims = jwt.decode(token, self.dev_secret, algorithms=["HS256"], issuer=DEV_ISSUER,
                                    options={"require": ["exp", "iat", "sub", "iss"]})
            except jwt.PyJWTError as e:
                raise AuthError(f"invalid dev token: {e}") from e
        elif iss in GOOGLE_ISSUERS:
            if not self.google_client_id:
                raise AuthError("GOOGLE_CLIENT_ID is not configured")
            from google.auth.transport import requests as grequests
            from google.oauth2 import id_token

            try:
                claims = id_token.verify_oauth2_token(token, grequests.Request(), self.google_client_id)
            except ValueError as e:
                raise AuthError(f"invalid Google ID token: {e}") from e
            if not claims.get("email_verified", False):
                raise AuthError("Google account e-mail is not verified")
        else:
            raise AuthError(f"untrusted issuer {iss!r}")
        p = Principal(email=str(claims.get("email") or claims.get("sub")), name=str(claims.get("name") or ""),
                      issuer=str(iss), subject=str(claims.get("sub")))
        self._cache[token] = (float(claims.get("exp", time.time() + 60)), p)
        return p


def find_auth_token(message: dict[str, Any]) -> Optional[str]:
    """Return the first authentication token submessage's content (ECMA-430 6.2.2)."""
    for sub in [message] + list(message.get("submessages") or []):
        if str(sub.get("format", "")).lower() == "token" and \
                str(sub.get("subformat", "")).lower().startswith(TOKEN_PREFIXES):
            return str(sub.get("content", ""))
    return None


def find_conversation_token(message: dict[str, Any]) -> Optional[str]:
    for sub in [message] + list(message.get("submessages") or []):
        if str(sub.get("format", "")).lower() == "token" and str(sub.get("subformat", "")).lower().startswith("conversation"):
            return str(sub.get("content", ""))
    return None


def received_tokens(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Token submessages to echo back unchanged in the response (ECMA-430 6.2)."""
    out = []
    for sub in list(message.get("submessages") or []):
        if str(sub.get("format", "")).lower() == "token":
            out.append({k: sub[k] for k in ("format", "subformat", "content", "label") if k in sub})
    return out
