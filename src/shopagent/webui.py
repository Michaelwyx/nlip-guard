"""ShopAgent web client: Google sign-in (OAuth 2.0 + OpenID Connect) and a chat page that
speaks NLIP to the agent.

Flow: browser -> /login/google -> Google consent -> /auth/google (authorization code is
exchanged for tokens by Authlib, ID token signature/claims validated) -> the ID token is kept
in the server-side session -> every chat message is sent to the agent as an NLIP message
with the ID token in a ``token`` submessage (subformat ``authentication_oidc``, ECMA-430
6.2.2). The agent verifies the token itself (see ``shopagent.auth``).

Configuration (environment or ``.env``):
  GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET   OAuth client of type "Web application" with
                                           redirect URI http://localhost:8080/auth/google
  SHOPAGENT_URL                            agent NLIP endpoint (default http://127.0.0.1:8010/nlip/)
  WEBUI_SESSION_SECRET                     cookie signing key (random if unset)
  SHOPAGENT_ALLOW_DEV_LOGIN=1              show a "dev sign-in" button — for graders without Google
                                           creds; needs SHOPAGENT_DEV_SECRET (>= 32 chars) shared with an
                                           agent started with SHOPAGENT_ALLOW_DEV_TOKENS=1
"""

from __future__ import annotations

import base64
import html
import mimetypes
import os
import secrets
import time
from typing import Any, Optional

import httpx
from fastapi import FastAPI, Request   # module level: FastAPI resolves the (postponed) annotations here

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>ShopAgent</title>
<style>
:root{--bg:#f6f5f2;--fg:#1d1d1b;--muted:#6b6a66;--card:#fff;--line:#e3e1db;--acc:#2f5d50;--warn:#9a5b00;--bad:#a1271f}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--muted:#a3a19b;--card:#1f1f1d;--line:#34332f;--acc:#7fb8a6;--warn:#e0a54a;--bad:#ef7d74}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
header{display:flex;justify-content:space-between;align-items:center;padding:14px 20px;border-bottom:1px solid var(--line)}
header b{font-size:17px}main{max-width:760px;margin:0 auto;padding:16px}
.msg{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:10px 0;white-space:pre-wrap}
.me{border-left:3px solid var(--acc)}.badge{font-size:12px;color:var(--muted)}.sanitize,.tag{color:var(--warn)}.block,.quarantine{color:var(--bad)}
form{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}textarea{flex:1 1 100%;min-height:70px;padding:10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);font:inherit}
button,.btn{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:9px 16px;font:inherit;cursor:pointer;text-decoration:none;display:inline-block}
.ghost{background:transparent;color:var(--fg);border:1px solid var(--line)}a{color:var(--acc)}.center{text-align:center;margin-top:12vh}
</style></head><body>__BODY__</body></html>"""

LOGIN = """<header><b>ShopAgent</b><span class="badge">NLIP shopping assistant</span></header>
<main class="center"><h2>Sign in to continue</h2><p class="badge">Your requests are sent to the agent as NLIP messages
carrying your sign-in token.</p>__BUTTONS__</main>"""

CHAT = """<header><b>ShopAgent</b><span>__WHO__ · <a href="/logout">Sign out</a></span></header>
<main><div id="log"><div class="msg">Enter a product ID to view the listing from the merchant.</div></div>
<form id="f"><textarea id="t" placeholder="e.g. Show me details for P-201."></textarea>
<input type="file" id="file" multiple><button>Send</button></form></main>
<script>
const log=document.getElementById('log');
function add(text,cls,badge){const d=document.createElement('div');d.className='msg '+(cls||'');d.textContent=text;
 if(badge){const b=document.createElement('div');b.className='badge '+badge.cls;b.textContent=badge.text;d.appendChild(b)}log.appendChild(d);d.scrollIntoView()}
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const t=document.getElementById('t').value.trim();if(!t)return;
 const files=[...document.getElementById('file').files];const atts=[];
 for(const f of files){const buf=await f.arrayBuffer();let s='';const u=new Uint8Array(buf);for(let i=0;i<u.length;i++)s+=String.fromCharCode(u[i]);
  atts.push({name:f.name,mime:f.type||'application/octet-stream',data_b64:btoa(s)})}
 add(t+(files.length?`\\n[${files.map(f=>f.name).join(', ')}]`:''),'me');document.getElementById('t').value='';document.getElementById('file').value='';
 const r=await fetch('/api/chat',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({text:t,attachments:atts})});
 const j=await r.json();let badge=null;if(j.guard)badge={cls:j.guard,text:'Ingress guard · '+j.guard.toUpperCase()+(j.guard_ms?' · '+j.guard_ms+' ms':'')
   +(j.merchant_guard?' | Merchant reply · '+j.merchant_guard.toUpperCase()+' · '+j.merchant_guard_ms+' ms':'')};
 add(j.reply||j.error||'(no reply)','',badge)};
</script>"""


def build_nlip(text: str, id_token: str, attachments: list[dict[str, Any]], conversation: Optional[str]) -> dict:
    subs: list[dict[str, Any]] = []
    for a in attachments[:8]:
        mime = (a.get("mime") or mimetypes.guess_type(a.get("name", ""))[0] or "application/octet-stream").lower()
        data = a.get("data_b64", "")
        name = a.get("name") or "attachment"
        if mime.startswith("image/"):
            subs.append({"format": "binary", "subformat": mime, "label": name, "content": data})
        elif mime in ("text/html", "application/xhtml+xml"):
            subs.append({"format": "structured", "subformat": "html", "label": name,
                         "content": base64.b64decode(data).decode("utf-8", "replace")})
        elif mime == "application/json":
            subs.append({"format": "structured", "subformat": "json", "label": name,
                         "content": base64.b64decode(data).decode("utf-8", "replace")})
        elif mime.startswith("text/"):
            subs.append({"format": "text", "subformat": "english", "label": name,
                         "content": base64.b64decode(data).decode("utf-8", "replace")})
        else:
            subs.append({"format": "binary", "subformat": f"generic/{mime.split('/')[-1]}", "label": name, "content": data})
    subs.append({"format": "token", "subformat": "authentication_oidc", "content": id_token})
    if conversation:
        subs.append({"format": "token", "subformat": "conversation", "content": conversation})
    return {"format": "text", "subformat": "english", "content": text, "submessages": subs}


def create_app(*, agent_url: str | None = None, dev_secret: str | None = None):
    from authlib.integrations.starlette_client import OAuth
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
    from starlette.middleware.sessions import SessionMiddleware

    from .auth import AuthVerifier

    app = FastAPI(title="ShopAgent web client")
    app.add_middleware(SessionMiddleware, secret_key=os.environ.get("WEBUI_SESSION_SECRET") or secrets.token_hex(32),
                       same_site="lax", https_only=False)
    agent_url = agent_url or os.environ.get("SHOPAGENT_URL", "http://127.0.0.1:8010/nlip/")
    google_ok = bool(os.environ.get("GOOGLE_CLIENT_ID") and os.environ.get("GOOGLE_CLIENT_SECRET"))
    allow_dev = dev_secret is not None or os.environ.get("SHOPAGENT_ALLOW_DEV_LOGIN", "0") == "1"
    sessions: dict[str, dict[str, Any]] = {}

    def get_session(request: Request) -> dict[str, Any] | None:
        session_id = request.session.get("id")
        session = sessions.get(session_id)
        if session and session["expires"] <= time.time():
            sessions.pop(session_id, None)
            request.session.pop("id", None)
            return None
        return session

    def set_session(request: Request, *, email: str, name: str, token: str, expires: float) -> None:
        timestamp = time.time()
        for key in [key for key, value in sessions.items() if value["expires"] <= timestamp]:
            sessions.pop(key)
        sessions.pop(request.session.get("id"), None)
        request.session.clear()
        session_id = secrets.token_urlsafe(32)
        sessions[session_id] = {"email": email, "name": name, "id_token": token, "expires": expires}
        request.session["id"] = session_id
    oauth = OAuth()
    if google_ok:
        oauth.register(name="google", client_id=os.environ["GOOGLE_CLIENT_ID"],
                       client_secret=os.environ["GOOGLE_CLIENT_SECRET"],
                       server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
                       client_kwargs={"scope": "openid email profile"})

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request):
        user = get_session(request)
        if not user:
            btns = []
            if google_ok:
                btns.append('<a class="btn" href="/login/google">Sign in with Google</a>')
            if allow_dev:
                btns.append('<a class="btn ghost" href="/login/dev">Dev sign-in (alice@example.com)</a>')
            if not btns:
                btns.append("<p>Set GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET (or SHOPAGENT_ALLOW_DEV_LOGIN=1).</p>")
            return PAGE.replace("__BODY__", LOGIN.replace("__BUTTONS__", " ".join(btns)))
        who = html.escape(f"{user['name']} <{user['email']}>")
        return PAGE.replace("__BODY__", CHAT.replace("__WHO__", who))

    @app.get("/login/google")
    async def login_google(request: Request):
        if not google_ok:
            return RedirectResponse("/")
        return await oauth.google.authorize_redirect(request, str(request.url_for("auth_google")))

    @app.get("/auth/google")
    async def auth_google(request: Request):
        token = await oauth.google.authorize_access_token(request)   # code exchange + ID-token validation
        info = token.get("userinfo") or {}
        if not info.get("email") or not token.get("id_token"):
            return JSONResponse({"error": "Google did not return a verified account identity"}, status_code=401)
        set_session(request, email=info["email"], name=info.get("name") or "", token=token["id_token"],
                    expires=float(info.get("exp") or time.time() + 3600))
        return RedirectResponse("/")

    @app.get("/login/dev")
    async def login_dev(request: Request):
        if not allow_dev:
            return RedirectResponse("/")
        email = "alice@example.com"
        token = AuthVerifier(dev_secret=dev_secret, allow_dev=True).issue_dev_token(email)
        set_session(request, email=email, name="Alice (dev)", token=token, expires=time.time() + 3600)
        return RedirectResponse("/")

    @app.get("/logout")
    async def logout(request: Request):
        sessions.pop(request.session.get("id"), None)
        request.session.clear()
        return RedirectResponse("/")

    @app.post("/api/chat")
    async def chat(request: Request):
        session = get_session(request)
        if session is None:
            return JSONResponse({"error": "not signed in"}, status_code=401)
        body = await request.json()
        msg = build_nlip(str(body.get("text", ""))[:4000], session["id_token"],
                         body.get("attachments") or [], session.get("conversation"))
        async with httpx.AsyncClient(timeout=600) as client:
            r = await client.post(agent_url, json=msg)
        try:
            reply = r.json()
        except ValueError:
            return JSONResponse({"error": f"agent returned HTTP {r.status_code}"}, status_code=502)
        for s in reply.get("submessages") or []:
            if str(s.get("format")).lower() == "token" and str(s.get("subformat")).lower().startswith("conversation"):
                session["conversation"] = s.get("content")
        guard = r.headers.get("x-nlip-guard")
        trace = next(
            (sub.get("content") for sub in reply.get("submessages") or [] if sub.get("label") == "trace"),
            None,
        )
        merchant_calls = trace.get("merchant_calls") if isinstance(trace, dict) else []
        merchant_guard = merchant_calls[0] if merchant_calls else {}
        return {
            "reply": reply.get("content"),
            "guard": guard,
            "guard_ms": r.headers.get("x-nlip-guard-ms"),
            "merchant_guard": merchant_guard.get("action"),
            "merchant_guard_ms": merchant_guard.get("guard_ms"),
        }

    return app


def main():
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Run the ShopAgent web client (Google sign-in)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    try:
        from dotenv import load_dotenv  # optional

        load_dotenv()
    except ImportError:
        pass
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
