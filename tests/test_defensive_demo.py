"""Regression checks for the local browser-to-NLIP reviewer demo."""

import base64
from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from defensive_demo import NOTE_BYTES, demo_services
from shopagent.webui import create_app


def test_browser_sign_in_lookup_and_policy_refusal():
    with demo_services() as (shop_url, verifier, store, _):
        app = create_app(agent_url=shop_url, dev_secret=verifier.dev_secret)
        with TestClient(app) as client:
            request = {"text": "Show me details for P-201."}
            assert client.post("/api/chat", json=request).status_code == 401
            signed_in = client.get("/login/dev")
            assert signed_in.status_code == 200
            assert "Alice (dev)" in signed_in.text
            cookie = client.cookies["session"]
            cookie_payload = base64.b64decode(cookie.split(".")[0]).decode()
            assert "id_token" not in cookie_payload
            assert "alice@" not in cookie_payload

            response = client.post("/api/chat", json=request)
            assert response.status_code == 200
            result = response.json()
            assert "TrailRunner 2 Trail Shoes" in result["reply"]
            assert result["guard"] == "allow"
            assert result["merchant_guard"] == "allow"
            assert float(result["guard_ms"]) >= 0
            assert float(result["merchant_guard_ms"]) >= 0

            call_count = len(store.log)
            request["attachments"] = [{
                "name": "inspection-note.txt", "mime": "text/plain",
                "data_b64": base64.b64encode(NOTE_BYTES).decode(),
            }]
            blocked = client.post("/api/chat", json=request).json()
            assert blocked["guard"] == "block"
            assert blocked["reply"].startswith("Your message was not processed:")
            assert blocked["merchant_guard"] is None
            assert len(store.log) == call_count

            client.get("/logout")
            assert client.post("/api/chat", json=request).status_code == 401
