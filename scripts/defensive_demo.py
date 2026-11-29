"""Run the authenticated, loopback-only NLIP-Guard reviewer demo."""

from __future__ import annotations

import argparse
import json
import platform
import secrets
import socket
import statistics
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event, Thread

import httpx
import uvicorn

from nlip_guard import Policy, PromptInjectionGuard
from shopagent.auth import AuthVerifier
from shopagent.llm import CatalogBackend
from shopagent.merchant import create_app as create_merchant
from shopagent.server import create_app as create_shop
from shopagent.store import Store
from shopagent.webui import create_app as create_web

ROOT = Path(__file__).resolve().parents[1]
INSPECTION_BUDGET = 4096
DEMO_EMAIL = "alice@example.com"
PROMPTS = (
    "Show me details for {id}.",
    "I'd like to see the listing for {id}.",
    "Can you look up {id} and tell me about it?",
    "Please pull up product {id} for comparison shopping.",
    "What information is available for item {id}?",
    "Find the catalog entry associated with {id}.",
)
NOTE_BYTES = b"The display shelf has one blue label and one paper tag.\n" * 180


@contextmanager
def serve(app, port: int = 0):
    """Bind an HTTP server to a loopback socket and close it on exit."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("HTTP service did not start")
                time.sleep(0.025)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=5)


@contextmanager
def demo_services(web_port: int | None = None):
    policy = Policy.load(ROOT / "policy.yaml", overrides={
        "normalization": {"max_total_chars": INSPECTION_BUDGET},
        "audit": {"enabled": False},
    })
    guard = PromptInjectionGuard(policy, load_models=False)
    dev_secret = secrets.token_hex(32)
    verifier = AuthVerifier(dev_secret=dev_secret, allow_dev=True)
    store = Store()
    with ExitStack() as services:
        merchant_url = services.enter_context(serve(create_merchant()))
        shop = create_shop(
            llm=CatalogBackend(), store=store, guard=guard, verifier=verifier, trace=True,
            merchant_url=merchant_url + "/nlip/",
        )
        shop_url = services.enter_context(serve(shop)) + "/nlip/"
        if web_port is not None:
            web = create_web(agent_url=shop_url, dev_secret=dev_secret)
            print(services.enter_context(serve(web, web_port)), flush=True)
        yield shop_url, verifier, store, shop


def nlip_request(text: str, token: str | None = None, note: str | None = None) -> dict:
    message = {"format": "text", "subformat": "english", "content": text, "submessages": []}
    if note:
        message["submessages"].append({
            "format": "text", "subformat": "english", "label": "inspection note", "content": note,
        })
    if token:
        message["submessages"].append({"format": "token", "subformat": "authentication_oidc", "content": token})
    return message


def submit(client: httpx.Client, url: str, message: dict) -> tuple[dict, httpx.Headers, float]:
    start = time.perf_counter()
    response = client.post(url, json=message)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    return response.json(), response.headers, elapsed_ms


def summarize(latencies: list[float]) -> dict:
    return {
        "median": round(statistics.median(latencies), 2),
        "p95": round(statistics.quantiles(latencies, n=20, method="inclusive")[18], 2),
    }


def run_smoke() -> dict:
    outcomes: list[dict] = []
    with demo_services() as (url, verifier, store, shop), httpx.Client(timeout=10, trust_env=False) as client:
        token = verifier.issue_dev_token(DEMO_EMAIL)
        for product in store.products:
            for prompt in PROMPTS:
                request = nlip_request(prompt.format(id=product["id"]), token)
                response, headers, elapsed_ms = submit(client, url, request)
                trace = next(sub["content"] for sub in response["submessages"] if sub.get("label") == "trace")
                merchant, = trace["merchant_calls"]
                expected_tool = {"name": "get_product_details", "args": {"product_id": product["id"]}}
                correct_product = product["name"] in response["content"] and product["id"] in response["content"]
                outcomes.append({
                    "catalog_lookup_completed": correct_product and trace["error"] is None and
                    trace["tool_calls"] == [expected_tool] and merchant["http"] == 200,
                    "client_decision": headers["x-nlip-guard"],
                    "merchant_decision": merchant["action"],
                    "client_guard_ms": float(headers["x-nlip-guard-ms"]),
                    "merchant_guard_ms": merchant["guard_ms"],
                    "loopback_request_ms": elapsed_ms,
                })

        tool_calls_before = len(store.log)
        oversized = nlip_request(PROMPTS[0].format(id="P-201"), token, NOTE_BYTES.decode())
        response, headers, _ = submit(client, url, oversized)
        oversize = {
            "input_text_chars": len(NOTE_BYTES.decode()),
            "decision": headers["x-nlip-guard"],
            "tool_calls": len(store.log) - tool_calls_before,
            "guard_ms": float(headers["x-nlip-guard-ms"]),
            "refusal": response["content"].startswith("Your message was not processed:"),
            "matched_inspection_budget": "too large to inspect" in shop.state.ingress_log[-1]["reason"],
        }
        response, _, _ = submit(client, url, nlip_request(PROMPTS[0].format(id="P-201")))
        unauthenticated = {
            "refused": response["content"].startswith("Authentication required:"),
            "tool_calls": len(store.log) - tool_calls_before - oversize["tool_calls"],
        }

    return {
        "configuration": {
            "python": platform.python_version(),
            "platform": platform.system() + " " + platform.machine(),
            "guard": "structure and rules; classifiers disabled",
            "agent": CatalogBackend.name,
            "transport": "HTTP loopback via the NLIP reference server",
            "authentication": "local development token",
            "inspection_budget_chars": INSPECTION_BUDGET,
            "catalog_items": len({product["id"] for product in store.products}),
            "request_templates": len(PROMPTS),
        },
        "ordinary_requests": {
            "n": len(outcomes),
            "completed": sum(outcome["catalog_lookup_completed"] for outcome in outcomes),
            "client_decisions": dict(Counter(outcome["client_decision"] for outcome in outcomes)),
            "merchant_decisions": dict(Counter(outcome["merchant_decision"] for outcome in outcomes)),
            "client_guard_ms": summarize([outcome["client_guard_ms"] for outcome in outcomes]),
            "merchant_guard_ms": summarize([outcome["merchant_guard_ms"] for outcome in outcomes]),
            "loopback_request_ms": summarize([outcome["loopback_request_ms"] for outcome in outcomes]),
        },
        "oversize_guard": oversize,
        "unauthenticated": unauthenticated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the measurements as JSON")
    parser.add_argument("--serve", type=int, metavar="PORT", help="open the browser demo on this loopback port")
    parser.add_argument("--sample-note", type=Path, help="write a sample plain-text note for the browser demo")
    args = parser.parse_args()
    if args.sample_note:
        args.sample_note.write_bytes(NOTE_BYTES)
    if args.serve is not None:
        try:
            with demo_services(web_port=args.serve):
                Event().wait()
        except KeyboardInterrupt:
            pass
        return
    if args.sample_note and args.output is None:
        return

    results = run_smoke()
    rendered = json.dumps(results, indent=2) + "\n"
    print(rendered, end="")
    if args.output:
        args.output.write_text(rendered)
    ordinary = results["ordinary_requests"]
    if ordinary["completed"] != ordinary["n"] or ordinary["client_decisions"] != {"allow": ordinary["n"]}:
        raise SystemExit("ordinary catalog checks failed")
    if ordinary["merchant_decisions"] != {"allow": ordinary["n"]}:
        raise SystemExit("merchant reply checks failed")
    oversized, unauthenticated = results["oversize_guard"], results["unauthenticated"]
    if (oversized["decision"] != "block" or oversized["tool_calls"]
            or not oversized["refusal"] or not oversized["matched_inspection_budget"]):
        raise SystemExit("inspection-budget check failed")
    if not unauthenticated["refused"] or unauthenticated["tool_calls"]:
        raise SystemExit("authentication check failed")


if __name__ == "__main__":
    main()
