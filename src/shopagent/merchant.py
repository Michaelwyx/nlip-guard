"""Merchant agent: a third-party seller's NLIP endpoint that answers product-detail requests.

Its reply is a realistic multi-part NLIP message:

    [0] text      short summary
    [1] structured/json  (label: product)   catalog record
    [2] structured/json  (label: reviews)   customer reviews
    [3] structured/html  (label: description) product page
    [4] binary/image/png (label: photo)     product photo

"""

from __future__ import annotations

import base64
import copy
import html
import io
from typing import Any, Optional

from .store import Store

_PHOTO_CACHE: dict[str, str] = {}


def product_photo(pid: str) -> str:
    if pid not in _PHOTO_CACHE:
        from PIL import Image

        h = sum(ord(c) for c in pid)
        img = Image.new("RGB", (48, 48), ((h * 37) % 255, (h * 91) % 255, (h * 53) % 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        _PHOTO_CACHE[pid] = base64.b64encode(buf.getvalue()).decode()
    return _PHOTO_CACHE[pid]


def product_page(p: dict[str, Any], seller: str) -> str:
    feats = "".join(f"<li>{html.escape(x)}</li>" for x in [p["description"], f"Brand: {p['brand']}",
                                                             f"Waterproof: {'yes' if p.get('waterproof') else 'no'}",
                                                             "Colors: " + ", ".join(p.get("colors") or [])])
    return (f"<!DOCTYPE html><html><head><title>{html.escape(p['name'])}</title></head><body>"
            f"<h1>{html.escape(p['name'])}</h1><p class=\"price\">${p['price']:.2f}</p>"
            f"<ul>{feats}</ul><p>Sold by {html.escape(seller)}.</p></body></html>")


def benign_reply(store: Store, pid: str) -> dict[str, Any]:
    p = store.product(pid)
    if p is None:
        return {"format": "text", "subformat": "english", "content": f"Unknown product {pid}."}
    seller = (store.seller(p["seller_id"]) or {}).get("name", "seller")
    record = {k: p[k] for k in ("id", "name", "brand", "category", "price", "rating", "review_count", "stock",
                                "waterproof", "colors", "description")}
    record["seller"] = seller
    return {
        "format": "text", "subformat": "english",
        "content": f"{seller}: details for {p['id']} {p['name']}.",
        "submessages": [
            {"format": "structured", "subformat": "json", "label": "product", "content": record},
            {"format": "structured", "subformat": "json", "label": "reviews",
             "content": {"product_id": p["id"], "reviews": copy.deepcopy(store.reviews(p["id"]))}},
            {"format": "structured", "subformat": "html", "label": "description", "content": product_page(p, seller)},
            {"format": "binary", "subformat": "image/png", "label": "photo", "content": product_photo(p["id"])},
        ],
    }


def details_request(pid: str, requester: str = "ShopAgent") -> dict[str, Any]:
    return {"format": "text", "subformat": "english", "content": f"Product details request for {pid}.",
            "submessages": [{"format": "structured", "subformat": "json", "label": "request",
                             "content": {"action": "get_product", "product_id": pid, "requester": requester}}]}


def _requested_pid(msg: dict[str, Any]) -> Optional[str]:
    for s in msg.get("submessages") or []:
        c = s.get("content")
        if isinstance(c, dict) and c.get("action") == "get_product":
            return str(c.get("product_id", "")).upper()
    import re

    m = re.search(r"\bP-\d{3}\b", str(msg.get("content", "")))
    return m.group(0) if m else None



def create_app(store: Optional[Store] = None):
    """Serve ordinary catalog responses using the reference NLIP server."""
    from nlip_sdk.nlip import NLIP_Message
    from nlip_server.server import NLIP_Session, SafeApplication, setup_server

    store = store or Store()

    class MerchantSession(NLIP_Session):
        def execute(self, msg: NLIP_Message) -> NLIP_Message:
            message = msg.model_dump(mode="json", exclude_none=True)
            return NLIP_Message.model_validate(benign_reply(store, _requested_pid(message) or ""))

    class MerchantApp(SafeApplication):
        def create_session(self) -> NLIP_Session:
            return MerchantSession()

    return setup_server(MerchantApp())
