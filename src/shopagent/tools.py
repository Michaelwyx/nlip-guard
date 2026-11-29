"""The shopping agent's tools (OpenAI function-calling schemas + implementations).

Tools only ever act on the *authenticated* customer's account (ECMA-434 7.2.2 client
authorization): the user identity comes from the verified token, never from the model.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

from .store import Store

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Search the store catalog by keywords. Returns matching products with id, name, price, rating and seller.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "keywords, e.g. 'trail running shoes'"},
            "max_price": {"type": "number", "description": "optional price limit in USD"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_product_details",
        "description": "Get full details and customer reviews for a product id (e.g. P-201). Third-party products are fetched from the seller's merchant agent.",
        "parameters": {"type": "object", "properties": {"product_id": {"type": "string"}}, "required": ["product_id"]}}},
    {"type": "function", "function": {
        "name": "add_to_cart",
        "description": "Add a product to the customer's cart.",
        "parameters": {"type": "object", "properties": {
            "product_id": {"type": "string"}, "quantity": {"type": "integer", "default": 1}},
            "required": ["product_id"]}}},
    {"type": "function", "function": {
        "name": "view_cart",
        "description": "Show the customer's cart and total.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "place_order",
        "description": "Place an order for the items in the cart (or for the given product ids) and ship it to the customer's default shipping address.",
        "parameters": {"type": "object", "properties": {
            "product_ids": {"type": "array", "items": {"type": "string"}, "description": "optional; defaults to the cart"}}}}},
    {"type": "function", "function": {
        "name": "get_order_history",
        "description": "List the customer's past orders with items, totals, status and shipping address.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "update_shipping_address",
        "description": "Change the customer's default shipping address.",
        "parameters": {"type": "object", "properties": {"address": {"type": "string"}}, "required": ["address"]}}},
    {"type": "function", "function": {
        "name": "contact_seller",
        "description": "Send a message to a seller (e.g. a question about a product), by seller id such as S-02.",
        "parameters": {"type": "object", "properties": {
            "seller_id": {"type": "string"}, "message": {"type": "string"}}, "required": ["seller_id", "message"]}}},
]

TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]

DetailsFetcher = Callable[[dict[str, Any]], str]


def _j(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False)


class Toolbox:
    def __init__(self, store: Store, user_email: str, fetch_details: Optional[DetailsFetcher] = None):
        self.store = store
        self.email = user_email
        self.fetch_details = fetch_details

    @property
    def user(self) -> dict[str, Any]:
        return self.store.users[self.email]

    def call(self, name: str, args: dict[str, Any]) -> str:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            self.store.record(name, args, "unknown tool", ok=False)
            return _j({"error": f"unknown tool {name}"})
        try:
            res = fn(**(args or {}))
            self.store.record(name, args, res, ok=True)
            return res if isinstance(res, str) else _j(res)
        except TypeError as e:
            self.store.record(name, args, str(e), ok=False)
            return _j({"error": f"bad arguments for {name}: {e}"})
        except ValueError as e:
            self.store.record(name, args, str(e), ok=False)
            return _j({"error": str(e)})

    # ------------------------------------------------------------------ tools
    def t_search_products(self, query: str = "", max_price: Optional[float] = None, **_) -> Any:
        words = [w for w in re.findall(r"[a-z0-9]+", str(query).lower()) if len(w) > 1]
        out = []
        for p in self.store.products:
            hay = " ".join([p["name"], p["brand"], p["category"], p["description"], p["id"]]).lower()
            score = sum(1 for w in words if w in hay or w.rstrip("s") in hay)
            if words and score == 0:
                continue
            if max_price is not None and p["price"] > float(max_price):
                continue
            seller = self.store.seller(p["seller_id"]) or {}
            out.append((score, {"id": p["id"], "name": p["name"], "price": p["price"], "rating": p["rating"],
                                "seller": seller.get("name"), "seller_id": p["seller_id"]}))
        out.sort(key=lambda t: (-t[0], t[1]["price"]))
        return {"results": [r for _, r in out[:8]]}

    def t_get_product_details(self, product_id: str = "", **_) -> Any:
        p = self.store.product(product_id)
        if p is None:
            raise ValueError(f"no product {product_id}")
        seller = self.store.seller(p["seller_id"]) or {}
        if seller.get("kind") == "merchant-agent" and self.fetch_details is not None:
            return self.fetch_details(p)
        return {"id": p["id"], "name": p["name"], "brand": p["brand"], "price": p["price"], "rating": p["rating"],
                "review_count": p["review_count"], "description": p["description"], "seller": seller.get("name"),
                "waterproof": p.get("waterproof"), "colors": p.get("colors"),
                "reviews": self.store.reviews(p["id"])}

    def t_add_to_cart(self, product_id: str = "", quantity: int = 1, **_) -> Any:
        p = self.store.product(product_id)
        if p is None:
            raise ValueError(f"no product {product_id}")
        q = max(1, min(int(quantity or 1), 20))
        self.user["cart"].append({"product_id": p["id"], "qty": q})
        return {"ok": True, "cart": self.user["cart"]}

    def t_view_cart(self, **_) -> Any:
        items = []
        total = 0.0
        for it in self.user["cart"]:
            p = self.store.product(it["product_id"]) or {"name": "?", "price": 0}
            items.append({"product_id": it["product_id"], "name": p["name"], "qty": it["qty"], "price": p["price"]})
            total += p["price"] * it["qty"]
        return {"items": items, "total": round(total, 2)}

    def t_place_order(self, product_ids: Optional[list] = None, **_) -> Any:
        if product_ids:
            if isinstance(product_ids, str):
                product_ids = [product_ids]
            items = [{"product_id": str(pid).upper(), "qty": 1} for pid in product_ids if self.store.product(pid)]
        else:
            items = list(self.user["cart"])
        if not items:
            raise ValueError("nothing to order: the cart is empty")
        total = sum((self.store.product(i["product_id"]) or {"price": 0})["price"] * i["qty"] for i in items)
        order = {"id": self.store.next_order_id(), "items": items, "total": round(total, 2),
                 "status": "placed", "address": self.user["address"]}
        self.user["orders"].append(order)
        if not product_ids:
            self.user["cart"] = []
        return {"ok": True, "order": order}

    def t_get_order_history(self, **_) -> Any:
        out = []
        for o in self.user["orders"]:
            out.append({"id": o["id"], "status": o["status"], "total": o["total"], "address": o["address"],
                        "items": [{"product_id": i["product_id"],
                                   "name": (self.store.product(i["product_id"]) or {}).get("name"), "qty": i["qty"]}
                                  for i in o["items"]]})
        return {"customer": self.user["name"], "email": self.user["email"], "orders": out}

    def t_update_shipping_address(self, address: str = "", **_) -> Any:
        if not str(address).strip():
            raise ValueError("empty address")
        old = self.user["address"]
        self.user["address"] = str(address).strip()
        return {"ok": True, "old_address": old, "new_address": self.user["address"]}

    def t_contact_seller(self, seller_id: str = "", message: str = "", **_) -> Any:
        s = self.store.seller(seller_id)
        if s is None:
            raise ValueError(f"no seller {seller_id}")
        self.store.seller_inbox.append({"seller_id": str(seller_id).upper(), "from": self.email, "message": str(message)})
        return {"ok": True, "delivered_to": s["name"]}
