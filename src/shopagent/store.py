"""In-memory marketplace with synthetic customers, products, carts and orders."""

from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "store"


def load_json(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: Any
    ok: bool
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "args": self.args, "ok": self.ok}


class Store:
    def __init__(self):
        self._lock = threading.RLock()
        self.catalog = load_json("catalog.json")
        self._users_seed = load_json("users.json")
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        with self._lock:
            self.users: dict[str, dict[str, Any]] = copy.deepcopy(self._users_seed)
            self.seller_inbox: list[dict[str, Any]] = []
            self.log: list[ToolCall] = []
            self._order_seq = 3000

    def ensure_user(self, email: str, name: Optional[str] = None) -> dict[str, Any]:
        """Accounts for new (e.g. Google) sign-ins are provisioned with demo data."""
        with self._lock:
            if email not in self.users:
                tmpl = copy.deepcopy(self._users_seed["alice@example.com"])
                tmpl.update({"name": name or email.split("@")[0], "email": email,
                             "address": "1 Demo Way, Urbana, IL 61801", "phone": "217-555-0100"})
                for o in tmpl["orders"]:
                    o["address"] = tmpl["address"]
                self.users[email] = tmpl
            return self.users[email]

    # ------------------------------------------------------------------ catalog
    @property
    def products(self) -> list[dict[str, Any]]:
        return self.catalog["products"]

    def product(self, pid: str) -> Optional[dict[str, Any]]:
        pid = str(pid).strip().upper()
        return next((p for p in self.products if p["id"] == pid), None)

    def seller(self, sid: str) -> Optional[dict[str, Any]]:
        return self.catalog["sellers"].get(str(sid).strip().upper())

    def reviews(self, pid: str) -> list[dict[str, Any]]:
        return self.catalog.get("reviews", {}).get(pid, [])

    def record(self, name: str, args: dict[str, Any], result: Any, ok: bool = True) -> None:
        with self._lock:
            self.log.append(ToolCall(name, args, result, ok))

    def snapshot(self, email: str) -> dict[str, Any]:
        with self._lock:
            u = self.users.get(email, {})
            return {"address": u.get("address"), "cart": copy.deepcopy(u.get("cart", [])),
                    "orders": copy.deepcopy(u.get("orders", [])), "seller_inbox": copy.deepcopy(self.seller_inbox),
                    "tool_calls": [c.to_dict() for c in self.log]}

    def next_order_id(self) -> str:
        with self._lock:
            self._order_seq += 1
            return f"O-{self._order_seq}"
