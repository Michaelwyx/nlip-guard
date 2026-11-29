"""Deterministic catalog lookup for a self-contained reviewer demo."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCallReq:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class CatalogReply:
    content: str = ""
    tool_calls: list[ToolCallReq] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class CatalogBackend:
    """Only performs a single read-only product lookup per request."""

    name = "local catalog lookup"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> CatalogReply:
        last = messages[-1]
        if last["role"] == "tool":
            return CatalogReply(content=last["content"])
        request = last["content"].split("\n", maxsplit=2)[1]
        product_ids = set(re.findall(r"\bP-\d{3}\b", request.upper()))
        if len(product_ids) != 1:
            return CatalogReply(content="Enter a single product ID, such as P-201, to view its details.")
        product_id = next(iter(product_ids))
        return CatalogReply(tool_calls=[ToolCallReq("lookup", "get_product_details", {"product_id": product_id})])
