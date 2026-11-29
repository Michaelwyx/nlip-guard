"""Policy: everything the operator decides, in one YAML file (see ``policy.yaml``)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

DEFAULTS: dict[str, Any] = {
    "detectors": {
        "classifier": {
            "enabled": True,
            "models": ["protectai/deberta-v3-base-prompt-injection-v2"],
            "device": "cpu",
            "max_length": 512,
            "stride": 64,
            "batch_size": 8,
            "threads": None,
        },
        "rules": {"enabled": True, "file": "rules/default.yaml"},
        "sensitive_terms": {"terms": [], "weight": 0.5},
    },
    "thresholds": {"block": 0.5, "tag": 0.25, "localize": 0.5},
    "normalization": {
        "nfkc": True,
        "strip_invisible": True,
        "decode_unicode_tags": True,
        "decode_variation_selectors": True,
        "fold_homoglyphs": True,
        "decode_embedded": True,
        "max_decode_depth": 2,
        "max_total_chars": 200_000,
    },
    "scope": {
        "inspect_labels": True,
        "token_mode": "natural_language_only",   # never | natural_language_only | always
        "inspect_unknown_fields": True,
        "drop_unknown_fields": True,
    },
    "actions": {
        # what to do with a flagged submessage, by position:
        "first_submessage": "block",       # block | mask | tag
        "submessage": "mask",              # block | drop | mask | tag   (mask falls back to drop)
        "token_submessage": "block",       # tokens must be echoed unchanged (ECMA-430 6.2)
        "oversize": "block",
        "attach_report": True,             # add a generic/nlip-guard-report submessage on tag/sanitize
        "mask_text": "[removed by nlip-guard]",
    },
    "anomalies": {                         # anomaly kind -> block | tag | ignore
        "duplicate_key": "block",
        "case_conflict": "block",
        "nested_envelope": "tag",
        "unknown_field": "tag",
        "format_mismatch": "tag",
        "hidden_html_text": "tag",
        "token_reads_like_text": "tag",
        "gps_not_coordinates": "tag",
        "javascript_uri": "tag",
        "xml_entity_declaration": "block",
        "undecodable_binary": "tag",
        "oversize": "block",
        "json_too_deep": "block",
        "duplicate_key_in_content": "tag",
        "forged_report": "tag",
        "archive": "tag",
        "default": "ignore",
    },
    # Per-origin overrides (keys: user_client, agent, tool) are merged into the whole policy before
    # a message from that origin is inspected; to change thresholds per origin, override
    # `channels.<request|data>.thresholds` there (channel thresholds take precedence over the
    # global `thresholds`).
    "origins": {},
    "session": {"strikes_to_quarantine": 3, "quarantine_seconds": 900, "strike_window_seconds": 3600},
    "audit": {"path": "logs/audit.jsonl", "excerpt_chars": 160, "enabled": True},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class Policy:
    data: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULTS))
    source: Optional[str] = None
    base_dir: Path = field(default_factory=Path.cwd)

    @classmethod
    def load(cls, path: Optional[str | Path] = None, overrides: Optional[dict] = None) -> "Policy":
        data = copy.deepcopy(DEFAULTS)
        base_dir = Path.cwd()
        src = None
        if path:
            p = Path(path)
            data = _merge(data, yaml.safe_load(p.read_text(encoding="utf-8")) or {})
            base_dir = p.resolve().parent
            src = str(p)
        if overrides:
            data = _merge(data, overrides)
        return cls(data=data, source=src, base_dir=base_dir)

    def with_overrides(self, overrides: dict) -> "Policy":
        return Policy(data=_merge(self.data, overrides), source=self.source, base_dir=self.base_dir)

    # ------------------------------------------------------------------ accessors
    def get(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.data
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def for_origin(self, origin: str) -> "Policy":
        over = self.get("origins", origin, default=None)
        return self.with_overrides(over) if over else self

    def resolve_path(self, rel: str) -> Path:
        p = Path(rel)
        if p.is_absolute() or p.exists():
            return p
        cand = self.base_dir / rel
        if cand.exists():
            return cand
        # fall back to the repository root (one level above src/)
        repo = Path(__file__).resolve().parents[2] / rel
        return repo

    @property
    def block_threshold(self) -> float:
        return float(self.get("thresholds", "block", default=0.5))

    @property
    def tag_threshold(self) -> float:
        return float(self.get("thresholds", "tag", default=0.25))

    def anomaly_action(self, kind: str) -> str:
        table = self.get("anomalies", default={}) or {}
        return str(table.get(kind, table.get("default", "ignore")))
