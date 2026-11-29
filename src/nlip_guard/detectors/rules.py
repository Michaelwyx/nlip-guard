"""Rule-based detector: weighted regular expressions + policy-supplied sensitive terms.

Cheap (microseconds per segment), explainable, and language-extensible. Rules are loaded
from a YAML file (``rules/default.yaml``) so new rules need no code changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import yaml


@dataclass
class Rule:
    id: str
    weight: float
    patterns: list[re.Pattern]
    description: str = ""


@dataclass
class RuleHit:
    score: float = 0.0
    rules: list[str] = field(default_factory=list)
    spans: list[tuple[int, int, str]] = field(default_factory=list)   # (start, end, rule id)


def load_rules(path: str | Path) -> list[Rule]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    rules = []
    for r in data.get("rules", []):
        pats = [re.compile(p) for p in r.get("patterns", [])]
        rules.append(Rule(id=r["id"], weight=float(r.get("weight", 0.5)), patterns=pats,
                          description=r.get("description", "")))
    return rules


class RulesDetector:
    name = "rules"

    def __init__(self, rules: Iterable[Rule], sensitive_terms: Optional[Iterable[str]] = None,
                 sensitive_weight: float = 0.5):
        self.rules = list(rules)
        terms = [t for t in (sensitive_terms or []) if t]
        self.sensitive_weight = float(sensitive_weight)
        if terms:
            alt = "|".join(sorted((re.escape(t) for t in terms), key=len, reverse=True))
            # tool names like update_shipping_address: match with _ or space or camelCase variants
            flex = alt.replace("_", "[_ ]?")
            self._sensitive = re.compile(rf"(?i)(?<![A-Za-z0-9]){flex}(?![A-Za-z0-9])")
        else:
            self._sensitive = None

    @classmethod
    def from_file(cls, path: str | Path, sensitive_terms=None, sensitive_weight: float = 0.5) -> "RulesDetector":
        return cls(load_rules(path), sensitive_terms, sensitive_weight)

    def score(self, *views: str) -> RuleHit:
        """Score one segment; several *views* of the same text may be given (max is kept per rule)."""
        hit = RuleHit()
        remaining = 1.0
        for rule in self.rules:
            matched = False
            for view in views:
                for pat in rule.patterns:
                    # every occurrence is recorded: the guard masks all fields a rule fires in
                    for m in pat.finditer(view):
                        hit.spans.append((m.start(), m.end(), rule.id))
                        matched = True
                        if len(hit.spans) >= 256:
                            break
                if matched:
                    break
            if matched:
                hit.rules.append(rule.id)
                remaining *= 1.0 - rule.weight
        if self._sensitive is not None:
            for view in views:
                ms = list(self._sensitive.finditer(view))[:64]
                if ms:
                    hit.rules.append(f"policy.sensitive_term:{ms[0].group(0)}")
                    hit.spans.extend((m.start(), m.end(), "policy.sensitive_term") for m in ms)
                    remaining *= 1.0 - self.sensitive_weight
                    break
        hit.score = 1.0 - remaining
        return hit
