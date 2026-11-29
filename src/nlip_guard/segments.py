"""Turn a canonical NLIP message into inspectable segments.

Walks the first submessage and every entry of the submessage list, applies the
format-specific extractors, normalizes every piece of text, decodes hidden payloads, and
groups pieces of the same submessage (and same decoding chain) into one segment while
remembering where each piece came from (so a finding can be localized and masked).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .extractors import Piece, extract_json, extract_submessage
from .message import ENVELOPE_FIELDS, SHADOW, SUB_FIELDS, fmt_of, submessage_views, subfmt_of
from .policy import Policy
from .textnorm import normalize
from .types import Segment


@dataclass
class SegmentedMessage:
    segments: list[Segment] = field(default_factory=list)
    anomalies: list[tuple[int, str, str, str]] = field(default_factory=list)  # (sub, kind, detail, path)
    uninspected: list[str] = field(default_factory=list)
    chars: int = 0
    truncated: bool = False
    submessages: int = 0


def _pieces_for_value(value: Any, path: str, kind: str) -> list[Piece]:
    if isinstance(value, (dict, list)):
        ex = extract_json(value, [path.lstrip("/")])
        for p in ex.pieces:
            p.kind = kind
            p.maskable = False
        return ex.pieces
    if value is None:
        return []
    return [Piece(str(value), path, kind=kind)]


def segment_message(canon: dict[str, Any], policy: Policy) -> SegmentedMessage:
    norm_cfg = policy.get("normalization", default={}) or {}
    scope = policy.get("scope", default={}) or {}
    max_chars = int(norm_cfg.get("max_total_chars", 200_000))
    nkw = dict(
        nfkc=bool(norm_cfg.get("nfkc", True)),
        invisible=bool(norm_cfg.get("strip_invisible", True)),
        tags=bool(norm_cfg.get("decode_unicode_tags", True)),
        variation_selectors=bool(norm_cfg.get("decode_variation_selectors", True)),
        confusables=bool(norm_cfg.get("fold_homoglyphs", True)),
        embedded=bool(norm_cfg.get("decode_embedded", True)),
        max_depth=int(norm_cfg.get("max_decode_depth", 2)),
    )
    out = SegmentedMessage()
    views = submessage_views(canon)
    out.submessages = len(views)
    for i, sub in enumerate(views):
        fmt = fmt_of(sub)
        subfmt = subfmt_of(sub)
        label = sub.get("label")
        pieces: list[Piece] = []
        if scope.get("inspect_labels", True) and label not in (None, ""):
            pieces.append(Piece(str(label), "/label", kind="label"))
        for k, v in sub.get(SHADOW) or []:
            pieces.extend(_pieces_for_value(v, f"/{k}#shadowed", "shadowed"))
        known = set(ENVELOPE_FIELDS if i == 0 else SUB_FIELDS)
        if scope.get("inspect_unknown_fields", True):
            for k, v in sub.items():
                if not isinstance(k, str) or k in known or (i == 0 and k == "submessages"):
                    continue
                pieces.extend(_pieces_for_value(v, f"/{k}", "unknown_field"))
        if i == 0 and sub.get("messagetype") not in (None, "") and str(sub.get("messagetype")).lower() != "control":
            pieces.append(Piece(str(sub.get("messagetype")), "/messagetype", kind="label"))
        ex = extract_submessage(sub, token_mode=str(scope.get("token_mode", "natural_language_only")))
        pieces.extend(ex.pieces)
        for kind, detail in ex.anomalies:
            out.anomalies.append((i, kind, detail, f"/{i}"))
        out.uninspected.extend(f"sub[{i}]:{u}" for u in ex.uninspected)

        # unknown / shadowed fields form their own segments (they are never the user's request)
        groups: dict[tuple, list[tuple[str, str, Piece]]] = {}
        derived: list[Segment] = []
        for pc in pieces:
            if not pc.text or not pc.text.strip():
                continue
            n = normalize(pc.text, **nkw)
            cls = "extra" if pc.kind in ("unknown_field", "shadowed") else "main"
            groups.setdefault((tuple(pc.via), cls), []).append((n.text, n.unfolded, pc))
            for decoder, hidden in n.hidden:
                derived.append(Segment(
                    text=hidden, unfolded=hidden, sub_index=i, path=pc.path, fmt=fmt, subformat=subfmt,
                    label=label, kind="decoded", via=list(pc.via) + [decoder],
                    leaf_paths=[(0, len(hidden), pc.path, pc.maskable, pc.parts)],
                ))
        for (via, _cls), items in groups.items():
            parts, uparts, leaves = [], [], []
            pos = 0
            for text, unfolded, pc in items:
                if parts:
                    pos += 1  # the "\n" separator
                start = pos
                parts.append(text)
                uparts.append(unfolded)
                pos += len(text)
                leaves.append((start, pos, pc.path, pc.maskable, pc.parts))
            kinds = {pc.kind for _, _, pc in items}
            seg = Segment(
                text="\n".join(parts), unfolded="\n".join(uparts), sub_index=i,
                path=items[0][2].path if len(items) == 1 else "/content", fmt=fmt, subformat=subfmt,
                label=label, kind=kinds.pop() if len(kinds) == 1 else "mixed", via=list(via), leaf_paths=leaves,
            )
            out.segments.append(seg)
        out.segments.extend(derived)
    total = 0
    kept = []
    for s in out.segments:
        if total + len(s.text) > max_chars:
            out.truncated = True
            remaining = max_chars - total
            if remaining > 0:
                s.text = s.text[:remaining]
                s.unfolded = s.unfolded[:remaining]
                kept.append(s)
                total += remaining
            break
        kept.append(s)
        total += len(s.text)
    if out.truncated:
        out.anomalies.append((0, "oversize", f"more than {max_chars} characters of text", "/"))
    out.segments = kept
    out.chars = total
    return out
