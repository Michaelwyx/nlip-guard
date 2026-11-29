"""Canonicalization of NLIP messages (ECMA-430 Clause 5).

ECMA-430 says capitalization of field names and values is not relevant, that a message
is a first submessage (MessageType?, Format, Subformat, Content) plus an optional ordered
list of submessages (Label?, Format, Subformat, Content), and that order is significant.

Implementations disagree on details: the reference ``nlip_sdk`` only accepts lowercase
keys and silently drops unknown fields, while another agent stack might read ``Content``
instead of ``content``. A guard that parses differently from the agent it protects can be
bypassed (a *parser differential*). We therefore canonicalize before we inspect:

* field names are lower-cased;
* two keys that differ only in case, or an exactly repeated key, are an ambiguity and are
  reported as an anomaly (the default policy blocks such messages);
* unknown envelope fields are kept (and inspected) but reported.

The guard inspects, and forwards, the canonical form, so the agent sees exactly what was
inspected.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Iterable, Optional

ENVELOPE_FIELDS = ("messagetype", "format", "subformat", "content", "label", "submessages")
SUB_FIELDS = ("format", "subformat", "content", "label")
# Values shadowed by a case-conflicting key are kept under a *non-string* key, which no JSON
# input can produce (so an attacker cannot forge or break it). Removed again by rebuild().
SHADOW = ("__nlip_guard_shadowed__",)


class Anomaly(dict):
    """A structural problem found while canonicalizing (kind, path, detail)."""

    def __init__(self, kind: str, path: str, detail: str = ""):
        super().__init__(kind=kind, path=path, detail=detail)


def _pairs_hook_factory(anomalies: list[Anomaly]):
    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                # parsers disagree on which value wins (first vs last): an ambiguity an attacker
                # can use to show the guard one value and the agent another
                first = out[k]
                excerpt = first if isinstance(first, str) else json.dumps(first)[:80]
                anomalies.append(Anomaly("duplicate_key", k, f"exact duplicate JSON key; shadowed value: {excerpt[:80]}"))
            out[k] = v
        return out

    return hook


def parse_raw(body: bytes | str) -> tuple[dict[str, Any], list[Anomaly]]:
    """Parse a raw NLIP JSON body, detecting exactly-duplicated keys at any depth."""
    anomalies: list[Anomaly] = []
    if isinstance(body, bytes):
        body = body.decode("utf-8", errors="replace")
    data = json.loads(body, object_pairs_hook=_pairs_hook_factory(anomalies))
    if not isinstance(data, dict):
        raise ValueError("an NLIP message must be a JSON object")
    return data, anomalies


def to_plain_dict(msg: Any) -> dict[str, Any]:
    """Accept a dict, a JSON string/bytes, or a pydantic NLIP_Message and return a dict."""
    if isinstance(msg, dict):
        return msg
    if isinstance(msg, (str, bytes)):
        return parse_raw(msg)[0]
    if hasattr(msg, "model_dump"):
        return msg.model_dump(mode="json", exclude_none=True)
    if hasattr(msg, "dict"):
        return msg.dict(exclude_none=True)
    raise TypeError(f"cannot interpret {type(msg)!r} as an NLIP message")


def _lower_keys(obj: dict[str, Any], path: str, anomalies: list[Anomaly], known: Iterable[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    known = set(known)
    for k, v in obj.items():
        lk = k.lower() if isinstance(k, str) else str(k)
        if lk in out:
            if out[lk] != v:
                anomalies.append(Anomaly("case_conflict", f"{path}/{lk}", f"keys differing only in case: {k!r}"))
                out.setdefault(SHADOW, []).append((str(k), v))
                continue
            anomalies.append(Anomaly("case_duplicate", f"{path}/{lk}", f"redundant key {k!r}"))
            continue
        if lk not in known:
            anomalies.append(Anomaly("unknown_field", f"{path}/{lk}", f"field {k!r} is not defined by ECMA-430"))
        out[lk] = v
    return out


def canonicalize(msg: Any) -> tuple[dict[str, Any], list[Anomaly]]:
    """Return (canonical message, anomalies). Never raises on odd-but-JSON input."""
    anomalies: list[Anomaly] = []
    if isinstance(msg, (bytes, str)):
        raw, parse_anoms = parse_raw(msg)
        anomalies.extend(parse_anoms)
    else:
        raw = to_plain_dict(msg)
    env = _lower_keys(raw, "", anomalies, ENVELOPE_FIELDS)
    for req in ("format", "subformat", "content"):
        if req not in env:
            anomalies.append(Anomaly("missing_field", f"/{req}", "required by ECMA-430 5.1"))
    subs = env.get("submessages")
    if subs is not None:
        if not isinstance(subs, list):
            anomalies.append(Anomaly("bad_submessages", "/submessages", "must be an array"))
            subs = [subs] if isinstance(subs, dict) else []
        canon_subs = []
        for i, s in enumerate(subs):
            if not isinstance(s, dict):
                anomalies.append(Anomaly("bad_submessage", f"/submessages/{i}", "must be an object"))
                s = {"format": "generic", "subformat": "unknown", "content": s}
            cs = _lower_keys(s, f"/submessages/{i}", anomalies, SUB_FIELDS)
            if "messagetype" in cs or "submessages" in cs:
                anomalies.append(Anomaly("nested_envelope", f"/submessages/{i}", "submessage carries envelope-only fields"))
            for req in ("format", "subformat", "content"):
                if req not in cs:
                    anomalies.append(Anomaly("missing_field", f"/submessages/{i}/{req}", "required by ECMA-430 5.2"))
            canon_subs.append(cs)
        env["submessages"] = canon_subs
    return env, anomalies


def submessage_views(canon: dict[str, Any]) -> list[dict[str, Any]]:
    """List of submessages with index 0 = first submessage (the envelope without its list)."""
    first = {k: v for k, v in canon.items() if k != "submessages"}
    return [first] + list(canon.get("submessages") or [])


def fmt_of(sub: dict[str, Any]) -> str:
    f = sub.get("format")
    return str(f).strip().lower() if f is not None else ""


def subfmt_of(sub: dict[str, Any]) -> str:
    f = sub.get("subformat")
    return str(f).strip() if f is not None else ""


def is_token(sub: dict[str, Any]) -> bool:
    return fmt_of(sub) == "token"


def is_reserved_token(sub: dict[str, Any]) -> bool:
    """Token submessages ECMA-430 6.2 says must be echoed back unchanged.

    The standard reserves the prefixes ``authentication`` and ``conversation``; the
    reference SDK uses ``authorization`` — we accept all three.
    """
    if not is_token(sub):
        return False
    sf = subfmt_of(sub).lower()
    return sf.startswith(("authentication", "authorization", "conversation"))


def json_pointer(parts: Iterable[Any]) -> str:
    out = []
    for p in parts:
        s = str(p).replace("~", "~0").replace("/", "~1")
        out.append(s)
    return "/" + "/".join(out) if out else ""


def _walk_set(obj: Any, parts: tuple | list, value: Any) -> bool:
    """Set obj[parts[0]][parts[1]]... = value. ``parts`` are the real keys / list indices
    (no string pointer round-trip, so keys containing "/", "~", "#" or "" are handled)."""
    if not parts:
        return False
    cur = obj
    for p in list(parts)[:-1]:
        if isinstance(cur, list) and isinstance(p, int) and 0 <= p < len(cur):
            cur = cur[p]
        elif isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return False
    last = parts[-1]
    if isinstance(cur, list) and isinstance(last, int) and 0 <= last < len(cur):
        cur[last] = value
        return True
    if isinstance(cur, dict) and last in cur:
        cur[last] = value
        return True
    return False


def rebuild(
    canon: dict[str, Any],
    drop: Iterable[int] = (),
    replace_content: Optional[dict[int, Any]] = None,
    set_paths: Optional[dict[tuple[int, tuple], Any]] = None,
    append: Iterable[dict[str, Any]] = (),
    failed: Optional[list] = None,
) -> dict[str, Any]:
    """Build an outgoing message from the canonical one.

    * ``drop``: submessage indices (>=1) to remove. Index 0 (the first submessage) cannot be
      dropped; use ``replace_content`` instead.
    * ``replace_content``: {sub_index: new content}.
    * ``set_paths``: {(sub_index, key_path_tuple): new value} for in-place masking of structured
      (JSON) content; the path is the tuple of keys/indices inside ``content``.
    * ``append``: extra submessages (e.g. the guard's report) added at the end.
    * ``failed``: if given, receives the (sub_index, path) edits that could not be applied, so the
      caller can fall back to dropping (a mask that silently did nothing must not count).
    """
    out = copy.deepcopy(canon)
    out.pop(SHADOW, None)
    subs = out.get("submessages") or []
    views = [out] + subs
    for (idx, parts), value in (set_paths or {}).items():
        ok = False
        if 0 <= idx < len(views):
            content = views[idx].get("content")
            if isinstance(content, str):
                # JSON delivered as a string: parse, patch, re-serialize
                try:
                    parsed = json.loads(content)
                except (ValueError, TypeError, RecursionError):
                    parsed = None
                if parsed is not None and _walk_set(parsed, parts, value):
                    views[idx]["content"] = json.dumps(parsed, ensure_ascii=False)
                    ok = True
            elif content is not None:
                ok = _walk_set(content, parts, value)
        if not ok and failed is not None:
            failed.append((idx, parts))
    for idx, new in (replace_content or {}).items():
        if 0 <= idx < len(views):
            views[idx]["content"] = new
    drop = {i for i in drop if i >= 1}
    new_subs = [s for i, s in enumerate(subs, start=1) if i not in drop]
    for s in new_subs:
        s.pop(SHADOW, None)
    new_subs.extend(append)
    if new_subs:
        out["submessages"] = new_subs
    else:
        out.pop("submessages", None)
    return out
