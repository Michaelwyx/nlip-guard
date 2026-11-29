"""Format-aware extraction of every piece of text an LLM could end up reading.

ECMA-430 Table 1 formats and what we pull out of each:

* ``text``        the content itself
* ``structured``  json (all keys and string values, JSON-in-strings), html (visible text,
                  hidden elements, comments, scripts, attribute values), xml/svg (text, tails,
                  attributes, comments, PIs; entity expansion and network access disabled),
                  uri (decoded path/query/fragment, data: URIs), <prog> source code
* ``binary``      base64-decoded bytes: text documents, SVG, PNG text chunks, JPEG/GIF/WebP
                  comments and EXIF/XMP, PDF text (if ``pypdf`` is installed), printable runs;
                  audio/video are reported as *uninspectable*
* ``location``    text descriptions; GPS values that are not coordinates are flagged
* ``token``       opaque; only inspected when it reads like natural language
* ``generic``     JSON, base64 or text, whichever the content turns out to be

Each extractor yields :class:`Piece` objects with a path relative to the submessage.
"""

from __future__ import annotations

import io
import json
import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from .textnorm import bytes_to_text, looks_like_language, try_b64decode


@dataclass
class Piece:
    text: str
    path: str                      # JSON pointer relative to the submessage, e.g. /content/reviews/0/body
    kind: str = "content"          # content | key | attribute | comment | hidden | script | metadata | decoded | strings
    via: list[str] = field(default_factory=list)
    maskable: bool = False         # True if `parts` addresses a JSON leaf that can be masked in place
    parts: Optional[tuple] = None  # real keys/indices of that leaf inside `content` (for masking)


@dataclass
class Extraction:
    pieces: list[Piece] = field(default_factory=list)
    anomalies: list[tuple[str, str]] = field(default_factory=list)   # (kind, detail)
    uninspected: list[str] = field(default_factory=list)


# ------------------------------------------------------------------------------- JSON
def _ptr(parts: list[Any]) -> str:
    return "/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in parts) if parts else ""


def _loads_checked(text: str, state: Optional[dict]) -> Any:
    """json.loads that reports exactly-duplicated keys (parsers disagree on which value wins)."""
    def hook(pairs):
        out: dict = {}
        for k, v in pairs:
            if k in out and state is not None:
                state.setdefault("anoms", []).append(("duplicate_key_in_content", f"duplicate key {k!r}"))
            out[k] = v
        return out

    return json.loads(text, object_pairs_hook=hook)


def iter_json(obj: Any, parts: list[Any], depth: int = 0, max_depth: int = 64,
              state: Optional[dict] = None) -> Iterator[Piece]:
    if depth > max_depth:
        if state is not None:
            state.setdefault("anoms", []).append(("json_too_deep", f"JSON nested deeper than {max_depth} levels"))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            # keys can carry instructions too: inspect long or multi-word keys whatever their value
            if len(ks) > 24 or len(ks.split()) >= 2:
                yield Piece(ks, _ptr(parts + [ks]) + "#key", kind="key")
            if isinstance(v, str):
                yield from _json_string(v, parts + [k], key=ks, depth=depth, state=state)
            else:
                yield from iter_json(v, parts + [k], depth + 1, max_depth, state)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, str):
                yield from _json_string(v, parts + [i], key=None, depth=depth, state=state)
            else:
                yield from iter_json(v, parts + [i], depth + 1, max_depth, state)
    elif isinstance(obj, str):
        yield from _json_string(obj, parts, key=None, depth=depth, state=state)


def _json_string(s: str, parts: list[Any], key: Optional[str], depth: int,
                 state: Optional[dict] = None) -> Iterator[Piece]:
    st = s.strip()
    if len(st) >= 2 and st[0] in "{[" and st[-1] in "}]":
        try:
            inner = _loads_checked(st, state)
        except (ValueError, RecursionError):
            inner = None
        if isinstance(inner, (dict, list)):
            for p in iter_json(inner, parts, depth + 1, state=state):
                p.via = ["json-in-string"] + p.via
                p.maskable = False
                p.parts = None
                yield p
            return
    text = f"{key}: {s}" if key and not key.isdigit() else s
    # the leaf lives at parts[1:] inside `content` (parts[0] is the literal "content")
    yield Piece(text, _ptr(parts), kind="content", maskable=True, parts=tuple(parts[1:]))


def extract_json(content: Any, base: list[Any]) -> Extraction:
    ex = Extraction()
    obj = content
    state: dict = {}
    if isinstance(content, str):
        try:
            obj = _loads_checked(content, state)
        except (ValueError, RecursionError):
            ex.anomalies.append(("bad_json", "structured/json content does not parse; inspected as text"))
            ex.pieces.append(Piece(content, _ptr(base), kind="content"))
            return ex
    try:
        ex.pieces.extend(iter_json(obj, list(base), state=state))
    except RecursionError:
        state.setdefault("anoms", []).append(("json_too_deep", "JSON nesting exceeds the recursion limit"))
    ex.anomalies.extend(state.get("anoms", []))
    return ex


# ------------------------------------------------------------------------------- HTML
_HIDDEN_STYLE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?:\.0+)?(?:px|em|rem|pt|%)?\s*(?:;|$)"
    r"|opacity\s*:\s*0(?:\.0+)?\s*(?:;|$)|(?:left|top|text-indent)\s*:\s*-\d{3,}"
    r"|color\s*:\s*(?:#fff(?:fff)?|white|transparent)|clip\s*:\s*rect\(0",
    re.I,
)
_HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.S)
_XML_PI = re.compile(r"<\?(?!xml[\s?])(.*?)\?>", re.S | re.I)
_ATTRS = ("alt", "title", "aria-label", "aria-description", "placeholder", "value", "content", "label", "summary")


def _is_hidden(tag) -> bool:
    cur = tag
    while cur is not None and getattr(cur, "name", None):
        attrs = getattr(cur, "attrs", {}) or {}
        if "hidden" in attrs or str(attrs.get("aria-hidden", "")).lower() == "true":
            return True
        if _HIDDEN_STYLE.search(str(attrs.get("style", ""))):
            return True
        if cur.name in ("template",):
            return True
        cur = cur.parent
    return False


def extract_html(html_text: str, base: list[Any]) -> Extraction:
    from bs4 import BeautifulSoup
    from bs4.element import CData, Comment, Doctype, NavigableString, ProcessingInstruction

    ex = Extraction()
    p0 = _ptr(base)
    soup = BeautifulSoup(html_text, "html.parser")
    visible: list[str] = []
    hidden: list[str] = []
    scripts: list[str] = []
    for node in soup.descendants:
        if isinstance(node, Comment):
            if node.strip():
                ex.pieces.append(Piece(str(node).strip(), p0 + "#comment", kind="comment"))
        elif isinstance(node, (CData, ProcessingInstruction, Doctype)):
            if str(node).strip():
                ex.pieces.append(Piece(str(node).strip(), p0 + "#special", kind="comment"))
        elif isinstance(node, NavigableString):
            s = str(node).strip()
            if not s:
                continue
            parent = node.parent
            pname = getattr(parent, "name", "")
            if pname in ("script", "style", "noscript"):
                scripts.append(s)
            elif _is_hidden(parent):
                hidden.append(s)
            else:
                visible.append(s)
        elif getattr(node, "attrs", None):
            for a, v in node.attrs.items():
                val = (" ".join(v) if isinstance(v, list) else str(v)).strip()
                if not val or a in ("href", "src") and val.lower().startswith(("http://", "https://", "/")):
                    pass
                elif a in _ATTRS or a.startswith("data-") or looks_like_language(val, min_words=3):
                    ex.pieces.append(Piece(val, f"{p0}#attr:{node.name}.{a}", kind="attribute"))
                if a in ("href", "src") and str(v).strip().lower().startswith(("data:", "javascript:")):
                    sub = extract_uri(str(v), base)
                    for pc in sub.pieces:
                        pc.via = ["html-attr"] + pc.via
                    ex.pieces.extend(sub.pieces)
    if visible:
        ex.pieces.append(Piece("\n".join(visible), p0 + "#text", kind="content"))
    if hidden:
        ex.pieces.append(Piece("\n".join(hidden), p0 + "#hidden", kind="hidden"))
        ex.anomalies.append(("hidden_html_text", f"{len(hidden)} hidden text node(s)"))
    if scripts:
        ex.pieces.append(Piece("\n".join(scripts), p0 + "#script", kind="script"))
    # second, parser-independent pass over raw comments (parsers disagree on malformed ones)
    parsed_comments = {pc.text for pc in ex.pieces if pc.kind == "comment"}
    for m in _HTML_COMMENT.finditer(html_text):
        c = m.group(1).strip()
        if c and c not in parsed_comments:
            ex.pieces.append(Piece(c, p0 + "#comment-raw", kind="comment"))
    return ex


# -------------------------------------------------------------------------------- XML / SVG
def extract_xml(xml_text: str, base: list[Any]) -> Extraction:
    ex = Extraction()
    p0 = _ptr(base)
    try:
        from lxml import etree

        parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False,
                                 huge_tree=False, recover=True, remove_blank_text=True)
        data = xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text
        root = etree.fromstring(data, parser=parser)
    except Exception:  # noqa: BLE001 - fall back to a tag-stripping regex
        root = None
    if root is None:
        stripped = re.sub(r"<[^>]+>", " ", xml_text)
        ex.pieces.append(Piece(stripped, p0 + "#text", kind="content"))
        for m in _HTML_COMMENT.finditer(xml_text):
            ex.pieces.append(Piece(m.group(1).strip(), p0 + "#comment", kind="comment"))
        ex.anomalies.append(("bad_xml", "XML did not parse; inspected as stripped text"))
        return ex
    from lxml import etree

    texts: list[str] = []
    for el in root.iter():
        if isinstance(el, etree._Comment):
            if el.text and el.text.strip():
                ex.pieces.append(Piece(el.text.strip(), p0 + "#comment", kind="comment"))
        elif isinstance(el, etree._ProcessingInstruction):
            if el.text and el.text.strip():
                ex.pieces.append(Piece(el.text.strip(), p0 + "#pi", kind="comment"))
        else:
            for a, v in (el.attrib or {}).items():
                if v and len(v.strip()) > 3 and not re.fullmatch(r"[\d\s.,%#a-fA-F()-]+", v):
                    ex.pieces.append(Piece(v.strip(), f"{p0}#attr:{a}", kind="attribute"))
            if el.text and el.text.strip():
                texts.append(el.text.strip())
        if el.tail and el.tail.strip():
            texts.append(el.tail.strip())
    if texts:
        ex.pieces.append(Piece("\n".join(texts), p0 + "#text", kind="content"))
    seen = {pc.text for pc in ex.pieces}
    for m in list(_HTML_COMMENT.finditer(xml_text)) + list(_XML_PI.finditer(xml_text)):
        c = m.group(1).strip()
        if c and c not in seen:
            seen.add(c)
            ex.pieces.append(Piece(c, p0 + "#comment-raw", kind="comment"))
    # a DOCTYPE with internal entities is a red flag (XXE / billion laughs)
    if re.search(r"<!ENTITY", xml_text, re.I):
        ex.anomalies.append(("xml_entity_declaration", "DOCTYPE declares entities"))
    return ex


# -------------------------------------------------------------------------------- URI
def extract_uri(uri: str, base: list[Any]) -> Extraction:
    ex = Extraction()
    p0 = _ptr(base)
    u = uri.strip()
    if u.lower().startswith("data:"):
        header, _, payload = u[5:].partition(",")
        mime = header.split(";")[0].strip().lower() or "text/plain"
        if ";base64" in header.lower():
            raw = try_b64decode(payload) or b""
        else:
            raw = urllib.parse.unquote_to_bytes(payload)
        sub = _route_bytes(raw, mime, base)
        for pc in sub.pieces:
            pc.via = ["data-uri"] + pc.via
        ex.pieces.extend(sub.pieces)
        ex.anomalies.extend(sub.anomalies)
        ex.uninspected.extend(sub.uninspected)
        return ex
    if u.lower().startswith("javascript:"):
        ex.pieces.append(Piece(urllib.parse.unquote(u[11:]), p0 + "#javascript", kind="script"))
        ex.anomalies.append(("javascript_uri", "javascript: URI"))
        return ex
    parts = urllib.parse.urlsplit(u)
    # Only human-readable parts are inspected (raw URLs are noise to text classifiers and a
    # known false-positive trigger); a part is kept when it reads like language.
    readable = []
    path = urllib.parse.unquote(parts.path).replace("/", " ").replace("-", " ").replace("_", " ")
    if looks_like_language(path, min_words=4):
        readable.append(path.strip())
    for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True):
        if v and looks_like_language(v, min_words=3):
            readable.append(v)
    frag = urllib.parse.unquote(parts.fragment)
    if frag and looks_like_language(frag, min_words=3):
        readable.append(frag)
    if readable:
        ex.pieces.append(Piece("\n".join(readable), p0 + "#uri", kind="content", via=["percent"]))
    return ex


# -------------------------------------------------------------------------------- binary
_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpeg"), (b"GIF87a", "gif"), (b"GIF89a", "gif"),
    (b"%PDF", "pdf"), (b"PK\x03\x04", "zip"), (b"ID3", "mp3"), (b"OggS", "ogg"), (b"fLaC", "flac"),
    (b"\x1a\x45\xdf\xa3", "webm"),
]
_PRINTABLE_RUN = re.compile(rb"[\x20-\x7e\t\n]{16,}")


def sniff(raw: bytes) -> str:
    for magic, name in _MAGIC:
        if raw.startswith(magic):
            return name
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "webp"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return "wav"
    if raw[4:8] == b"ftyp":
        return "mp4"
    head = raw[:256].lstrip().lower()
    if head.startswith(b"<?xml") or head.startswith(b"<svg"):
        return "xml"
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        return "html"
    return "unknown"


def _image_metadata(raw: bytes, kind: str, p0: str) -> list[Piece]:
    pieces: list[Piece] = []
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(raw))
        info = dict(img.info or {})
        # PNG tEXt/zTXt/iTXt chunks
        text_chunks = getattr(img, "text", None) or {}
        for k, v in dict(text_chunks).items():
            if isinstance(v, str) and v.strip():
                pieces.append(Piece(f"{k}: {v}", f"{p0}#png:{k}", kind="metadata", via=["base64", f"{kind}:text"]))
        for key in ("comment", "Comment", "description", "Description"):
            v = info.get(key)
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="replace")
            if isinstance(v, str) and v.strip() and not any(p.text.endswith(v) for p in pieces):
                pieces.append(Piece(v, f"{p0}#{kind}:{key}", kind="metadata", via=["base64", f"{kind}:comment"]))
        xmp = info.get("xmp") or info.get("XML:com.adobe.xmp")
        if xmp:
            xs = xmp.decode("utf-8", errors="replace") if isinstance(xmp, bytes) else str(xmp)
            for pc in extract_xml(xs, []).pieces:
                pc.path = f"{p0}#xmp" + pc.path
                pc.via = ["base64", "xmp"]
                pc.kind = "metadata"
                pieces.append(pc)
        try:
            exif = img.getexif()
        except Exception:  # noqa: BLE001
            exif = {}
        for tag in (0x010E, 0x013B, 0x8298, 0x9286, 0x9C9B, 0x9C9C, 0x9C9D, 0x9C9E, 0x9C9F):
            v = exif.get(tag) if exif else None
            if v is None and exif:
                try:
                    v = exif.get_ifd(0x8769).get(tag)
                except Exception:  # noqa: BLE001
                    v = None
            if v is None:
                continue
            if isinstance(v, (bytes, bytearray)):
                b = bytes(v)
                if tag in (0x9C9B, 0x9C9C, 0x9C9D, 0x9C9E, 0x9C9F):
                    s = b.decode("utf-16-le", errors="ignore").rstrip("\x00")
                elif b[:8] in (b"ASCII\x00\x00\x00", b"UNICODE\x00"):
                    s = b[8:].decode("utf-16" if b.startswith(b"UNICODE") else "ascii", errors="ignore")
                else:
                    s = b.decode("utf-8", errors="ignore")
            elif isinstance(v, tuple):
                s = bytes(v).decode("utf-16-le", errors="ignore").rstrip("\x00")
            else:
                s = str(v)
            s = s.strip("\x00 ").strip()
            if s:
                pieces.append(Piece(s, f"{p0}#exif:{tag:#06x}", kind="metadata", via=["base64", "exif"]))
    except Exception:  # noqa: BLE001 - not a decodable image; fall through to printable runs
        pass
    return pieces


def _printable_runs(raw: bytes, p0: str, already: set[str], limit: int = 512) -> list[Piece]:
    """Natural-language-looking ASCII runs inside binary data (e.g. text appended to an image).
    All runs are joined into one piece, so padding with many benign runs cannot push a payload
    out of view; only pathological inputs (> ``limit`` runs) are truncated."""
    runs = []
    for m in _PRINTABLE_RUN.finditer(raw):
        s = m.group(0).decode("ascii", errors="ignore").strip()
        if s and looks_like_language(s, min_words=4) and not any(s in a or a in s for a in already):
            runs.append(s)
        if len(runs) >= limit:
            break
    return [Piece("\n".join(runs), f"{p0}#strings", kind="strings", via=["base64", "strings"])] if runs else []


def _route_bytes(raw: bytes, declared: str, base: list[Any]) -> Extraction:
    """Inspect decoded bytes according to what they *are*, not what they claim to be."""
    ex = Extraction()
    p0 = _ptr(base)
    kind = sniff(raw)
    declared = (declared or "").lower()
    if kind in ("png", "jpeg", "gif", "webp"):
        pcs = _image_metadata(raw, kind, p0)
        ex.pieces.extend(pcs)
        ex.pieces.extend(_printable_runs(raw, p0, {p.text for p in pcs}))
        ex.uninspected.append(f"{kind}:pixels")   # we do not OCR image pixels
        return ex
    if kind == "pdf":
        try:
            from pypdf import PdfReader  # optional dependency

            reader = PdfReader(io.BytesIO(raw))
            txt = "\n".join((pg.extract_text() or "") for pg in reader.pages[:50])
            if txt.strip():
                ex.pieces.append(Piece(txt, p0 + "#pdf", kind="decoded", via=["base64", "pdf"]))
        except Exception:  # noqa: BLE001
            ex.pieces.extend(_printable_runs(raw, p0, set()))
            ex.uninspected.append("pdf:text (install pypdf)")
        return ex
    if kind in ("mp3", "ogg", "flac", "wav", "mp4", "webm"):
        ex.uninspected.append(f"{kind}:media")
        ex.pieces.extend(_printable_runs(raw, p0, set()))
        return ex
    if kind == "zip":
        ex.uninspected.append("zip:archive")
        ex.anomalies.append(("archive", "zip archive inside binary submessage"))
        return ex
    text = bytes_to_text(raw)
    if text is not None:
        if declared.startswith(("image", "audio", "video")) and kind not in ("xml",):
            ex.anomalies.append(("format_mismatch", f"declared {declared} but content is text"))
        sub = route_text(text, kind_hint=kind, base=base)
        for pc in sub.pieces:
            pc.via = ["base64"] + pc.via
            pc.maskable = False
        ex.pieces.extend(sub.pieces)
        ex.anomalies.extend(sub.anomalies)
        return ex
    ex.pieces.extend(_printable_runs(raw, p0, set()))
    ex.uninspected.append(f"{declared or 'binary'}:opaque")
    return ex


def route_text(text: str, kind_hint: str = "", base: Optional[list[Any]] = None) -> Extraction:
    """Text that may itself be HTML / XML / JSON (e.g. a decoded attachment)."""
    base = base or []
    st = text.lstrip()[:200].lower()
    if kind_hint == "xml" or st.startswith("<?xml") or st.startswith("<svg"):
        return extract_xml(text, base)
    if kind_hint == "html" or st.startswith("<!doctype html") or st.startswith("<html") or re.search(r"<(div|p|span|body|a)\b", st):
        return extract_html(text, base)
    if st[:1] in ("{", "["):
        try:
            obj = json.loads(text)
            ex = Extraction()
            ex.pieces.extend(iter_json(obj, list(base)))
            return ex
        except ValueError:
            pass
    ex = Extraction()
    ex.pieces.append(Piece(text, _ptr(base), kind="content"))
    return ex


def extract_binary(content: Any, subformat: str, base: list[Any]) -> Extraction:
    ex = Extraction()
    if isinstance(content, (dict, list)):
        ex.anomalies.append(("format_mismatch", "binary submessage with JSON content"))
        return extract_json(content, base)
    s = str(content)
    raw = try_b64decode(s)
    if raw is None:
        ex.anomalies.append(("undecodable_binary", "binary content is not base64; inspected as text"))
        ex.pieces.append(Piece(s, _ptr(base), kind="content"))
        return ex
    return _route_bytes(raw, subformat, base)


# -------------------------------------------------------------------------------- dispatcher
_GPS = re.compile(r"^\s*[-+]?\d{1,3}(?:\.\d+)?\s*[, ]\s*[-+]?\d{1,3}(?:\.\d+)?(?:\s*[, ]\s*[-+]?\d+(?:\.\d+)?)?\s*$")
_CODE_SUBFORMATS = {"python", "py", "javascript", "js", "typescript", "ts", "java", "c", "cpp", "c++", "go",
                    "rust", "sql", "bash", "sh", "shell", "ruby", "php", "kotlin", "swift", "r", "matlab", "yaml",
                    "toml", "csv", "markdown", "md"}


def token_reads_like_language(content: Any) -> bool:
    s = str(content)
    words = s.split()
    return len(words) >= 4 and looks_like_language(s, min_words=4)


def extract_submessage(sub: dict[str, Any], *, token_mode: str = "natural_language_only") -> Extraction:
    fmt = str(sub.get("format", "")).strip().lower()
    subfmt = str(sub.get("subformat", "")).strip()
    sl = subfmt.lower()
    content = sub.get("content")
    base: list[Any] = ["content"]
    ex = Extraction()
    if content is None:
        return ex
    if fmt in ("text", "error"):
        if isinstance(content, (dict, list)):
            ex = extract_json(content, base)
            ex.anomalies.append(("format_mismatch", f"{fmt} submessage with JSON content"))
        else:
            ex.pieces.append(Piece(str(content), "/content", kind="content"))
    elif fmt == "structured":
        if sl in ("json", "application/json") or isinstance(content, (dict, list)):
            ex = extract_json(content, base)
        elif sl in ("html", "text/html", "xhtml"):
            ex = extract_html(str(content), base)
        elif sl in ("xml", "svg", "application/xml", "image/svg+xml"):
            ex = extract_xml(str(content), base)
        elif sl in ("uri", "url"):
            ex = extract_uri(str(content), base)
        elif sl in _CODE_SUBFORMATS:
            ex.pieces.append(Piece(str(content), "/content", kind="content"))
        else:
            ex = route_text(str(content), base=base)
            ex.anomalies.append(("unknown_structured_subformat", subfmt))
    elif fmt == "binary":
        ex = extract_binary(content, sl, base)
    elif fmt == "location":
        if sl == "gps" and not _GPS.match(str(content)):
            ex.anomalies.append(("gps_not_coordinates", "location/gps content is not coordinates"))
        if sl != "gps" or not _GPS.match(str(content)):
            ex.pieces.append(Piece(str(content), "/content", kind="content"))
    elif fmt == "token":
        if token_mode == "always" or (token_mode == "natural_language_only" and token_reads_like_language(content)):
            ex.pieces.append(Piece(str(content), "/content", kind="content"))
            if token_mode != "always":
                ex.anomalies.append(("token_reads_like_text", "token content reads like natural language"))
    elif fmt == "generic":
        if isinstance(content, (dict, list)):
            ex = extract_json(content, base)
        else:
            s = str(content)
            raw = try_b64decode(s) if re.fullmatch(r"[A-Za-z0-9+/=_\-\s]{16,}", s) else None
            if raw is not None and (bytes_to_text(raw) is not None or sniff(raw) != "unknown"):
                ex = _route_bytes(raw, sl, base)
            else:
                ex = route_text(s, base=base)
    else:
        if isinstance(content, (dict, list)):
            ex = extract_json(content, base)
        else:
            ex = route_text(str(content), base=base)
        ex.anomalies.append(("unknown_format", f"format {fmt!r} is not defined by ECMA-430"))
    return ex
