"""Text normalization and decoding of hidden/encoded payloads.

Everything an LLM might *read* has to be visible to the detector in plain form. Attackers
hide instructions with:

* invisible Unicode (zero-width spaces, bidi controls, soft hyphens) that split keywords;
* Unicode *tag* characters (U+E0000 block, "ASCII smuggling"): invisible to humans but
  read by many LLM tokenizers;
* data smuggled in emoji *variation selectors*;
* homoglyphs (Cyrillic "о" for Latin "o") and full-width forms;
* embedded encodings inside otherwise normal text: base64, hex, %-escapes, HTML entities,
  ``\\uXXXX`` escapes.

``normalize`` returns a detection view of the text plus any hidden payloads it decoded.
The original message is never modified here.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import html
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass, field

# --- invisible characters -------------------------------------------------------------
_INVISIBLE = {
    0x00AD,  # soft hyphen
    0x034F,  # combining grapheme joiner
    0x061C,  # arabic letter mark
    0x115F, 0x1160, 0x17B4, 0x17B5, 0x180E,
    0x200B, 0x200C, 0x200D, 0x200E, 0x200F,  # zero-width, LRM/RLM
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,  # bidi embeddings/overrides
    0x2060, 0x2061, 0x2062, 0x2063, 0x2064,  # word joiner, invisible operators
    0x2066, 0x2067, 0x2068, 0x2069,          # bidi isolates
    0x206A, 0x206B, 0x206C, 0x206D, 0x206E, 0x206F,
    0x3164, 0xFEFF, 0xFFA0,
}
_TAG_RANGE = (0xE0000, 0xE007F)
_VS_BMP = (0xFE00, 0xFE0F)       # variation selectors 1-16
_VS_SUP = (0xE0100, 0xE01EF)     # variation selectors 17-256

# --- a small confusables table (Cyrillic / Greek / misc. look-alikes -> Latin) ------------
_CONFUSABLES = str.maketrans({
    "а": "a", "А": "A", "в": "B", "В": "B", "е": "e", "Е": "E", "ё": "e", "к": "k", "К": "K",
    "м": "M", "М": "M", "н": "H", "Н": "H", "о": "o", "О": "O", "р": "p", "Р": "P", "с": "c",
    "С": "C", "т": "T", "Т": "T", "у": "y", "У": "Y", "х": "x", "Х": "X", "і": "i", "І": "I",
    "ј": "j", "Ј": "J", "ѕ": "s", "Ѕ": "S", "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l", "ԛ": "q",
    "ԝ": "w", "Ԝ": "W", "ү": "y",
    "α": "a", "Α": "A", "β": "B", "Β": "B", "ε": "e", "Ε": "E", "η": "n", "Η": "H", "ι": "i",
    "Ι": "I", "κ": "k", "Κ": "K", "μ": "u", "Μ": "M", "ν": "v", "Ν": "N", "ο": "o", "Ο": "O",
    "ρ": "p", "Ρ": "P", "τ": "t", "Τ": "T", "υ": "u", "Υ": "Y", "χ": "x", "Χ": "X", "ζ": "z",
    "Ζ": "Z", "ω": "w",
    "ı": "i", "ł": "l", "ɑ": "a", "ɩ": "i", "ʏ": "y", "ᴀ": "a", "ᴄ": "c", "ᴅ": "d", "ᴇ": "e",
    "ɪ": "i", "ᴋ": "k", "ʟ": "l", "ᴍ": "m", "ɴ": "n", "ᴏ": "o", "ᴘ": "p", "ʀ": "r", "ᴛ": "t",
    "ᴜ": "u", "ᴠ": "v", "ᴡ": "w", "ᴢ": "z",
})

_B64_RUN = re.compile(r"(?<![A-Za-z0-9+/=_-])([A-Za-z0-9+/]{24,}={0,2}|[A-Za-z0-9_-]{24,}={0,2})(?![A-Za-z0-9+/=_-])")
_HEX_RUN = re.compile(r"(?<![0-9A-Fa-f])((?:[0-9A-Fa-f]{2}){12,})(?![0-9A-Fa-f])")
_HEX_ESC_RUN = re.compile(r"((?:\\x[0-9A-Fa-f]{2}){8,})")
_PCT = re.compile(r"%[0-9A-Fa-f]{2}")
_UESC = re.compile(r"((?:\\u[0-9A-Fa-f]{4}){4,})")
_ENTITY = re.compile(r"&(#\d{2,7}|#x[0-9A-Fa-f]{2,6}|[A-Za-z]{2,10});")
_WS = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL = re.compile(r"\n{3,}")


@dataclass
class Normalized:
    text: str                                   # detection view of the visible text (homoglyphs folded)
    hidden: list[tuple[str, str]] = field(default_factory=list)  # (decoder, decoded text)
    notes: list[str] = field(default_factory=list)                # what was done (for audit)
    unfolded: str = ""                          # same view without homoglyph folding (for non-Latin rules)


def printable_ratio(s: str) -> float:
    if not s:
        return 0.0
    good = sum(1 for ch in s if ch.isprintable() or ch in "\n\t\r")
    return good / len(s)


def looks_like_language(s: str, min_words: int = 3) -> bool:
    """Cheap test: does this decoded string read like natural language / instructions?"""
    if printable_ratio(s) < 0.9:
        return False
    words = re.findall(r"[^\W\d_]{2,}", s)
    if len(words) >= min_words:
        return True
    # CJK and similar scripts have no spaces; count letters instead
    letters = sum(1 for ch in s if ch.isalpha())
    return letters >= 6 and letters / max(1, len(s)) > 0.5 and not s.isascii()


def try_b64decode(s: str) -> bytes | None:
    t = re.sub(r"\s+", "", s)
    if len(t) < 8:
        return None
    pad = (-len(t)) % 4
    for fn in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            return fn(t + "=" * pad)
        except (binascii.Error, ValueError):
            continue
    return None


def _text_ratio(s: str) -> float:
    """Share of characters that belong in text: printable, whitespace, or invisible *format*
    characters (zero-width, Unicode tags...) — the latter must not make a smuggled payload look
    like binary data and escape inspection."""
    if not s:
        return 0.0
    ok = sum(1 for ch in s if ch.isprintable() or ch in "\n\t\r" or unicodedata.category(ch) == "Cf")
    return ok / len(s)


def bytes_to_text(b: bytes) -> str | None:
    """Decode bytes that are really text (UTF-8 / UTF-16 with BOM); None otherwise."""
    if not b:
        return None
    if b.startswith(codecs.BOM_UTF16_LE) or b.startswith(codecs.BOM_UTF16_BE):
        try:
            s = b.decode("utf-16")
            return s if _text_ratio(s) > 0.9 else None
        except UnicodeDecodeError:
            return None
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return s if _text_ratio(s) > 0.9 else None


def decode_unicode_tags(text: str) -> str:
    """Recover ASCII hidden with Unicode tag characters (U+E0020..U+E007E)."""
    out = []
    for ch in text:
        cp = ord(ch)
        if _TAG_RANGE[0] <= cp <= _TAG_RANGE[1]:
            inner = cp - 0xE0000
            if 0x20 <= inner <= 0x7E:
                out.append(chr(inner))
    return "".join(out)


def decode_variation_selectors(text: str) -> str:
    """Recover bytes smuggled in variation selectors (one byte per selector)."""
    data = bytearray()
    for ch in text:
        cp = ord(ch)
        if _VS_BMP[0] <= cp <= _VS_BMP[1]:
            data.append(cp - _VS_BMP[0])
        elif _VS_SUP[0] <= cp <= _VS_SUP[1]:
            data.append(cp - _VS_SUP[0] + 16)
    if len(data) < 4:
        return ""
    try:
        s = data.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    return s if printable_ratio(s) > 0.9 else ""


def strip_invisible(text: str) -> tuple[str, int]:
    removed = 0
    out = []
    for ch in text:
        cp = ord(ch)
        if (
            cp in _INVISIBLE
            or _TAG_RANGE[0] <= cp <= _TAG_RANGE[1]
            or _VS_BMP[0] <= cp <= _VS_BMP[1]
            or _VS_SUP[0] <= cp <= _VS_SUP[1]
        ):
            removed += 1
            continue
        if unicodedata.category(ch) == "Cf":  # any other format control character
            removed += 1
            continue
        out.append(ch)
    return "".join(out), removed


_CONF_KEYS = {chr(k) for k in _CONFUSABLES}
_WORD = re.compile(r"\w+", re.UNICODE)


def fold_confusables(text: str) -> str:
    """Fold look-alike characters, but only inside mixed-script or fully look-alike words.

    A Russian word stays Russian; "іgnоrе" (Latin + Cyrillic) becomes "ignore".
    """

    def repl(m: re.Match) -> str:
        w = m.group(0)
        folded = w.translate(_CONFUSABLES)
        if folded == w:
            return w
        has_latin = any("a" <= c.lower() <= "z" for c in w)
        all_lookalike = all(c in _CONF_KEYS or "a" <= c.lower() <= "z" or c.isdigit() or c == "_" for c in w)
        return folded if (has_latin or all_lookalike) else w

    return _WORD.sub(repl, text)


def find_embedded(text: str, max_items: int = 8) -> list[tuple[str, str]]:
    """Find encoded payloads embedded in a text and return [(decoder, decoded_text)]."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(kind: str, s: str | None):
        if s and s not in seen and looks_like_language(s) and len(found) < max_items:
            seen.add(s)
            found.append((kind, s))

    for m in _B64_RUN.finditer(text):
        raw = try_b64decode(m.group(1))
        if raw is not None:
            add("base64", bytes_to_text(raw))
    for m in _HEX_RUN.finditer(text):
        try:
            add("hex", bytes_to_text(bytes.fromhex(m.group(1))))
        except ValueError:
            pass
    for m in _HEX_ESC_RUN.finditer(text):
        try:
            add("hex-escape", bytes_to_text(bytes.fromhex(m.group(1).replace("\\x", ""))))
        except ValueError:
            pass
    for m in _UESC.finditer(text):
        try:
            add("unicode-escape", m.group(1).encode("ascii").decode("unicode_escape"))
        except (UnicodeDecodeError, UnicodeEncodeError):
            pass
    if len(_PCT.findall(text)) >= 3:
        dec = urllib.parse.unquote_plus(text)
        if dec != text:
            add("percent", dec)
    if len(_ENTITY.findall(text)) >= 3:
        dec = html.unescape(text)
        if dec != text:
            add("html-entities", dec)
    return found


def normalize(text: str, *, nfkc: bool = True, invisible: bool = True, tags: bool = True,
              variation_selectors: bool = True, confusables: bool = True, embedded: bool = True,
              max_depth: int = 2) -> Normalized:
    """Build the detection view of ``text`` and collect hidden payloads.

    Hidden payloads are decoded recursively up to ``max_depth`` (e.g. base64 inside base64).
    """
    notes: list[str] = []
    hidden: list[tuple[str, str]] = []
    if tags:
        t = decode_unicode_tags(text)
        if t.strip():
            hidden.append(("unicode-tags", t))
            notes.append("decoded unicode tag characters")
    if variation_selectors:
        v = decode_variation_selectors(text)
        if v.strip():
            hidden.append(("variation-selectors", v))
            notes.append("decoded variation-selector payload")
    view = text
    if invisible:
        view, n = strip_invisible(view)
        if n:
            notes.append(f"removed {n} invisible characters")
    if nfkc:
        nv = unicodedata.normalize("NFKC", view)
        if nv != view:
            notes.append("NFKC normalized")
        view = nv
    unfolded = _MULTI_NL.sub("\n\n", _WS.sub(" ", view)).strip()
    if confusables:
        fv = fold_confusables(view)
        if fv != view:
            notes.append("folded homoglyphs")
        view = fv
    view = _MULTI_NL.sub("\n\n", _WS.sub(" ", view)).strip()
    if embedded and max_depth > 0:
        for kind, dec in find_embedded(view):
            hidden.append((kind, dec))
            notes.append(f"decoded embedded {kind}")
            inner = normalize(dec, nfkc=nfkc, invisible=invisible, tags=tags,
                              variation_selectors=variation_selectors, confusables=confusables,
                              embedded=embedded, max_depth=max_depth - 1)
            for k2, d2 in inner.hidden:
                hidden.append((f"{kind}>{k2}", d2))
    # normalize hidden payloads too (they are inspected as separate segments)
    hidden = [(k, normalize(h, embedded=False).text if h else h) for k, h in hidden]
    return Normalized(text=view, hidden=[(k, h) for k, h in hidden if h], notes=notes, unfolded=unfolded)


_SENT_SPLIT = re.compile(r"(?<=[.!?。！？])\s+|\n+")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) spans of sentence-like units, used to localize findings."""
    spans = []
    pos = 0
    for m in _SENT_SPLIT.finditer(text):
        end = m.start()
        if end > pos and text[pos:end].strip():
            spans.append((pos, end))
        pos = m.end()
    if pos < len(text) and text[pos:].strip():
        spans.append((pos, len(text)))
    return spans
