"""Deterministic, locale-independent formatting for rendered explanations.

Every function here is pure: it takes one value and returns text, with no
access to settings, the environment, the locale, or a dataset. Two runs over
the same value always produce byte-identical output, which is what lets the
explanation layer treat rendered text as a stable artefact.

Three rules shape the output:

* **No invented precision.** Floats render through their shortest round-trip
  representation, so the text denotes exactly the stored double. Fixed-decimal
  formatting would fabricate digits and fixed-precision formatting would
  destroy them.
* **No invisible characters.** Cell values are unconstrained, and the result
  column-name contract rejects only C0 and DEL. Control, format, separator and
  surrogate characters are therefore handled here rather than trusted upstream:
  a value normalises them to a space, and a column label escapes them visibly,
  because a label has to stay distinguishable from every other label.
* **Bounded output.** A string token can never exceed
  :data:`MAX_DISPLAYED_STRING_CHARS`. A statement is never truncated; one that
  would exceed :data:`MAX_STATEMENT_CHARS` is rejected instead, so the
  explanation budget is enforced rather than hoped for.
"""

from __future__ import annotations

import math
import unicodedata
from decimal import Decimal
from typing import Final

from datapilot.analysis.compiler import quote_identifier

#: Maximum length of a rendered string token, including quotes, escaping and
#: the ellipsis. The cap applies to the token rather than to the raw content
#: because doubling an embedded quote can double the content length; bounding
#: the token is what keeps the statement budget provable.
MAX_DISPLAYED_STRING_CHARS: Final[int] = 120

#: Maximum length of one rendered statement. This is a rejection threshold, not
#: a truncation point. A label is escaped and quoted whole rather than shortened,
#: so escaping can expand it: the ordinary worst case (a 256-character label with
#: nothing to escape or quote, plus a 120-character value token) is 413
#: characters, but a label full of escaped characters can exceed this cap. Such a
#: statement is dropped as ``STATEMENT_TOO_LONG`` and the explanation falls back,
#: so an over-long sentence is never emitted.
MAX_STATEMENT_CHARS: Final[int] = 440

ELLIPSIS: Final[str] = "\u2026"

#: The single representation of a missing value. Never a digit, never a dash.
NO_VALUE: Final[str] = "no value"

#: Unicode categories that must never reach a client as-is: control, format, the
#: line/paragraph separators, and lone surrogates. A surrogate is not valid
#: Unicode at all and would be rejected when the text is serialised, so it is
#: treated as unrenderable rather than trusted.
_INVISIBLE_CATEGORIES: Final[frozenset[str]] = frozenset(
    {"Cc", "Cf", "Zl", "Zp", "Cs"}
)

#: Integral floats below this magnitude render without a fractional part.
#: Above it, ``int()`` would expand a value like ``1e300`` into 301 digits.
_INTEGRAL_RENDER_LIMIT: Final[float] = 1e16


class UnsupportedValueError(TypeError):
    """Raised for a value that is not a renderable scalar."""


def sanitize_text(text: str) -> str:
    """Replace invisible characters and collapse whitespace runs.

    Tabs, newlines, zero-width joiners, line separators and lone surrogates all
    become a single space, and the result is stripped, so a rendered statement is
    always one line of ordinary text.

    This is the *value* policy: a value is a display token, so losing an
    unprintable character is acceptable. A column label cannot use it, because
    two labels that differ only in an invisible character would become
    indistinguishable; labels go through :func:`escape_label` instead.
    """

    if not isinstance(text, str):
        raise UnsupportedValueError("text must be a string")
    replaced = "".join(
        " " if unicodedata.category(character) in _INVISIBLE_CATEGORIES else character
        for character in text
    )
    return " ".join(replaced.split())


def _format_string(text: str) -> str:
    """Render a string token: quoted, escaped, and bounded by the token cap."""

    escaped = sanitize_text(text).replace('"', '""')
    token = f'"{escaped}"'
    if len(token) <= MAX_DISPLAYED_STRING_CHARS:
        return token
    # Rebuild rather than slice, so the token keeps its closing quote and the
    # ellipsis stays inside the quotes.
    content_budget = MAX_DISPLAYED_STRING_CHARS - 3
    return f'"{escaped[:content_budget]}{ELLIPSIS}"'


def is_renderable_scalar(value: object) -> bool:
    """True for the value types :func:`format_value` can represent.

    Containers are excluded: the result contract permits them, but the
    ingestion boundary stringifies them, so a container would signal a breach
    and rendering one as text would invent a representation.
    """

    return value is None or isinstance(value, (str, bool, int, float, Decimal))


def format_value(value: object) -> str:
    """Return the deterministic display token for one result value."""

    if value is None:
        return NO_VALUE
    # bool is a subclass of int, so it must be decided first.
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            # Unreachable: non-finite values are nulled during ingestion and
            # rejected by the result contract.
            raise UnsupportedValueError("non-finite float")
        if value.is_integer() and abs(value) < _INTEGRAL_RENDER_LIMIT:
            return str(int(value))
        return repr(value)
    if isinstance(value, Decimal):
        # Defensive only: the result boundary converts Decimal to float.
        return str(value)
    if isinstance(value, str):
        return _format_string(value)
    raise UnsupportedValueError(
        f"unsupported value type: {type(value).__name__}"
    )


def _escape_code_point(character: str) -> str:
    """Render one unprintable character as an ASCII escape."""

    code = ord(character)
    if code <= 0xFFFF:
        return f"\\u{{{code:04X}}}"
    return f"\\u{{{code:08X}}}"


def escape_label(name: str) -> str:
    """Make a column label printable without losing any distinction.

    Every character in :data:`_INVISIBLE_CATEGORIES` becomes an ASCII escape,
    and a literal backslash is doubled. The output is a prefix code: each
    backslash begins either ``\\\\`` (a literal backslash) or ``\\u{...}``
    (exactly one code point), so decoding is deterministic and the mapping is
    injective. Two different source labels therefore always produce two
    different escaped labels, which is what keeps column identity intact.

    Ordinary characters, spaces included, are copied through untouched.
    Collapsing or stripping whitespace here would reintroduce exactly the
    ambiguity the escaping exists to remove, since ``"a  b"`` and ``"a b"``
    would merge into one label.
    """

    parts: list[str] = []
    for character in name:
        if character == "\\":
            parts.append("\\\\")
        elif unicodedata.category(character) in _INVISIBLE_CATEGORIES:
            parts.append(_escape_code_point(character))
        else:
            parts.append(character)
    return "".join(parts)


def format_column_label(name: str) -> str:
    """Return a column label that is escaped, quoted, and never truncated.

    A label identifies a column, so it may be neither shortened nor normalised.
    Truncating would make two distinct 256-character columns render identically,
    and replacing invisible characters with spaces would make ``"a b"`` and
    ``"a\\u{200B}b"`` indistinguishable. Escaping preserves every distinction
    while guaranteeing the label is a single line of text.

    Escaping can lengthen a label, unlike the value policy in
    :func:`sanitize_text`, so a label-heavy statement may exceed
    :data:`MAX_STATEMENT_CHARS`. That is handled upstream by rejecting the claim
    as ``STATEMENT_TOO_LONG``; this function never truncates, because a shortened
    label would be ambiguous again.

    Quoting reuses the identifier convention the compiler already applies to SQL,
    which doubles any embedded quote. Together with the doubled backslash it
    keeps the label unambiguous.
    """

    if not isinstance(name, str) or not name:
        raise UnsupportedValueError("column name must be a non-empty string")
    return quote_identifier(escape_label(name))


def statement_within_cap(text: str) -> bool:
    """True when one rendered statement fits the per-statement budget."""

    return len(text) <= MAX_STATEMENT_CHARS


__all__ = [
    "ELLIPSIS",
    "MAX_DISPLAYED_STRING_CHARS",
    "MAX_STATEMENT_CHARS",
    "NO_VALUE",
    "UnsupportedValueError",
    "escape_label",
    "format_column_label",
    "format_value",
    "is_renderable_scalar",
    "sanitize_text",
    "statement_within_cap",
]
