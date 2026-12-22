"""Sanitizes natural-language user questions for Spanner Full-Text Search (rquery)."""

from __future__ import annotations

import re
import unicodedata

# Common English stop words that cause implicit-AND false zero-matches in Spanner rquery
_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
        "from", "has", "have", "how", "in", "is", "it", "its", "of", "on", "or",
        "our", "that", "the", "their", "them", "these", "this", "those", "to",
        "was", "were", "what", "when", "where", "which", "who", "why", "with",
    }
)

# Reserved uppercase rquery operators that would be parsed as DSL syntax if left raw
_RESERVED_OPERATORS = frozenset({"AND", "OR", "NOT", "AROUND"})


def sanitize_fts_query(raw_query: str, max_terms: int = 12) -> str:
    """Convert a natural-language question into a safe Spanner SEARCH() OR query.

    Spanner SEARCH() defaults to `rquery`, where whitespace acts as implicit AND
    and punctuation/operators (`:`, `-`, `"`, `OR`, `AROUND`) act as DSL syntax.
    Extracting alphanumeric tokens and joining with explicit `OR` avoids syntax
    errors and false zero-matches while preserving exact identifiers like `Policy X`
    or `CMEK`.
    """
    raw_tokens = re.findall(r"\w+", unicodedata.normalize("NFC", raw_query))
    seen: set[str] = set()
    kept: list[str] = []

    for tok in raw_tokens:
        lower = tok.lower()
        if lower in _STOP_WORDS:
            continue
        if len(tok) == 1 and not tok.isalnum():
            continue
        # Lowercase reserved operator words so Spanner treats them as literal terms
        safe_tok = lower if tok.upper() in _RESERVED_OPERATORS else tok
        if lower not in seen:
            seen.add(lower)
            kept.append(safe_tok)
        if len(kept) >= max_terms:
            break

    if not kept:
        # Fallback to first alphanumeric token if query was entirely stop words
        fallback = [t.lower() for t in raw_tokens[:max_terms]]
        return " OR ".join(dict.fromkeys(fallback))

    return " OR ".join(kept)
