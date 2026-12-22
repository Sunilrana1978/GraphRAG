"""Neutralise delimiter tags that untrusted text could use to break out of its wrapper."""

from __future__ import annotations

import re


def neutralize_tag(text: str, tag: str) -> str:
    """Escape every opening or closing `<tag>` in `text`, whatever its case or spacing."""
    pattern = re.compile(rf"<(?=\s*/?\s*{re.escape(tag)}(?![\w-]))", re.IGNORECASE)
    return pattern.sub("&lt;", text)
