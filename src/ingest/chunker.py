"""Stage 1 Layout-Aware, Content-Addressed Chunker.

Invariants enforced (matching TDD Stage 1):
  - Deterministic content-addressed chunk_id = make_chunk_id(doc_id, section_path, text)
    so editing one section leaves unchanged chunks untouched (skipping re-embedding & Stage 2).
  - Target chunk size: 300-500 tokens (~420 default), 10-15% prose overlap within each section.
  - Tables are kept intact up to the hard token cap; oversized tables split cleanly across row
    boundaries while repeating the Markdown table header on every split chunk.
  - Strict hard cap (< 2,048 tokens for gemini-embedding-001) using a conservative token estimator
    so no chunk can ever exceed Vertex AI's embedding input limit.
  - Parent chunk linkage: multi-chunk sections point child chunks' parent_chunk_id to the first
    chunk of that section for optional context expansion at query time.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from src.common.ids import make_chunk_id

_PAGE_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", flags=re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$")


@dataclass(frozen=True)
class ChunkRecord:
    doc_id: str
    chunk_id: str
    parent_chunk_id: str | None
    section_path: str
    page: int
    text: str
    est_tokens: int


def estimate_tokens(text: str) -> int:
    """Conservative token estimator (never underestimates vs Gemini SentencePiece).

    English prose averages ~4.0 chars/token, while dense tables/IDs/punctuation can drop to ~2.8.
    We take max(word_count * 1.35, char_count / 3.2) to guarantee safety below 2,048 tokens.
    """
    if not text:
        return 0
    words = len(text.split())
    return max(math.ceil(words * 1.35), math.ceil(len(text) / 3.2))


@dataclass
class _Block:
    kind: str  # "prose" | "table"
    section_path: str
    page: int
    text: str


def _parse_markdown_blocks(markdown: str) -> list[_Block]:
    """Split hierarchical Markdown into ordered prose/table blocks with section_path & page."""
    heading_stack: list[tuple[int, str]] = []
    current_page = 1
    blocks: list[_Block] = []

    lines = markdown.splitlines()
    i = 0
    prose_buf: list[str] = []
    prose_page = 1

    def _current_section() -> str:
        if not heading_stack:
            return "Document Root"
        path = " > ".join(title for _, title in heading_stack)
        return path[:1000]

    def _flush_prose() -> None:
        nonlocal prose_buf
        text = "\n".join(prose_buf).strip()
        if text:
            blocks.append(_Block("prose", _current_section(), prose_page, text))
        prose_buf = []

    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()

        # Track `<!-- page N -->` markers
        page_match = _PAGE_RE.search(stripped)
        if page_match:
            _flush_prose()
            current_page = int(page_match.group(1))
            # Keep any non-marker text on the same line
            remainder = _PAGE_RE.sub("", stripped).strip()
            if remainder:
                prose_page = current_page
                prose_buf.append(remainder)
            i += 1
            continue

        # Skip pure horizontal rules or docling `<!-- image -->` placeholders
        if stripped in {"---", "***", "<!-- image -->"}:
            _flush_prose()
            i += 1
            continue

        # Track Markdown headings
        h_match = _HEADING_RE.match(stripped)
        if h_match:
            _flush_prose()
            level = len(h_match.group(1))
            title = re.sub(r"[*_`]+", "", h_match.group(2)).strip()
            if title:
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
            i += 1
            continue

        # Detect Markdown tables (keep contiguous `|...|` lines together)
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            _flush_prose()
            tbl_page = current_page
            tbl_lines: list[str] = []
            while i < len(lines):
                s = lines[i].strip()
                if s.startswith("|") and s.count("|") >= 2:
                    tbl_lines.append(s)
                    i += 1
                else:
                    break
            blocks.append(_Block("table", _current_section(), tbl_page, "\n".join(tbl_lines)))
            continue

        # Blank line separates paragraphs
        if not stripped:
            _flush_prose()
            i += 1
            continue

        if not prose_buf:
            prose_page = current_page
        prose_buf.append(raw_line.rstrip())
        i += 1

    _flush_prose()
    return blocks


def _hard_split_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split an oversized text block cleanly by sentences/words to stay strictly <= max_tokens."""
    if estimate_tokens(text) <= max_tokens:
        return [text.strip()]

    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    chunks: list[str] = []
    cur: list[str] = []

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if estimate_tokens(sent) > max_tokens:
            # Flush current buffer first, then hard-split long sentence by words
            if cur:
                chunks.append(" ".join(cur).strip())
                cur = []
            slice_chars = int(max_tokens * 3.2)
            words = [w[j : j + slice_chars] for w in sent.split() for j in range(0, len(w), slice_chars)]
            w_buf: list[str] = []
            for w in words:
                candidate = " ".join(w_buf + [w])
                if w_buf and estimate_tokens(candidate) > max_tokens:
                    chunks.append(" ".join(w_buf))
                    # Word-level overlap
                    ov_words = max(1, int(overlap_tokens / 1.4))
                    w_buf = w_buf[-ov_words:] + [w]
                    # Safety guard for pathological single huge token
                    if estimate_tokens(" ".join(w_buf)) > max_tokens:
                        w_buf = [w]  # drop the overlap rather than any text
                else:
                    w_buf.append(w)
            if w_buf:
                chunks.append(" ".join(w_buf))
            continue

        candidate = " ".join(cur + [sent])
        if cur and estimate_tokens(candidate) > max_tokens:
            chunks.append(" ".join(cur).strip())
            # Build sentence overlap tail
            ov: list[str] = []
            for prev in reversed(cur):
                if estimate_tokens(" ".join([prev] + ov)) <= overlap_tokens:
                    ov.insert(0, prev)
                else:
                    break
            cur = ov + [sent]
        else:
            cur.append(sent)

    if cur:
        chunks.append(" ".join(cur).strip())
    return [c for c in chunks if c]


def _split_table_block(table_text: str, max_tokens: int) -> list[str]:
    """Split a Markdown table by rows while repeating the header + separator on every part."""
    if estimate_tokens(table_text) <= max_tokens:
        return [table_text.strip()]

    rows = [r for r in table_text.splitlines() if r.strip()]
    if len(rows) >= 2 and _TABLE_SEP_RE.match(rows[1]):
        header = rows[:2]
        body = rows[2:]
    else:
        header = rows[:1]
        body = rows[1:]

    header_text = "\n".join(header)
    if estimate_tokens(header_text) >= max_tokens - 64:
        return _hard_split_text(table_text, max_tokens=max_tokens, overlap_tokens=0)

    parts: list[str] = []
    cur_rows: list[str] = list(header)
    for row in body:
        # Guard against a single gargantuan table row
        if estimate_tokens(header_text + "\n" + row) > max_tokens:
            if len(cur_rows) > len(header):
                parts.append("\n".join(cur_rows))
                cur_rows = list(header)
            for piece in _hard_split_text(row, max_tokens=max_tokens - estimate_tokens(header_text) - 16, overlap_tokens=0):
                parts.append(header_text + "\n" + piece)
            continue

        candidate = "\n".join(cur_rows + [row])
        if len(cur_rows) > len(header) and estimate_tokens(candidate) > max_tokens:
            parts.append("\n".join(cur_rows))
            cur_rows = list(header) + [row]
        else:
            cur_rows.append(row)

    if len(cur_rows) > len(header) or not parts:
        parts.append("\n".join(cur_rows))
    return parts


def chunk_markdown(
    doc_id: str,
    markdown: str,
    *,
    target_tokens: int = 420,
    overlap_tokens: int = 55,
    hard_max_tokens: int = 1900,
) -> list[ChunkRecord]:
    """Produce layout-aware, content-addressed ChunkRecords strictly below hard_max_tokens."""
    if hard_max_tokens >= 2048:
        raise ValueError("hard_max_tokens must be strictly < 2048 for gemini-embedding-001")

    blocks = _parse_markdown_blocks(markdown)
    if not blocks:
        return []

    raw_chunks: list[tuple[str, int, str]] = []  # (section_path, page, text)

    cur_section = blocks[0].section_path
    cur_page = blocks[0].page
    cur_parts: list[str] = []

    def _flush_cur() -> None:
        nonlocal cur_parts
        if cur_parts:
            text = "\n\n".join(cur_parts).strip()
            if text:
                raw_chunks.append((cur_section, cur_page, text))
            cur_parts = []

    def _overlap_tail(parts: list[str]) -> list[str]:
        if not parts or overlap_tokens <= 0:
            return []
        last_text = parts[-1]
        words = last_text.split()
        ov_words = max(1, int(overlap_tokens / 1.4))
        tail = " ".join(words[-ov_words:]).strip()
        return [tail] if tail and estimate_tokens(tail) <= overlap_tokens + 25 else []

    for blk in blocks:
        # Flush on section change
        if blk.section_path != cur_section:
            _flush_cur()
            cur_section = blk.section_path
            cur_page = blk.page

        blk_toks = estimate_tokens(blk.text)

        if blk.kind == "table":
            # Keep tables intact up to hard_max_tokens; split only if exceeding hard_max_tokens
            if cur_parts:
                combined = "\n\n".join(cur_parts + [blk.text])
                if estimate_tokens(combined) <= max(target_tokens, 600):
                    cur_parts.append(blk.text)
                    continue
                _flush_cur()
            if blk_toks <= hard_max_tokens:
                raw_chunks.append((blk.section_path, blk.page, blk.text.strip()))
            else:
                for piece in _split_table_block(blk.text, max_tokens=min(target_tokens * 2, hard_max_tokens)):
                    raw_chunks.append((blk.section_path, blk.page, piece.strip()))
            cur_page = blk.page
            continue

        # Prose block
        if blk_toks > target_tokens:
            _flush_cur()
            for piece in _hard_split_text(blk.text, max_tokens=target_tokens, overlap_tokens=overlap_tokens):
                raw_chunks.append((blk.section_path, blk.page, piece))
            cur_page = blk.page
            continue

        if not cur_parts:
            cur_page = blk.page
            cur_parts.append(blk.text)
            continue

        candidate = "\n\n".join(cur_parts + [blk.text])
        if estimate_tokens(candidate) <= target_tokens:
            cur_parts.append(blk.text)
        else:
            tail = _overlap_tail(cur_parts)
            _flush_cur()
            cur_page = blk.page
            cur_parts = tail + [blk.text]
            # Verify overlap + block doesn't exceed hard cap
            if estimate_tokens("\n\n".join(cur_parts)) > hard_max_tokens:
                cur_parts = [blk.text]

    _flush_cur()

    # Final safety enforcement, deduplication, and parent_chunk_id linkage per section
    records: list[ChunkRecord] = []
    occurrences: dict[tuple[str, str], int] = {}
    first_chunk_by_section: dict[str, str] = {}

    for sec, pg, txt in raw_chunks:
        pieces = (
            [txt]
            if estimate_tokens(txt) <= hard_max_tokens
            else _hard_split_text(txt, max_tokens=hard_max_tokens, overlap_tokens=overlap_tokens)
        )
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            n = occurrences.get((sec, piece), 0)
            occurrences[(sec, piece)] = n + 1
            # The first copy hashes the text alone; later copies add their occurrence index.
            cid = make_chunk_id(doc_id, sec, piece if n == 0 else f"{piece}\x00{n}")
            parent_id = first_chunk_by_section.get(sec)
            if parent_id is None:
                first_chunk_by_section[sec] = cid
            records.append(
                ChunkRecord(
                    doc_id=doc_id,
                    chunk_id=cid,
                    parent_chunk_id=parent_id,
                    section_path=sec,
                    page=pg,
                    text=piece,
                    est_tokens=estimate_tokens(piece),
                )
            )

    return records
