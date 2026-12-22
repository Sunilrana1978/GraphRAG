"""Stage 1 Locked Tiered Document Parser Router (calibrated by Phase 0 benchmark).

Routing policy locked from Phase 0 measurements:
  - HTML / HTM / MD / TXT: BeautifulSoup heading-preserving DOM extractor (fallback Trafilatura) ($0)
  - DOCX: Docling (reading-order text + tables) + Gemini Flash-Lite on embedded word/media/* diagrams (~$0.004/doc)
  - Digital Text PDF (avg_chars >= 120, low image ratio): Docling with do_ocr=False ($0, gold-standard merged tables)
  - Visual / Mixed / Scanned PDF (avg_chars < 120 OR images/pg >= 0.25 OR short visual PDF):
      Gemini 3.5 Flash-Lite in 12-page parallel batches (thinking_budget=0, ~$1.39/1k pgs online)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import re
import threading
import time
import zipfile

from src.common.config import Settings, get_settings


@dataclass(frozen=True)
class RouteDecision:
    tier: str  # "html_bs4" | "plain_text" | "docx_docling_hybrid" | "pdf_docling_digital" | "pdf_gemini_multimodal"
    pages: int
    embedded_chars_per_page: float
    low_text_pages: int
    image_count: int
    reason: str


@dataclass
class ParsedDocument:
    markdown: str
    route: RouteDecision
    parser_used: str
    elapsed_sec: float
    input_tokens: int = 0
    output_tokens: int = 0
    visual_blocks: int = 0


_DOCLING_LOCK = threading.Lock()
_DOCLING_DIGITAL_CONVERTER = None


def _get_docling_digital_converter():
    """Return a warm singleton Docling converter with OCR disabled for digital PDFs & DOCX."""
    global _DOCLING_DIGITAL_CONVERTER
    if _DOCLING_DIGITAL_CONVERTER is None:
        with _DOCLING_LOCK:
            if _DOCLING_DIGITAL_CONVERTER is None:
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import DocumentConverter, PdfFormatOption

                pdf_opts = PdfPipelineOptions(do_ocr=False)
                _DOCLING_DIGITAL_CONVERTER = DocumentConverter(
                    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)}
                )
    return _DOCLING_DIGITAL_CONVERTER


def decide_parser_route(path: Path) -> RouteDecision:
    """Fast local inspection to pick the optimal cost/quality parser tier."""
    ext = path.suffix.lower()
    if ext in {".md", ".txt"}:
        return RouteDecision("plain_text", 1, 0.0, 0, 0, f"Plain text/Markdown ({ext})")
    if ext in {".html", ".htm"}:
        return RouteDecision("html_bs4", 1, 0.0, 0, 0, "HTML -> heading-preserving BS4 DOM walker")
    if ext == ".docx":
        with zipfile.ZipFile(path) as zf:
            media = [
                n
                for n in zf.namelist()
                if n.startswith("word/media/")
                and Path(n).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            ]
        return RouteDecision(
            "docx_docling_hybrid",
            1,
            0.0,
            0,
            len(media),
            f"DOCX -> Docling text/tables + Gemini diagram pass ({len(media)} images)",
        )
    if ext == ".pdf":
        import pymupdf

        doc = pymupdf.open(path)
        pages = len(doc)
        total_chars = 0
        low_text = 0
        total_images = 0
        for page in doc:
            c = len(page.get_text("text").strip())
            total_chars += c
            if c < 120:
                low_text += 1
            total_images += len(page.get_images(full=False))
        doc.close()

        cpp = round(total_chars / max(pages, 1), 1)
        img_ratio = total_images / max(pages, 1)
        low_text_ratio = low_text / max(pages, 1)

        if cpp < 120 or low_text_ratio >= 0.25:
            return RouteDecision(
                "pdf_gemini_multimodal",
                pages,
                cpp,
                low_text,
                total_images,
                f"Scanned/low-text PDF (avg {cpp} chars/pg, {low_text}/{pages} low-text pages)",
            )
        if total_images > 0 and (pages <= 5 or img_ratio >= 0.25):
            return RouteDecision(
                "pdf_gemini_multimodal",
                pages,
                cpp,
                low_text,
                total_images,
                f"Visual/mixed PDF ({total_images} images across {pages} pages, ratio={img_ratio:.2f})",
            )
        return RouteDecision(
            "pdf_docling_digital",
            pages,
            cpp,
            low_text,
            total_images,
            # RECONSTRUCTED: start of this message was not in the photos
            f"Digital text PDF (avg {cpp} chars/pg, {total_images} images) -> Docling do_ocr=False",
        )
    raise ValueError(f"Unsupported document extension: {ext} ({path.name})")


def _parse_html_bs4(path: Path) -> str:
    from bs4 import BeautifulSoup

    raw = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "noscript", "svg"]):
        tag.decompose()

    lines: list[str] = ["<!-- page 1 -->"]
    seen_tables: set[int] = set()
    for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table", "pre"]):
        if el.find_parent("table") is not None and el.name != "table":
            continue
        if el.name.startswith("h") and len(el.name) == 2 and el.name[1].isdigit():
            txt = el.get_text(" ", strip=True)
            if txt:
                lines.append(f"\n{'#' * int(el.name[1])} {txt}")
        elif el.name == "table":
            if id(el) in seen_tables:
                continue
            seen_tables.add(id(el))
            rows = el.find_all("tr")
            table_rows: list[list[str]] = []
            for tr in rows:
                cells = [c.get_text(" ", strip=True).replace("|", "/") for c in tr.find_all(["th", "td"])]
                if any(cells):
                    table_rows.append(cells)
            if table_rows:
                ncols = max(len(r) for r in table_rows)
                norm_rows = [r + [""] * (ncols - len(r)) for r in table_rows]
                lines.append("| " + " | ".join(norm_rows[0]) + " |")
                lines.append("| " + " | ".join(["---"] * ncols) + " |")
                for r in norm_rows[1:]:
                    lines.append("| " + " | ".join(r) + " |")
        elif el.name == "li":
            txt = el.get_text(" ", strip=True)
            if txt:
                lines.append(f"- {txt}")
        elif el.name == "pre":
            txt = el.get_text("\n", strip=True)
            if txt:
                lines.append(f"```\n{txt}\n```")
        else:
            txt = el.get_text(" ", strip=True)
            if txt:
                lines.append(txt)

    md = "\n\n".join(line for line in lines if line.strip())
    # Fallback to Trafilatura only if BS4 extracted almost nothing
    if len(md) < 200:
        try:
            import trafilatura

            traf = trafilatura.extract(raw, output_format="markdown", include_tables=True, include_links=False) or ""
            if len(traf) > len(md):
                return f"<!-- page 1 -->\n\n{traf}"
        except Exception:
            pass  # RECONSTRUCTED: lines 195-197 were not in the photos
    return md


def _find_visual_pages(path: Path, min_width: int = 200, min_height: int = 100) -> list[int]:
    """Identify 1-indexed PDF pages containing large embedded images (e.g., scanned tables/charts)."""
    import pymupdf

    doc = pymupdf.open(path)
    visual_pages: list[int] = []
    try:
        for idx, page in enumerate(doc, start=1):
            has_large_img = False
            for img in page.get_images(full=True):
                xref = img[0]
                try:
                    w = int(img[2] or 0)
                    h = int(img[3] or 0)
                    if w >= min_width and h >= min_height:
                        has_large_img = True
                        break
                    pix = doc.extract_image(xref)
                    if pix and int(pix.get("width", 0)) >= min_width and int(pix.get("height", 0)) >= min_height:
                        has_large_img = True
                        break
                except Exception:
                    continue
            if has_large_img or len(page.get_text("text").strip()) < 120:
                visual_pages.append(idx)
    finally:
        doc.close()
    return visual_pages


def _parse_single_pdf_pages_gemini(path: Path, page_numbers: list[int], cfg: Settings) -> tuple[dict[int, str], int, int]:
    """Parse ONLY specific 1-indexed PDF pages containing embedded tables/diagrams via Gemini Flash-Lite."""
    import pymupdf
    from google import genai
    from google.genai import types

    if not page_numbers:
        return {}, 0, 0

    doc = pymupdf.open(path)
    page_blobs: list[tuple[int, bytes]] = []
    try:
        for pno in page_numbers:
            if 1 <= pno <= len(doc):
                sub = pymupdf.open()
                sub.insert_pdf(doc, from_page=pno - 1, to_page=pno - 1)
                page_blobs.append((pno, sub.tobytes()))
                sub.close()
    finally:
        doc.close()

    def _call_page(item: tuple[int, bytes]) -> tuple[int, str, int, int]:
        pno, pdf_bytes = item
        client = genai.Client(vertexai=True, project=cfg.gcp_project, location=cfg.genai_location)
        prompt = (
            f"Extract page {pno} of this PDF into clean Markdown, paying special attention to any "
            "embedded images, tables, or schedules. Format tables as strict GitHub-Flavored Markdown "
            "tables with all numbers, headers, and rows preserved accurately. Start with "
            f"`<!-- page {pno} -->`."
        )
        for attempt in range(3):
            try:
                # RECONSTRUCTED: lines 261-267 were not in the photos
                resp = client.models.generate_content(
                    model=cfg.parse_model,
                    contents=[types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"), prompt],
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=8192,  # GUESSED value, check the original
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                    ),
                )
                usage = resp.usage_metadata
                in_t = getattr(usage, "prompt_token_count", 0) or 0
                out_t = (getattr(usage, "candidates_token_count", 0) or 0) + (
                    getattr(usage, "thoughts_token_count", 0) or 0
                )
                return pno, (resp.text or "").strip(), in_t, out_t
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError(f"Gemini parse failed for page {pno}: {exc}") from exc
                time.sleep(1.5 * (2**attempt))
        return pno, "", 0, 0

    with ThreadPoolExecutor(max_workers=min(4, len(page_blobs))) as pool:
        results = list(pool.map(_call_page, page_blobs))

    page_md = {pno: txt for pno, txt, _, _ in results if txt}
    in_tok = sum(r[2] for r in results)
    out_tok = sum(r[3] for r in results)
    return page_md, in_tok, out_tok


def _parse_docling(path: Path, cfg: Settings | None = None) -> tuple[str, int, int, int]:
    converter = _get_docling_digital_converter()
    result = converter.convert(str(path))
    doc = result.document
    # Export page-by-page for multi-page PDFs + hybrid Gemini fallback ONLY for embedded-image pages
    if path.suffix.lower() == ".pdf" and hasattr(doc, "pages") and doc.pages:
        page_nums = sorted(doc.pages.keys())
        visual_set = set(_find_visual_pages(path)) if cfg is not None else set()
        # Only run page-level Gemini fallback on pages that actually had `<!-- image -->` or low text
        fallback_pages: list[int] = []
        raw_page_md: dict[int, str] = {}
        for pg in page_nums:
            try:
                pg_md = (doc.export_to_markdown(page_no=pg) or "").strip()
            except TypeError:
                pg_md = ""
            raw_page_md[pg] = pg_md
            if cfg is not None and (pg in visual_set or "<!-- image -->" in pg_md):
                fallback_pages.append(pg)

        # Every page that needs the fallback gets it; a cap here would lose visual content silently
        gemini_pages: dict[int, str] = {}
        in_tok = out_tok = 0
        if cfg is not None and fallback_pages:
            gemini_pages, in_tok, out_tok = _parse_single_pdf_pages_gemini(path, fallback_pages, cfg)

        parts: list[str] = []
        for pg in page_nums:
            if pg in gemini_pages:
                txt = gemini_pages[pg]
                parts.append(txt if f"<!-- page {pg} -->" in txt else f"<!-- page {pg} -->\n\n{txt}")
            elif raw_page_md.get(pg):
                parts.append(f"<!-- page {pg} -->\n\n{raw_page_md[pg]}")
        if parts:
            return "\n\n".join(parts), in_tok, out_tok, len(gemini_pages)
    return f"<!-- page 1 -->\n\n{doc.export_to_markdown()}", 0, 0, 0


def _caption_docx_diagrams(path: Path, cfg: Settings) -> tuple[str, int, int, int]:
    """Extract architecture/workflow diagrams from DOCX word/media/* via Gemini Flash-Lite."""
    from google import genai
    from google.genai import types

    mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    in_tok = out_tok = 0
    blocks: list[str] = []

    with zipfile.ZipFile(path) as zf:
        media = sorted(
            n for n in zf.namelist()
            if n.startswith("word/media/") and Path(n).suffix.lower() in mime_map
        )
        if not media:
            return "", 0, 0, 0

        client = genai.Client(vertexai=True, project=cfg.gcp_project, location=cfg.genai_location)
        for idx, name in enumerate(media, start=1):
            img_bytes = zf.read(name)
            # Skip tiny icons/bullets (< 4 KB)
            if len(img_bytes) < 4096:
                continue
            ext = Path(name).suffix.lower()
            prompt = (
                "Extract all architecture components, actors, protocols, numbered steps/flows, "
                "labels, and key technical facts from this diagram as clean Markdown inside a "
                "`[Visual: ...]` block. Preserve exact names and sequence numbers."
            )
            resp = client.models.generate_content(
                model=cfg.parse_model,
                contents=[types.Part.from_bytes(data=img_bytes, mime_type=mime_map[ext]), prompt],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=2048,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            usage = resp.usage_metadata
            in_tok += getattr(usage, "prompt_token_count", 0) or 0
            out_tok += (getattr(usage, "candidates_token_count", 0) or 0) + (
                getattr(usage, "thoughts_token_count", 0) or 0
            )
            txt = (resp.text or "").strip()
            if txt:
                blocks.append(f"### Embedded Diagram {idx} ({Path(name).name})\n\n{txt}")

    if not blocks:
        return "", in_tok, out_tok, 0
    return "\n\n## Embedded Diagrams & Architecture Visuals\n\n" + "\n\n".join(blocks), in_tok, out_tok, len(blocks)


def _split_pdf_batches(path: Path, batch_pages: int) -> list[tuple[int, int, bytes]]:
    import pymupdf

    doc = pymupdf.open(path)
    total = len(doc)
    batches: list[tuple[int, int, bytes]] = []
    for start in range(0, total, batch_pages):
        end = min(start + batch_pages, total)
        sub = pymupdf.open()
        sub.insert_pdf(doc, from_page=start, to_page=end - 1)
        batches.append((start + 1, end, sub.tobytes()))
        sub.close()
    doc.close()
    return batches


def _parse_pdf_gemini(path: Path, cfg: Settings) -> tuple[str, int, int, int]:
    """Parse visual/mixed/scanned PDFs with Gemini 3.5 Flash-Lite in parallel page batches."""
    from google import genai
    from google.genai import types

    batches = _split_pdf_batches(path, batch_pages=cfg.pdf_gemini_batch_pages)

    def _call_batch(item: tuple[int, int, bytes]) -> tuple[int, str, int, int]:
        p_start, p_end, pdf_bytes = item
        client = genai.Client(vertexai=True, project=cfg.gcp_project, location=cfg.genai_location)
        prompt = (
            f"Extract pages {p_start} to {p_end} of this PDF into clean hierarchical Markdown.\n"
            "Rules:\n"
            f"1. Insert `<!-- page N -->` at the start of every page (starting at {p_start}).\n"
            "2. Preserve section headings using `#`, `##`, `###`.\n"
            "3. Format all tables as strict GitHub-Flavored Markdown tables with consistent column counts.\n"
            "4. CRITICAL FOR TABLES: When a table has vertically merged row-span cells (such as a Plan Name "
            "spanning multiple Coverage Tiers), REPEAT the merged label in the first column of EVERY row; "
            "never omit empty `|` cells.\n"
            "5. Describe meaningful charts, workflows, diagrams, and callout boxes concisely in "
            "`[Visual: ...]` blocks including all labels and numbers (skip purely decorative stock photos).\n"
            "6. Do not omit clauses, policy rules, dates, or dollar amounts."
        )
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=cfg.parse_model,
                    contents=[types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"), prompt],
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=16384,
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                    ),
                )
                usage = resp.usage_metadata
                in_t = getattr(usage, "prompt_token_count", 0) or 0
                out_t = (getattr(usage, "candidates_token_count", 0) or 0) + (
                    getattr(usage, "thoughts_token_count", 0) or 0
                )
                # RECONSTRUCTED: lines 436-440 were not in the photos
                return p_start, (resp.text or "").strip(), in_t, out_t
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (2**attempt))
        raise RuntimeError(f"Gemini PDF parse failed for pages {p_start}-{p_end}: {last_err}") from last_err

    with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
        results = list(pool.map(_call_batch, batches))

    results.sort(key=lambda r: r[0])
    md = "\n\n".join(r[1] for r in results if r[1])
    in_tok = sum(r[2] for r in results)
    out_tok = sum(r[3] for r in results)
    vis = len(re.findall(r"\[Visual:", md, flags=re.IGNORECASE))
    return md, in_tok, out_tok, vis


def parse_document(path: Path, cfg: Settings | None = None) -> ParsedDocument:
    """Route and parse a single local document using the locked Phase 0 tiered architecture."""
    cfg = cfg or get_settings()
    t0 = time.perf_counter()
    route = decide_parser_route(path)

    if route.tier == "plain_text":
        raw = path.read_text(encoding="utf-8", errors="ignore")
        md = raw if "<!-- page" in raw else f"<!-- page 1 -->\n\n{raw}"
        return ParsedDocument(md, route, "plain_text", round(time.perf_counter() - t0, 3))

    if route.tier == "html_bs4":
        md = _parse_html_bs4(path)
        return ParsedDocument(md, route, "beautifulsoup4", round(time.perf_counter() - t0, 3))

    if route.tier == "docx_docling_hybrid":
        base_md, _, _, _ = _parse_docling(path, cfg=None)
        diag_md, in_tok, out_tok, vis = _caption_docx_diagrams(path, cfg)
        full_md = base_md + diag_md
        parser_label = f"docling+{cfg.parse_model}(diagrams)" if vis > 0 else "docling"
        return ParsedDocument(
            full_md, route, parser_label, round(time.perf_counter() - t0, 3), in_tok, out_tok, vis
        )

    if route.tier == "pdf_docling_digital":
        md, in_tok, out_tok, vis_pgs = _parse_docling(path, cfg=cfg)
        label = (
            f"docling(do_ocr=False)+{cfg.parse_model}({vis_pgs} visual pgs)"
            if vis_pgs > 0
            else "docling(do_ocr=False)"
        )
        return ParsedDocument(md, route, label, round(time.perf_counter() - t0, 3), in_tok, out_tok, vis_pgs)

    if route.tier == "pdf_gemini_multimodal":
        md, in_tok, out_tok, vis = _parse_pdf_gemini(path, cfg)
        return ParsedDocument(
            md, route, f"gemini:{cfg.parse_model}", round(time.perf_counter() - t0, 3), in_tok, out_tok, vis
        )

    raise ValueError(f"Unknown route tier: {route.tier}")
