"""PDF parser using PyMuPDF + pymupdf4llm with selective RapidOCR CPU fallback."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pymupdf
import pymupdf4llm

from parsers import ParsedSegment, ParseResult, clean_text
from schema import INDEX_DIR, SKIPPED_ENCRYPTED_LOG

MIN_TEXT_CHARS_FOR_SKIP_OCR = 40
MAX_OCR_PAGES = 20
OCR_RENDER_DPI = 200
SKIPPED_LARGE_OCR_LOG = INDEX_DIR / "skipped_large_ocr.log"

_ocr_engine = None


def _get_ocr_engine():
    """Lazily initialize RapidOCR only when a page requires OCR fallback."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _append_skipped_log(log_path: Path, kind: str, pdf_path: Path, reason: str) -> None:
    """Append a timestamped skipped-PDF entry without crashing."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        safe_reason = reason.replace("\n", " ").replace("\r", " ").strip()
        line = f"{ts}\t{kind}\t{pdf_path}\t{safe_reason}\n"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError as exc:
        print(f"Warning: failed to write skipped PDF log {log_path}: {exc}", file=sys.stderr)


def _ocr_page(page: pymupdf.Page) -> str:
    """Render a PyMuPDF page to RGB pixels and run RapidOCR."""
    pix = page.get_pixmap(dpi=OCR_RENDER_DPI, alpha=False)
    if pix.width == 0 or pix.height == 0:
        return ""
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    ocr = _get_ocr_engine()
    result, _ = ocr(img)
    if not result:
        return ""
    lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
    return "\n".join(lines)


def _extract_pages_markdown(doc: pymupdf.Document) -> dict[int, str]:
    """Extract per-page markdown using pymupdf4llm with per-page text fallback."""
    page_texts: dict[int, str] = {}
    try:
        chunks = pymupdf4llm.to_markdown(doc, page_chunks=True, use_ocr=False)
        if isinstance(chunks, list):
            for idx, chunk in enumerate(chunks):
                if not isinstance(chunk, dict):
                    continue
                meta = chunk.get("metadata") or {}
                page_num = meta.get("page_number")
                page_idx = (int(page_num) - 1) if page_num is not None else idx
                if 0 <= page_idx < doc.page_count:
                    page_texts[page_idx] = str(chunk.get("text") or "")
            return page_texts
    except Exception as exc:
        print(
            f"Warning: pymupdf4llm failed ({exc}), falling back to PyMuPDF text extraction",
            file=sys.stderr,
        )

    for page_idx in range(doc.page_count):
        page_texts[page_idx] = doc.load_page(page_idx).get_text("text") or ""
    return page_texts


def parse_pdf(
    path: Path,
    skipped_log_path: Path | None = None,
) -> ParseResult:
    """Parse a PDF page-by-page, running OCR only when extracted chars < 40."""
    log_path = skipped_log_path if skipped_log_path is not None else SKIPPED_ENCRYPTED_LOG

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        _append_skipped_log(log_path, "CORRUPT", path, str(exc))
        return ParseResult(segments=[], skipped_encrypted=True, skip_reason=f"corrupt: {exc}")

    try:
        if doc.needs_pass:
            unlocked = False
            try:
                unlocked = bool(doc.authenticate("")) and not doc.needs_pass
            except Exception:
                unlocked = False
            if not unlocked:
                _append_skipped_log(log_path, "ENCRYPTED", path, "Password-protected PDF")
                return ParseResult(
                    segments=[],
                    skipped_encrypted=True,
                    skip_reason="encrypted/password-protected",
                )

        page_count = doc.page_count
        large_ocr_log_path = (
            skipped_log_path.parent / "skipped_large_ocr.log"
            if skipped_log_path is not None
            else SKIPPED_LARGE_OCR_LOG
        )

        # Fast pre-scan with raw PyMuPDF text to avoid spending minutes in layout/OCR
        # on massive scanned books or image-only PDFs (> MAX_OCR_PAGES pages needing OCR).
        raw_page_texts = [clean_text(doc.load_page(i).get_text("text") or "") for i in range(page_count)]
        raw_ocr_needed = sum(
            1 for text in raw_page_texts if len(text) < MIN_TEXT_CHARS_FOR_SKIP_OCR
        )
        if raw_ocr_needed > MAX_OCR_PAGES:
            _append_skipped_log(
                large_ocr_log_path,
                "LARGE_OCR",
                path,
                f"pages_needing_ocr={raw_ocr_needed}/{page_count} exceeds MAX_OCR_PAGES={MAX_OCR_PAGES}",
            )
            print(
                f"Skipping OCR for large scanned PDF ({raw_ocr_needed}/{page_count} low-text pages): {path}",
                file=sys.stderr,
            )
            segments = [
                ParsedSegment(page_or_slide=f"page {page_idx + 1}", text=text)
                for page_idx, text in enumerate(raw_page_texts)
                if len(text) >= MIN_TEXT_CHARS_FOR_SKIP_OCR
            ]
            return ParseResult(segments=segments)

        page_texts = _extract_pages_markdown(doc)
        cleaned_pages = [clean_text(page_texts.get(i, "")) for i in range(page_count)]
        ocr_indices = [
            i for i, text in enumerate(cleaned_pages) if len(text) < MIN_TEXT_CHARS_FOR_SKIP_OCR
        ]
        skip_ocr = False
        if len(ocr_indices) > MAX_OCR_PAGES:
            skip_ocr = True
            _append_skipped_log(
                large_ocr_log_path,
                "LARGE_OCR",
                path,
                f"pages_needing_ocr={len(ocr_indices)}/{page_count} exceeds MAX_OCR_PAGES={MAX_OCR_PAGES}",
            )
            print(
                f"Skipping OCR for large scanned PDF ({len(ocr_indices)}/{page_count} low-text pages): {path}",
                file=sys.stderr,
            )

        segments: list[ParsedSegment] = []
        for page_idx in range(page_count):
            raw_text = cleaned_pages[page_idx]
            if not skip_ocr and len(raw_text) < MIN_TEXT_CHARS_FOR_SKIP_OCR:
                try:
                    page = doc.load_page(page_idx)
                    ocr_raw = clean_text(_ocr_page(page))
                    if len(ocr_raw) > len(raw_text):
                        raw_text = ocr_raw
                except Exception as exc:
                    print(
                        f"Warning: OCR fallback failed on {path} page {page_idx + 1}: {exc}",
                        file=sys.stderr,
                    )

            if raw_text:
                segments.append(
                    ParsedSegment(page_or_slide=f"page {page_idx + 1}", text=raw_text)
                )

        return ParseResult(segments=segments)
    except Exception as exc:
        _append_skipped_log(log_path, "CORRUPT", path, str(exc))
        return ParseResult(segments=[], skipped_encrypted=True, skip_reason=f"corrupt: {exc}")
    finally:
        doc.close()
