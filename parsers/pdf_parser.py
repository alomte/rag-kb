"""PDF parser using PyMuPDF + pymupdf4llm with selective RapidOCR CPU fallback."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pymupdf
import pymupdf4llm

from parsers import ParsedSegment, ParseResult, clean_text
from schema import SKIPPED_ENCRYPTED_LOG

MIN_TEXT_CHARS_FOR_SKIP_OCR = 40
OCR_RENDER_DPI = 200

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
        page_texts = _extract_pages_markdown(doc)
        segments: list[ParsedSegment] = []

        for page_idx in range(page_count):
            raw_text = clean_text(page_texts.get(page_idx, ""))
            if len(raw_text) < MIN_TEXT_CHARS_FOR_SKIP_OCR:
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
