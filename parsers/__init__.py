"""Document parser package for rag-kb."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from schema import SKIPPED_ENCRYPTED_LOG

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")


@dataclass(frozen=True)
class ParsedSegment:
    """A single logical text segment extracted from a document."""

    page_or_slide: str
    text: str


@dataclass
class ParseResult:
    """Outcome of parsing a single document."""

    segments: list[ParsedSegment] = field(default_factory=list)
    skipped_encrypted: bool = False
    skip_reason: str = ""


def clean_text(text: str) -> str:
    """Normalize NUL bytes, trailing spaces, and excessive blank lines."""
    if not text:
        return ""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _TRAILING_SPACE_RE.sub("\n", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def parse_file(
    path: Path,
    skipped_log_path: Path | None = None,
) -> ParseResult:
    """Dispatch a file to the appropriate parser based on its extension."""
    ext = path.suffix.lower()
    log_path = skipped_log_path if skipped_log_path is not None else SKIPPED_ENCRYPTED_LOG

    if ext == ".pdf":
        from parsers.pdf_parser import parse_pdf

        return parse_pdf(path, skipped_log_path=log_path)

    if ext in {".docx", ".doc", ".pptx", ".xlsx", ".xls", ".csv"}:
        from parsers.office_parser import parse_office

        return parse_office(path)

    if ext in {".html", ".htm", ".mhtml", ".epub", ".txt", ".md", ".rtf"}:
        from parsers.text_parser import parse_text_document

        return parse_text_document(path)

    raise ValueError(f"Unsupported file extension: {ext} ({path})")


__all__ = ["ParsedSegment", "ParseResult", "clean_text", "parse_file"]
