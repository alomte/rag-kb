"""Office document parser (.docx, .doc, .pptx, .xlsx, .xls, .csv)."""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

from parsers import ParsedSegment, ParseResult, clean_text

MAX_SAMPLE_ROWS = 40
MAX_SHEET_CHARS = 12000
MAX_CELL_CHARS = 200
MAX_ROW_COUNT_SCAN = 50000
SOFFICE_TIMEOUT_SECONDS = 60


def _format_cell(val: object) -> str:
    if val is None:
        return ""
    text = " ".join(str(val).split())
    if len(text) > MAX_CELL_CHARS:
        return text[: MAX_CELL_CHARS - 3] + "..."
    return text


def _format_table_rows(rows: Iterable[Iterable[object]]) -> str:
    lines: list[str] = []
    for row in rows:
        cells = [_format_cell(c) for c in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _parse_docx(path: Path) -> ParseResult:
    import docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = docx.Document(str(path))
    segments: list[ParsedSegment] = []
    current_label = "document"
    current_blocks: list[str] = []
    section_num = 0

    def flush_segment() -> None:
        text = clean_text("\n\n".join(current_blocks))
        if text:
            segments.append(ParsedSegment(page_or_slide=current_label, text=text))
        current_blocks.clear()

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").strip().lower() if para.style else ""
            if style_name == "heading 1":
                flush_segment()
                section_num += 1
                current_label = f"section {section_num}"
                current_blocks.append(f"# {text}")
            elif style_name.startswith("heading "):
                level_str = style_name.removeprefix("heading ").strip()
                level = int(level_str) if level_str.isdigit() else 2
                level = max(2, min(level, 6))
                current_blocks.append(f"{'#' * level} {text}")
            else:
                current_blocks.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            table_text = _format_table_rows(
                ([cell.text for cell in row.cells] for row in table.rows)
            )
            if table_text:
                current_blocks.append(table_text)

    flush_segment()
    return ParseResult(segments=segments)


def _extract_pptx_shape_texts(shape, out_lines: list[str]) -> None:
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for sub in shape.shapes:
            _extract_pptx_shape_texts(sub, out_lines)
        return

    if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
        para_lines = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
        if para_lines:
            out_lines.append("\n".join(para_lines))

    if getattr(shape, "has_table", False) and shape.table is not None:
        table_text = _format_table_rows(
            ([cell.text for cell in row.cells] for row in shape.table.rows)
        )
        if table_text:
            out_lines.append(table_text)


def _parse_pptx(path: Path) -> ParseResult:
    from pptx import Presentation

    prs = Presentation(str(path))
    segments: list[ParsedSegment] = []

    for slide_idx, slide in enumerate(prs.slides, start=1):
        blocks: list[str] = []
        for shape in slide.shapes:
            _extract_pptx_shape_texts(shape, blocks)

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = clean_text(slide.notes_slide.notes_text_frame.text)
            if notes:
                blocks.append(f"[Speaker Notes]\n{notes}")

        text = clean_text("\n\n".join(blocks))
        if text:
            segments.append(ParsedSegment(page_or_slide=f"slide {slide_idx}", text=text))

    return ParseResult(segments=segments)


def _summarize_tabular_rows(
    title: str,
    rows_iter: Iterable[Iterable[object]],
) -> str:
    """Build a compact header + sample rows summary for spreadsheet/CSV data."""
    non_empty_rows: list[list[str]] = []
    total_non_empty = 0
    max_cols = 0
    truncated_scan = False

    for row_idx, raw_row in enumerate(rows_iter):
        if row_idx >= MAX_ROW_COUNT_SCAN:
            truncated_scan = True
            break
        cells = [_format_cell(c) for c in raw_row]
        while cells and cells[-1] == "":
            cells.pop()
        if not any(cells):
            continue
        total_non_empty += 1
        if len(cells) > max_cols:
            max_cols = len(cells)
        if len(non_empty_rows) < MAX_SAMPLE_ROWS + 1:
            non_empty_rows.append(cells)

    if not non_empty_rows:
        return ""

    header = non_empty_rows[0]
    sample_rows = non_empty_rows[1:]
    row_count_label = f"{total_non_empty}+" if truncated_scan else str(total_non_empty)

    lines = [
        f"Sheet: {title} (non-empty rows: {row_count_label}, max cols: {max_cols})",
        "Headers: " + " | ".join(header),
    ]
    if sample_rows:
        lines.append("Sample rows:")
        current_chars = sum(len(line) + 1 for line in lines)
        shown = 0
        for row in sample_rows:
            row_line = " | ".join(row)
            if current_chars + len(row_line) + 1 > MAX_SHEET_CHARS:
                break
            lines.append(row_line)
            current_chars += len(row_line) + 1
            shown += 1
        remaining = total_non_empty - 1 - shown
        if remaining > 0:
            suffix = "+" if truncated_scan else ""
            lines.append(f"... ({remaining}{suffix} additional rows omitted)")

    return clean_text("\n".join(lines))


def _parse_xlsx(path: Path) -> ParseResult:
    import openpyxl

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    segments: list[ParsedSegment] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            summary = _summarize_tabular_rows(sheet_name, ws.iter_rows(values_only=True))
            if summary:
                segments.append(ParsedSegment(page_or_slide=sheet_name, text=summary))
    finally:
        wb.close()
    return ParseResult(segments=segments)


def _read_text_with_fallback(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_csv(path: Path) -> ParseResult:
    content = _read_text_with_fallback(path)
    if not content.strip():
        return ParseResult(segments=[])

    sample = content[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel

    reader = csv.reader(content.splitlines(), dialect=dialect)
    label = path.stem or "csv"
    summary = _summarize_tabular_rows(label, reader)
    if not summary:
        return ParseResult(segments=[])
    return ParseResult(segments=[ParsedSegment(page_or_slide=label, text=summary)])


def _parse_legacy_via_soffice(path: Path, target_ext: str) -> ParseResult:
    soffice_bin = shutil.which("soffice")
    if not soffice_bin:
        print(
            f"Warning: 'soffice' not found on PATH; skipping legacy Office file {path}",
            file=sys.stderr,
        )
        return ParseResult(segments=[])

    with tempfile.TemporaryDirectory(prefix="rag_soffice_") as tmpdir:
        tmp_path = Path(tmpdir)
        try:
            proc = subprocess.run(
                [
                    soffice_bin,
                    "--headless",
                    "--convert-to",
                    target_ext,
                    "--outdir",
                    str(tmp_path),
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=SOFFICE_TIMEOUT_SECONDS,
                check=False,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            print(f"Warning: soffice conversion failed for {path}: {exc}", file=sys.stderr)
            return ParseResult(segments=[])

        if proc.returncode != 0:
            print(
                f"Warning: soffice exited {proc.returncode} for {path}: {proc.stderr.strip()}",
                file=sys.stderr,
            )
            return ParseResult(segments=[])

        converted = tmp_path / f"{path.stem}.{target_ext}"
        if not converted.is_file():
            candidates = list(tmp_path.glob(f"*.{target_ext}"))
            if not candidates:
                print(
                    f"Warning: soffice produced no .{target_ext} output for {path}",
                    file=sys.stderr,
                )
                return ParseResult(segments=[])
            converted = candidates[0]

        if target_ext == "docx":
            return _parse_docx(converted)
        return _parse_xlsx(converted)


def parse_office(path: Path) -> ParseResult:
    """Parse Office and tabular files (.docx, .doc, .pptx, .xlsx, .xls, .csv)."""
    ext = path.suffix.lower()
    try:
        if ext == ".docx":
            return _parse_docx(path)
        if ext == ".pptx":
            return _parse_pptx(path)
        if ext == ".xlsx":
            return _parse_xlsx(path)
        if ext == ".csv":
            return _parse_csv(path)
        if ext == ".doc":
            return _parse_legacy_via_soffice(path, "docx")
        if ext == ".xls":
            return _parse_legacy_via_soffice(path, "xlsx")
    except Exception as exc:
        print(f"Warning: failed to parse Office file {path}: {exc}", file=sys.stderr)
        return ParseResult(segments=[])

    raise ValueError(f"Unsupported Office extension: {ext}")
