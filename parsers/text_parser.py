"""Text, markup, email-archive, and e-book parser (.html, .mhtml, .epub, .txt, .md, .rtf)."""

from __future__ import annotations

import email
import email.policy
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from bs4 import BeautifulSoup

from parsers import ParsedSegment, ParseResult, clean_text

_RTF_DESTINATIONS_TO_SKIP = frozenset(
    {
        "aftncn",
        "aftnsep",
        "aftnsepc",
        "annotation",
        "atnauthor",
        "atndate",
        "atnicn",
        "atnid",
        "atnparent",
        "atnref",
        "atntime",
        "atrfend",
        "atrfstart",
        "author",
        "background",
        "bkmkend",
        "bkmkstart",
        "buptim",
        "category",
        "company",
        "colortbl",
        "comment",
        "creatim",
        "datafield",
        "datastore",
        "do",
        "doccomm",
        "docvar",
        "dptxbxtext",
        "ebcend",
        "ebcstart",
        "factoidname",
        "file",
        "filetbl",
        "fldinst",
        "fldrslt",
        "fonttbl",
        "footer",
        "footerf",
        "footerl",
        "footerr",
        "footnote",
        "formfield",
        "ftncn",
        "ftnsep",
        "ftnsepc",
        "g",
        "generator",
        "gridtbl",
        "header",
        "headerf",
        "headerl",
        "headerr",
        "hl",
        "hlfr",
        "hlinkbase",
        "hlloc",
        "hlsrc",
        "hsv",
        "htmltag",
        "info",
        "keycode",
        "keywords",
        "latentstyles",
        "lchars",
        "levelnumbers",
        "leveltext",
        "lfolevel",
        "list",
        "listlevel",
        "listname",
        "listoverride",
        "listoverridetable",
        "listpicture",
        "liststylename",
        "listtable",
        "listtext",
        "lsdlockedexcept",
        "macc",
        "maccPr",
        "mailmerge",
        "maln",
        "malnScr",
        "manager",
        "margPr",
        "mbar",
        "mbarPr",
        "mbaseJc",
        "mbegChr",
        "mborderBox",
        "mborderBoxPr",
        "mbox",
        "mboxPr",
        "mchr",
        "mcount",
        "mctrlPr",
        "md",
        "mdeg",
        "mdegHide",
        "mden",
        "mdiff",
        "mdPr",
        "me",
        "mendChr",
        "meqArr",
        "meqArrPr",
        "mf",
        "mfName",
        "mfPr",
        "mfunc",
        "mfuncPr",
        "mgroupChr",
        "mgroupChrPr",
        "mgrow",
        "mhideBot",
        "mhideLeft",
        "mhideRight",
        "mhideTop",
        "mhtmltag",
        "mlim",
        "mlimloc",
        "mlimlow",
        "mlimlowPr",
        "mlimupp",
        "mlimuppPr",
        "mm",
        "mmaddfieldname",
        "mmath",
        "mmathPict",
        "mmathPr",
        "mmaxdist",
        "mmc",
        "mmcJc",
        "mmconnectstr",
        "mmconnectstrdata",
        "mmcPr",
        "mmcs",
        "mmdatasource",
        "mmheadersource",
        "mmmailsubject",
        "mmodso",
        "mmodsofilter",
        "mmodsofldmpdata",
        "mmodsomappedname",
        "mmodsoname",
        "mmodsorecipdata",
        "mmodsosort",
        "mmodsosrc",
        "mmodsotable",
        "mmodsoudl",
        "mmodsoudldata",
        "mmodsouniquetag",
        "mmPr",
        "mmquery",
        "mmr",
        "mnary",
        "mnaryPr",
        "mnoBreak",
        "mnum",
        "mobjDist",
        "moMath",
        "moMathPara",
        "moMathParaPr",
        "mopEmu",
        "mphant",
        "mphantPr",
        "mplcHide",
        "mpos",
        "mr",
        "mrad",
        "mradPr",
        "mrPr",
        "msepChr",
        "mshow",
        "mshp",
        "msPre",
        "msPrePr",
        "msSub",
        "msSubPr",
        "msSubSup",
        "msSubSupPr",
        "msSup",
        "msSupPr",
        "mstrikeBLTR",
        "mstrikeH",
        "mstrikeTLBR",
        "mstrikeV",
        "msub",
        "msubHide",
        "msup",
        "msupHide",
        "mtransp",
        "mtype",
        "mvertJc",
        "mvfmf",
        "mvfml",
        "mvtof",
        "mvtol",
        "mzeroAsc",
        "mzeroDesc",
        "mzeroWid",
        "nesttableprops",
        "nextfile",
        "nonesttables",
        "objalias",
        "objclass",
        "objdata",
        "object",
        "objname",
        "objsect",
        "objtime",
        "oldcprops",
        "oldpprops",
        "oldsprops",
        "oldtprops",
        "oleclsid",
        "operator",
        "panose",
        "password",
        "passwordhash",
        "pgp",
        "pgptbl",
        "picprop",
        "pict",
        "pn",
        "pnseclvl",
        "pntext",
        "pntxta",
        "pntxtb",
        "printim",
        "private",
        "propname",
        "protend",
        "protstart",
        "protusertbl",
        "pxe",
        "result",
        "revtbl",
        "revtim",
        "rsidtbl",
        "rxe",
        "shp",
        "shpgrp",
        "shpinst",
        "shppict",
        "shprslt",
        "shptxt",
        "sn",
        "sp",
        "staticval",
        "stylesheet",
        "subject",
        "sv",
        "svb",
        "tc",
        "template",
        "themedata",
        "title",
        "txe",
        "ud",
        "upr",
        "userprops",
        "wgrffmtfilter",
        "windowcaption",
        "writereservation",
        "writereservhash",
        "xe",
        "xform",
        "xmlattrname",
        "xmlattrvalue",
        "xmlclose",
        "xmlname",
        "xmlnstbl",
        "xmlopen",
    }
)

_RTF_TOKEN_RE = re.compile(
    r"\\([a-z]{1,32})(-?\d+)?[ ]?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z\r\n])|([{}])|[\r\n]+"
)


def _decode_bytes(raw: bytes, preferred_charset: str | None = None) -> str:
    encodings = []
    if preferred_charset:
        encodings.append(preferred_charset)
    encodings.extend(["utf-8-sig", "utf-8", "cp1252", "latin-1"])
    for enc in encodings:
        try:
            return raw.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_html_text(html_content: str, include_title: bool = True) -> str:
    try:
        soup = BeautifulSoup(html_content, "lxml")
    except Exception:
        soup = BeautifulSoup(html_content, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "template"]):
        tag.decompose()

    parts: list[str] = []
    if include_title and soup.title and soup.title.string:
        title_text = clean_text(soup.title.string)
        if title_text:
            parts.append(title_text)

    body = soup.body if soup.body is not None else soup
    body_text = clean_text(body.get_text(separator="\n"))
    if body_text and (not parts or body_text != parts[0]):
        parts.append(body_text)

    return clean_text("\n\n".join(parts))


def _parse_plain_or_md(path: Path) -> ParseResult:
    text = clean_text(_decode_bytes(path.read_bytes()))
    if not text:
        return ParseResult(segments=[])
    return ParseResult(segments=[ParsedSegment(page_or_slide="document", text=text)])


def _parse_html(path: Path) -> ParseResult:
    html_text = _decode_bytes(path.read_bytes())
    text = _extract_html_text(html_text)
    if not text:
        return ParseResult(segments=[])
    return ParseResult(segments=[ParsedSegment(page_or_slide="document", text=text)])


def _parse_mhtml(path: Path) -> ParseResult:
    raw = path.read_bytes()
    msg = email.message_from_bytes(raw, policy=email.policy.default)

    html_texts: list[str] = []
    plain_texts: list[str] = []
    subject = clean_text(str(msg.get("Subject") or ""))

    for part in msg.walk():
        if part.is_multipart():
            continue
        ctype = (part.get_content_type() or "").lower()
        if ctype not in {"text/html", "text/plain"}:
            continue
        payload = part.get_payload(decode=True)
        if not payload:
            continue
        decoded = _decode_bytes(payload, part.get_content_charset())
        if ctype == "text/html":
            extracted = _extract_html_text(decoded, include_title=not html_texts)
            if extracted:
                html_texts.append(extracted)
        else:
            cleaned = clean_text(decoded)
            if cleaned:
                plain_texts.append(cleaned)

    combined_parts: list[str] = []
    if subject:
        combined_parts.append(f"Subject: {subject}")
    if html_texts:
        combined_parts.extend(html_texts)
    else:
        combined_parts.extend(plain_texts)

    text = clean_text("\n\n".join(combined_parts))
    if not text:
        return ParseResult(segments=[])
    return ParseResult(segments=[ParsedSegment(page_or_slide="document", text=text)])


def _epub_spine_paths(zf: zipfile.ZipFile) -> list[str]:
    """Resolve OPF spine document paths inside an EPUB archive."""
    names = set(zf.namelist())
    opf_path: str | None = None

    if "META-INF/container.xml" in names:
        try:
            container_root = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in container_root.iter():
                if elem.tag.endswith("rootfile"):
                    full_path = elem.attrib.get("full-path")
                    if full_path and full_path in names:
                        opf_path = full_path
                        break
        except ET.ParseError:
            opf_path = None

    if opf_path:
        try:
            opf_root = ET.fromstring(zf.read(opf_path))
            opf_dir = posixpath.dirname(opf_path)
            manifest: dict[str, tuple[str, str]] = {}
            spine_ids: list[str] = []

            for elem in opf_root.iter():
                tag_local = elem.tag.rsplit("}", 1)[-1]
                if tag_local == "item":
                    item_id = elem.attrib.get("id")
                    href = elem.attrib.get("href")
                    media_type = elem.attrib.get("media-type", "")
                    if item_id and href:
                        resolved = (
                            posixpath.normpath(posixpath.join(opf_dir, href))
                            if opf_dir
                            else posixpath.normpath(href)
                        )
                        manifest[item_id] = (resolved, media_type)
                elif tag_local == "itemref":
                    idref = elem.attrib.get("idref")
                    if idref:
                        spine_ids.append(idref)

            ordered: list[str] = []
            for idref in spine_ids:
                entry = manifest.get(idref)
                if not entry:
                    continue
                resolved, media_type = entry
                if resolved in names and (
                    "html" in media_type
                    or resolved.lower().endswith((".xhtml", ".html", ".htm"))
                ):
                    ordered.append(resolved)
            if ordered:
                return ordered
        except ET.ParseError:
            pass

    return sorted(
        name
        for name in names
        if name.lower().endswith((".xhtml", ".html", ".htm"))
        and not name.startswith("META-INF/")
    )


def _parse_epub(path: Path) -> ParseResult:
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            doc_paths = _epub_spine_paths(zf)
            segments: list[ParsedSegment] = []
            chapter_idx = 0
            for inner_path in doc_paths:
                try:
                    raw = zf.read(inner_path)
                except KeyError:
                    continue
                text = _extract_html_text(_decode_bytes(raw), include_title=False)
                if text:
                    chapter_idx += 1
                    segments.append(
                        ParsedSegment(page_or_slide=f"chapter {chapter_idx}", text=text)
                    )
            return ParseResult(segments=segments)
    except zipfile.BadZipFile as exc:
        print(f"Warning: invalid EPUB zip {path}: {exc}", file=sys.stderr)
        return ParseResult(segments=[])


def _rtf_to_text(rtf: str) -> str:
    """Extract plain text from RTF while stripping control words and hidden groups."""
    out: list[str] = []
    stack: list[tuple[int, bool]] = []  # (uc_skip, skipping)
    uc_skip = 1
    skipping = False
    ignorable = False
    pos = 0
    length = len(rtf)

    while pos < length:
        match = _RTF_TOKEN_RE.search(rtf, pos)
        if match is None:
            if not skipping:
                out.append(rtf[pos:])
            break

        if match.start() > pos and not skipping:
            out.append(rtf[pos : match.start()])

        pos = match.end()
        word, param, hex_byte, escaped_char, brace = match.groups()

        if brace == "{":
            stack.append((uc_skip, skipping))
            ignorable = False
        elif brace == "}":
            if stack:
                uc_skip, skipping = stack.pop()
            ignorable = False
        elif escaped_char is not None:
            if escaped_char == "*":
                ignorable = True
            elif not skipping:
                if escaped_char == "~":
                    out.append("\u00a0")
                elif escaped_char == "-":
                    out.append("")
                elif escaped_char == "_":
                    out.append("-")
                elif escaped_char in ("\\", "{", "}"):
                    out.append(escaped_char)
        elif hex_byte is not None:
            if not skipping:
                out.append(bytes([int(hex_byte, 16)]).decode("cp1252", errors="replace"))
        elif word is not None:
            if word in _RTF_DESTINATIONS_TO_SKIP:
                skipping = True
                ignorable = False
            elif ignorable:
                skipping = True
                ignorable = False
            elif word == "uc" and param is not None:
                uc_skip = max(0, int(param))
            elif word == "u" and param is not None:
                codepoint = int(param)
                if codepoint < 0:
                    codepoint += 65536
                if not skipping:
                    out.append(chr(codepoint))
                # Skip the ANSI fallback characters immediately following \uN
                skipped = 0
                while skipped < uc_skip and pos < length:
                    if rtf[pos] in "{}\r\n":
                        break
                    if rtf.startswith("\\'", pos):
                        pos += 4
                    else:
                        pos += 1
                    skipped += 1
            elif not skipping:
                if word in ("par", "line", "row"):
                    out.append("\n")
                elif word in ("tab", "cell"):
                    out.append("\t")
                elif word == "emdash":
                    out.append("—")
                elif word == "endash":
                    out.append("–")
                elif word == "lquote":
                    out.append("‘")
                elif word == "rquote":
                    out.append("’")
                elif word == "ldblquote":
                    out.append("“")
                elif word == "rdblquote":
                    out.append("”")
                elif word == "bullet":
                    out.append("•")

    return clean_text("".join(out))


def _parse_rtf(path: Path) -> ParseResult:
    raw_rtf = _decode_bytes(path.read_bytes(), "latin-1")
    text = _rtf_to_text(raw_rtf)
    if not text:
        return ParseResult(segments=[])
    return ParseResult(segments=[ParsedSegment(page_or_slide="document", text=text)])


def parse_text_document(path: Path) -> ParseResult:
    """Parse text, HTML, MHTML, EPUB, and RTF documents."""
    ext = path.suffix.lower()
    try:
        if ext in {".txt", ".md"}:
            return _parse_plain_or_md(path)
        if ext in {".html", ".htm"}:
            return _parse_html(path)
        if ext == ".mhtml":
            return _parse_mhtml(path)
        if ext == ".epub":
            return _parse_epub(path)
        if ext == ".rtf":
            return _parse_rtf(path)
    except Exception as exc:
        print(f"Warning: failed to parse {path}: {exc}", file=sys.stderr)
        return ParseResult(segments=[])

    raise ValueError(f"Unsupported text extension: {ext}")
