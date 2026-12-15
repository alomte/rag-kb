#!/usr/bin/env python3
"""Batch-unlock password-protected PDFs into /mnt/vm-storage/rag-docs/manual.

Scans /mnt/vm-storage/rag-docs (excluding manual/) for encrypted PDFs by default,
tries candidate passwords from ~/rag-kb/passwords.txt (plus lower/upper variants),
and writes unlocked `<name>_nopass.pdf` copies into /mnt/vm-storage/rag-docs/manual/
preserving relative subfolder paths.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import pymupdf

DEFAULT_BASE_DIR = Path("/mnt/vm-storage/rag-docs")
DEFAULT_OUT_DIR = Path("/mnt/vm-storage/rag-docs/manual")
DEFAULT_PASSWORDS_FILE = Path.home() / "rag-kb" / "passwords.txt"
DEFAULT_UNRESOLVED_LOG = Path("/mnt/vm-storage/rag-index/still_locked.log")

PATH_EXTRACT_RE = re.compile(
    r"((?:/[^\t\r\n:|]+/)?(?:onedrive|gdrive|manual)/[^\t\r\n|]+?\.pdf)(?=$|\s*[|\t])",
    re.IGNORECASE,
)


def extract_pdf_rel_or_abs(line: str) -> str | None:
    """Extract a PDF path from TSV, timestamped, pipe-delimited, or plain line formats."""
    if "\t" in line:
        for col in line.split("\t"):
            col = col.strip()
            if col.lower().endswith(".pdf"):
                return col

    m = PATH_EXTRACT_RE.search(line)
    if m:
        return m.group(1).strip()

    if ": " in line:
        tail = line.rsplit(": ", 1)[-1].strip()
        if tail.lower().endswith(".pdf"):
            return tail

    if line.lower().endswith(".pdf") and ":" not in line:
        return line

    return None


def discover_live_pdfs(base_dir: Path, out_dir: Path) -> list[Path]:
    """Find all live PDFs under base_dir (excluding out_dir and existing *_nopass.pdf)."""
    pdfs: list[Path] = []
    for p in sorted(base_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() != ".pdf":
            continue
        if p.is_relative_to(out_dir):
            continue
        if p.stem.lower().endswith("_nopass"):
            continue
        pdfs.append(p)
    return pdfs


def load_pdf_paths(list_file: Path, base_dir: Path) -> list[Path]:
    """Read unique existing PDF paths from an explicit list/log file."""
    seen: set[Path] = set()
    paths: list[Path] = []

    for raw in list_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        rel_or_abs = extract_pdf_rel_or_abs(line)
        if not rel_or_abs:
            continue

        p = Path(rel_or_abs)
        full_path = p if p.is_absolute() else (base_dir / p)

        if full_path not in seen:
            seen.add(full_path)
            paths.append(full_path)

    return paths


def load_passwords(pw_file: Path, include_case_variants: bool = True) -> list[str]:
    """Load unique candidate passwords (plus lowercase/uppercase variants by default)."""
    passwords: list[str] = []
    seen: set[str] = set()

    for raw in pw_file.read_text(encoding="utf-8").splitlines():
        pwd = raw.rstrip("\r\n")
        if not pwd or pwd.lstrip().startswith("#"):
            continue
        candidates = (pwd, pwd.lower(), pwd.upper()) if include_case_variants else (pwd,)
        for cand in candidates:
            if cand not in seen:
                seen.add(cand)
                passwords.append(cand)

    return passwords


def build_destination(
    src: Path,
    base_dir: Path,
    out_dir: Path,
    flat: bool = False,
) -> Path:
    """Compute target path inside `out_dir` with `_nopass` appended to stem."""
    target_name = f"{src.stem}_nopass{src.suffix}"
    if flat:
        return out_dir / target_name

    try:
        rel_parent = src.relative_to(base_dir).parent
    except ValueError:
        rel_parent = Path()

    return out_dir / rel_parent / target_name


def migrate_existing_nopass(
    base_dir: Path,
    out_dir: Path,
    overwrite: bool = False,
    dry_run: bool = False,
) -> int:
    """Move any previously created *_nopass.pdf files from base_dir into out_dir."""
    moved = 0
    for existing in sorted(base_dir.rglob("*_nopass.pdf")):
        if existing.is_relative_to(out_dir):
            continue

        rel_path = existing.relative_to(base_dir)
        dst = out_dir / rel_path

        if dst.exists() and not overwrite:
            print(f"[SKIP] Already in manual: {rel_path}")
            continue

        print(f"[MOVE] {rel_path} -> {dst}")
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(existing), str(dst))
        moved += 1

    return moved


def unlock_single_pdf(
    src: Path,
    dst: Path,
    passwords: list[str],
    overwrite: bool = False,
    dry_run: bool = False,
) -> tuple[str, str]:
    """Unlock `src` if encrypted and write `dst` (`<stem>_nopass.pdf`) in `manual`."""
    if not src.exists():
        return "missing", "Source file not found"

    try:
        doc = pymupdf.open(src)
    except Exception as exc:
        return "corrupt", f"Cannot open PDF ({exc})"

    try:
        if not doc.needs_pass:
            return "not_encrypted", "Already readable without password"

        if dst.exists() and not overwrite:
            return "skipped_exists", f"Exists: {dst}"

        auth_code = 0
        for pwd in passwords:
            res = doc.authenticate(pwd)
            if res > 0:
                auth_code = res
                break

        if auth_code == 0:
            return "failed", "No password matched"

        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            doc.save(dst, encryption=pymupdf.PDF_ENCRYPT_NONE)
            with pymupdf.open(dst) as verify_doc:
                if verify_doc.needs_pass:
                    dst.unlink(missing_ok=True)
                    return "failed", "Saved copy still requires password"

        return "unlocked", f"auth={auth_code} -> {dst}"
    except Exception as exc:
        dst.unlink(missing_ok=True)
        return "corrupt", f"Decrypt/save error ({exc})"
    finally:
        doc.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unlock encrypted PDFs into /mnt/vm-storage/rag-docs/manual as <name>_nopass.pdf"
    )
    parser.add_argument(
        "--list",
        type=Path,
        default=None,
        help="Optional path to a file list/log (default: scan --base-dir live)",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Root directory of synced documents (default: /mnt/vm-storage/rag-docs)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination directory for unlocked PDFs (default: /mnt/vm-storage/rag-docs/manual)",
    )
    parser.add_argument(
        "--passwords",
        type=Path,
        default=DEFAULT_PASSWORDS_FILE,
        help="Text file with one candidate password per line",
    )
    parser.add_argument(
        "--unresolved-out",
        type=Path,
        default=DEFAULT_UNRESOLVED_LOG,
        help="Output log for PDFs that remained locked or corrupt",
    )
    parser.add_argument(
        "--exact-case-only",
        action="store_true",
        help="Disable automatic lower/upper case password variants",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Place all *_nopass.pdf files directly in --out-dir without subfolders",
    )
    parser.add_argument(
        "--migrate-existing",
        action="store_true",
        help="Move any *_nopass.pdf files already inside --base-dir into --out-dir first",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing *_nopass.pdf files in --out-dir",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test password matches without creating or moving files",
    )
    args = parser.parse_args()

    if not args.passwords.exists():
        print(f"Error: passwords file not found: {args.passwords}", file=sys.stderr)
        return 1

    if args.migrate_existing:
        migrated = migrate_existing_nopass(
            args.base_dir,
            args.out_dir,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        print(f"Migrated {migrated} existing *_nopass.pdf file(s) to {args.out_dir}.\n")

    if args.list is not None:
        if not args.list.exists():
            print(f"Error: file list not found: {args.list}", file=sys.stderr)
            return 1
        pdf_paths = load_pdf_paths(args.list, args.base_dir)
    else:
        pdf_paths = discover_live_pdfs(args.base_dir, args.out_dir)

    passwords = load_passwords(
        args.passwords, include_case_variants=not args.exact_case_only
    )

    print(
        f"Scanning {len(pdf_paths)} PDFs with {len(passwords)} password candidates "
        f"-> {args.out_dir} ({'DRY RUN' if args.dry_run else 'LIVE'})."
    )

    counts = {
        "unlocked": 0,
        "skipped_exists": 0,
        "not_encrypted": 0,
        "missing": 0,
        "corrupt": 0,
        "failed": 0,
    }
    unresolved: list[str] = []

    for src in pdf_paths:
        dst = build_destination(src, args.base_dir, args.out_dir, flat=args.flat)
        status, detail = unlock_single_pdf(
            src, dst, passwords, overwrite=args.overwrite, dry_run=args.dry_run
        )
        counts[status] += 1

        if status == "not_encrypted":
            continue

        try:
            rel_display = str(src.relative_to(args.base_dir))
        except ValueError:
            rel_display = str(src)

        if status == "unlocked":
            print(f"[OK]   {rel_display} ({detail})")
        elif status == "skipped_exists":
            print(f"[SKIP] {rel_display} ({detail})")
        else:
            print(f"[FAIL] {rel_display} [{status}] {detail}")
            unresolved.append(f"{status}\t{rel_display}\t{detail}")

    if not args.dry_run:
        args.unresolved_out.parent.mkdir(parents=True, exist_ok=True)
        args.unresolved_out.write_text(
            ("\n".join(unresolved) + "\n") if unresolved else "",
            encoding="utf-8",
        )

    print("\nSummary:")
    for k, v in counts.items():
        if k == "not_encrypted":
            continue
        print(f"  {k}: {v}")
    print(f"  already_readable_skipped: {counts['not_encrypted']}")
    if not args.dry_run:
        print(f"  output dir:     {args.out_dir}")
        print(f"  unresolved log: {args.unresolved_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
