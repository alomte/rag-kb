"""Incremental document indexer for rag-kb."""

from __future__ import annotations

import argparse
import hashlib
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import httpx

from parsers import ParsedSegment, parse_file
from schema import (
    DB_PATH,
    DOCS_ROOT,
    DOC_PREFIX_SCHEME,
    EMBED_KEEP_ALIVE,
    OLLAMA_URL,
    QUERY_PREFIX_SCHEME,
    RAG_EMBED_DIM,
    RAG_EMBED_MODEL,
    SKIPPED_ENCRYPTED_LOG,
    SUPPORTED_EXTENSIONS,
    clean_doc_title,
    format_document_for_embedding,
    get_connection,
    init_db,
    is_embeddinggemma_model,
    serialize_f32,
)

CHUNK_TARGET_CHARS = 3200  # ~800 tokens
CHUNK_OVERLAP_CHARS = 400  # ~100 tokens
EMBED_BATCH_SIZE = 16
EMBED_MAX_RETRIES = 4
EMBED_BACKOFF_BASE_SECONDS = 1.0
EMBED_TIMEOUT_SECONDS = 120.0
MIN_SPLIT_RATIO = 0.5


@dataclass(frozen=True)
class ChunkDraft:
    """A single chunk ready for embedding and SQLite insertion."""

    page_or_slide: str
    content: str
    token_estimate: int


@dataclass(frozen=True)
class DiscoveredFile:
    """A supported document discovered under DOCS_ROOT."""

    abs_path: Path
    rel_path: str
    source_origin: str
    ext: str
    size_bytes: int
    mtime_ns: int


@dataclass
class IndexStats:
    """Summary counters for an indexing run."""

    scanned: int = 0
    unchanged: int = 0
    metadata_only_updated: int = 0
    indexed_new: int = 0
    reindexed_changed: int = 0
    skipped_encrypted: int = 0
    pruned_deleted: int = 0
    chunks_written: int = 0
    errors: int = 0
    dry_run: bool = False


def estimate_tokens(text: str) -> int:
    """Estimate token count (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4)


def _find_split_end(text: str, start: int, target_end: int) -> int:
    """Find a natural boundary at or before target_end."""
    if target_end >= len(text):
        return len(text)

    min_end = start + int((target_end - start) * MIN_SPLIT_RATIO)
    window = text[min_end:target_end]

    for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
        idx = window.rfind(sep)
        if idx != -1:
            split_pos = min_end + idx + len(sep)
            if split_pos > start:
                return split_pos

    return target_end


def chunk_segments(
    segments: Sequence[ParsedSegment],
    target_chars: int = CHUNK_TARGET_CHARS,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
) -> list[ChunkDraft]:
    """Split parsed segments into overlapping ~800-token chunks preserving page_or_slide."""
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= target_chars:
        raise ValueError("overlap_chars must be in [0, target_chars)")

    chunks: list[ChunkDraft] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        if len(text) <= target_chars:
            chunks.append(
                ChunkDraft(
                    page_or_slide=segment.page_or_slide,
                    content=text,
                    token_estimate=estimate_tokens(text),
                )
            )
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            raw_end = min(text_len, start + target_chars)
            end = _find_split_end(text, start, raw_end)
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    ChunkDraft(
                        page_or_slide=segment.page_or_slide,
                        content=piece,
                        token_estimate=estimate_tokens(piece),
                    )
                )
            if end >= text_len:
                break

            next_start = max(start + 1, end - overlap_chars)
            # Snap forward slightly to avoid starting mid-word when possible
            if next_start > start + 1 and next_start < end:
                ws_pos = text.find(" ", next_start, min(end, next_start + 64))
                if ws_pos != -1 and ws_pos + 1 < end:
                    next_start = ws_pos + 1
            start = next_start

    return chunks


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def discover_files(docs_root: Path) -> list[DiscoveredFile]:
    """Walk top-level DOCS_ROOT subfolders (e.g. gdrive, onedrive, manual) read-only."""
    supported = set(SUPPORTED_EXTENSIONS)
    discovered: list[DiscoveredFile] = []

    if not docs_root.is_dir():
        return discovered

    source_dirs = sorted(
        (
            entry
            for entry in docs_root.iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
        ),
        key=lambda p: p.name,
    )
    for source_dir in source_dirs:
        source = source_dir.name

        for root, dirnames, filenames in os.walk(source_dir, followlinks=False):
            dirnames.sort()
            filenames.sort()
            root_path = Path(root)
            for name in filenames:
                if name.startswith("~$"):
                    continue
                file_path = root_path / name
                ext = file_path.suffix.lower()
                if ext not in supported:
                    continue
                try:
                    st = file_path.stat()
                except OSError as exc:
                    print(f"Warning: cannot stat {file_path}: {exc}", file=sys.stderr)
                    continue
                if not os.path.isfile(file_path):
                    continue
                rel_path = file_path.relative_to(docs_root).as_posix()
                discovered.append(
                    DiscoveredFile(
                        abs_path=file_path,
                        rel_path=rel_path,
                        source_origin=source,
                        ext=ext,
                        size_bytes=st.st_size,
                        mtime_ns=st.st_mtime_ns,
                    )
                )

    return discovered


class OllamaEmbedder:
    """Batch embedding client for Ollama /api/embed with exponential backoff."""

    def __init__(
        self,
        ollama_url: str = OLLAMA_URL,
        model: str = RAG_EMBED_MODEL,
        embed_dim: int = RAG_EMBED_DIM,
        keep_alive: str = EMBED_KEEP_ALIVE,
        batch_size: int = EMBED_BATCH_SIZE,
        max_retries: int = EMBED_MAX_RETRIES,
        backoff_base: float = EMBED_BACKOFF_BASE_SECONDS,
        timeout: float = EMBED_TIMEOUT_SECONDS,
    ) -> None:
        self.endpoint = f"{ollama_url.rstrip('/')}/api/embed"
        self.model = model
        self.embed_dim = embed_dim
        self.keep_alive = keep_alive
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10.0),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaEmbedder":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _post_batch(self, texts: list[str]) -> list[list[float]]:
        payload = {
            "model": self.model,
            "input": texts,
            "keep_alive": self.keep_alive,
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(self.endpoint, json=payload)
                if resp.status_code == 400 and "context length" in resp.text.lower():
                    raise ValueError(f"Context length exceeded: {resp.text}")
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}: {resp.text[:200]}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()
                embeddings = data.get("embeddings")
                if not isinstance(embeddings, list) or len(embeddings) != len(texts):
                    raise RuntimeError(
                        f"Unexpected Ollama embed response: expected {len(texts)} embeddings"
                    )
                for vec in embeddings:
                    if len(vec) != self.embed_dim:
                        raise RuntimeError(
                            f"Expected {self.embed_dim}-dim embedding, got {len(vec)}"
                        )
                return embeddings
            except ValueError:
                raise
            except (httpx.HTTPError, RuntimeError) as exc:
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    break
                delay = self.backoff_base * (2**attempt)
                print(
                    f"Warning: Ollama embed attempt {attempt + 1}/{self.max_retries} failed ({exc}); "
                    f"retrying in {delay:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(delay)

        raise RuntimeError(f"Ollama embed failed after {self.max_retries} attempts: {last_exc}")

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts in batches, handling context-length edge cases."""
        if not texts:
            return []
        all_embeddings: list[list[float]] = []
        for idx in range(0, len(texts), self.batch_size):
            batch = list(texts[idx : idx + self.batch_size])
            try:
                all_embeddings.extend(self._post_batch(batch))
            except ValueError:
                # One of the items exceeded model context length; fall back item-by-item
                for item in batch:
                    try:
                        all_embeddings.extend(self._post_batch([item]))
                    except ValueError:
                        # Dense non-prose tokens (e.g. hex/logs): try 4000 chars first, then tighter fallbacks
                        embedded = False
                        for trim_limit in (4000, 2400, 1600):
                            if len(item) <= trim_limit:
                                continue
                            try:
                                all_embeddings.extend(self._post_batch([item[:trim_limit]]))
                                embedded = True
                                break
                            except ValueError:
                                continue
                        if not embedded:
                            all_embeddings.extend(self._post_batch([item[:1000]]))
        return all_embeddings


def _load_existing_files(conn: sqlite3.Connection) -> dict[str, sqlite3.Row]:
    rows = conn.execute(
        "SELECT id, rel_path, source_origin, ext, size_bytes, mtime_ns, sha256, chunk_count FROM files"
    ).fetchall()
    return {row["rel_path"]: row for row in rows}


def _delete_file_records(conn: sqlite3.Connection, file_id: int) -> None:
    """Delete chunks_vec, chunks, and files row for file_id inside active transaction."""
    conn.execute(
        "DELETE FROM chunks_vec WHERE chunk_id IN (SELECT id FROM chunks WHERE file_id = ?)",
        (file_id,),
    )
    conn.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
    conn.execute("DELETE FROM files WHERE id = ?", (file_id,))


def _upsert_file_chunks(
    conn: sqlite3.Connection,
    existing_id: int | None,
    file_info: DiscoveredFile,
    sha256: str,
    chunks: Sequence[ChunkDraft],
    embeddings: Sequence[Sequence[float]],
    indexed_at: str,
    *,
    embed_dim: int = RAG_EMBED_DIM,
) -> int:
    """Atomically replace file, chunk, and vector rows for one document."""
    with conn:
        if existing_id is not None:
            conn.execute(
                "DELETE FROM chunks_vec WHERE chunk_id IN (SELECT id FROM chunks WHERE file_id = ?)",
                (existing_id,),
            )
            conn.execute("DELETE FROM chunks WHERE file_id = ?", (existing_id,))
            conn.execute(
                """
                UPDATE files
                SET source_origin = ?, ext = ?, size_bytes = ?, mtime_ns = ?,
                    sha256 = ?, chunk_count = ?, indexed_at = ?
                WHERE id = ?
                """,
                (
                    file_info.source_origin,
                    file_info.ext,
                    file_info.size_bytes,
                    file_info.mtime_ns,
                    sha256,
                    len(chunks),
                    indexed_at,
                    existing_id,
                ),
            )
            file_id = existing_id
        else:
            cur = conn.execute(
                """
                INSERT INTO files (
                    rel_path, source_origin, ext, size_bytes, mtime_ns, sha256, chunk_count, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_info.rel_path,
                    file_info.source_origin,
                    file_info.ext,
                    file_info.size_bytes,
                    file_info.mtime_ns,
                    sha256,
                    len(chunks),
                    indexed_at,
                ),
            )
            file_id = int(cur.lastrowid)

        for chunk_idx, (chunk, vector) in enumerate(zip(chunks, embeddings)):
            cur = conn.execute(
                """
                INSERT INTO chunks (
                    file_id, chunk_index, rel_path, source_origin, ext,
                    page_or_slide, content, token_estimate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_id,
                    chunk_idx,
                    file_info.rel_path,
                    file_info.source_origin,
                    file_info.ext,
                    chunk.page_or_slide,
                    chunk.content,
                    chunk.token_estimate,
                ),
            )
            chunk_id = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, serialize_f32(vector, embed_dim=embed_dim)),
            )

    return file_id


def _set_kb_meta(conn: sqlite3.Connection, key: str, value: str, updated_at: str) -> None:
    conn.execute(
        """
        INSERT INTO kb_meta (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            updated_at = excluded.updated_at
        """,
        (key, value, updated_at),
    )


def _verify_index_embed_model(
    conn: sqlite3.Connection,
    db_path: Path,
    embed_model: str,
    embed_dim: int,
) -> None:
    """Prevent mixing vectors from different embedding models in the same DB."""
    row = conn.execute("SELECT value FROM kb_meta WHERE key = 'embed_model'").fetchone()
    if row is not None and row["value"] != embed_model:
        raise RuntimeError(
            f"Refusing to index into {db_path}: existing kb_meta.embed_model={row['value']!r} "
            f"does not match active RAG_EMBED_MODEL={embed_model!r}."
        )
    dim_row = conn.execute("SELECT value FROM kb_meta WHERE key = 'embed_dim'").fetchone()
    if dim_row is not None and str(dim_row["value"]) != str(embed_dim):
        raise RuntimeError(
            f"Refusing to index into {db_path}: existing kb_meta.embed_dim={dim_row['value']!r} "
            f"does not match active RAG_EMBED_DIM={embed_dim!r}."
        )


def run_index(
    *,
    docs_root: Path = DOCS_ROOT,
    db_path: Path = DB_PATH,
    skipped_log_path: Path = SKIPPED_ENCRYPTED_LOG,
    limit: int | None = None,
    dry_run: bool = False,
    embed_model: str = RAG_EMBED_MODEL,
    embed_dim: int = RAG_EMBED_DIM,
    embed_fn: Callable[[Sequence[str]], list[list[float]]] | None = None,
) -> IndexStats:
    """Run incremental indexing (or dry-run inspection) over DOCS_ROOT."""
    if limit is not None and limit < 0:
        raise ValueError("--limit must be non-negative")

    stats = IndexStats(dry_run=dry_run)
    discovered = discover_files(docs_root)
    stats.scanned = len(discovered)
    seen_rel_paths = {item.rel_path for item in discovered}

    conn: sqlite3.Connection | None = None
    existing_files: dict[str, sqlite3.Row] = {}
    if dry_run:
        if db_path.is_file():
            conn = get_connection(db_path, read_only=True)
            existing_files = _load_existing_files(conn)
    else:
        conn = init_db(db_path)
        _verify_index_embed_model(conn, db_path, embed_model, embed_dim)
        existing_files = _load_existing_files(conn)

    embedder_ctx: OllamaEmbedder | None = None
    if not dry_run and embed_fn is None:
        embedder_ctx = OllamaEmbedder(model=embed_model, embed_dim=embed_dim)
        embed_fn = embedder_ctx.embed_texts

    processed_budget = 0
    try:
        for file_info in discovered:
            existing = existing_files.get(file_info.rel_path)
            if (
                existing is not None
                and existing["size_bytes"] == file_info.size_bytes
                and existing["mtime_ns"] == file_info.mtime_ns
            ):
                stats.unchanged += 1
                continue

            if limit is not None and processed_budget >= limit:
                continue

            try:
                sha256 = compute_sha256(file_info.abs_path)
            except OSError as exc:
                print(f"Warning: failed to read {file_info.abs_path}: {exc}", file=sys.stderr)
                stats.errors += 1
                continue

            if existing is not None and existing["sha256"] == sha256:
                now_iso = datetime.now(timezone.utc).isoformat()
                if not dry_run and conn is not None:
                    with conn:
                        conn.execute(
                            "UPDATE files SET size_bytes = ?, mtime_ns = ?, indexed_at = ? WHERE id = ?",
                            (file_info.size_bytes, file_info.mtime_ns, now_iso, existing["id"]),
                        )
                stats.metadata_only_updated += 1
                continue

            processed_budget += 1

            if dry_run:
                if existing is None:
                    stats.indexed_new += 1
                    print(f"[dry-run] WOULD INDEX (new): {file_info.rel_path}")
                else:
                    stats.reindexed_changed += 1
                    print(f"[dry-run] WOULD REINDEX (changed): {file_info.rel_path}")
                continue

            assert conn is not None and embed_fn is not None
            parse_result = parse_file(file_info.abs_path, skipped_log_path=skipped_log_path)
            if parse_result.skipped_encrypted:
                stats.skipped_encrypted += 1
                print(
                    f"Skipped encrypted/corrupt PDF ({parse_result.skip_reason}): {file_info.rel_path}",
                    file=sys.stderr,
                )
                continue

            chunks = chunk_segments(parse_result.segments)
            doc_title = clean_doc_title(file_info.rel_path)
            embed_inputs = [
                format_document_for_embedding(
                    c.content,
                    title=doc_title,
                    embed_model=embed_model,
                )
                for c in chunks
            ]
            try:
                embeddings = embed_fn(embed_inputs) if chunks else []
            except Exception as exc:
                print(
                    f"Error embedding {file_info.rel_path}: {exc}",
                    file=sys.stderr,
                )
                stats.errors += 1
                continue

            now_iso = datetime.now(timezone.utc).isoformat()
            existing_id = int(existing["id"]) if existing is not None else None
            _upsert_file_chunks(
                conn=conn,
                existing_id=existing_id,
                file_info=file_info,
                sha256=sha256,
                chunks=chunks,
                embeddings=embeddings,
                indexed_at=now_iso,
                embed_dim=embed_dim,
            )
            stats.chunks_written += len(chunks)
            if existing_id is None:
                stats.indexed_new += 1
            else:
                stats.reindexed_changed += 1

        # Prune deleted files ONLY on full scans (when --limit is not set)
        if limit is None:
            deleted_entries = [
                (rel, row)
                for rel, row in existing_files.items()
                if rel not in seen_rel_paths
            ]
            if dry_run:
                for rel, _ in deleted_entries:
                    print(f"[dry-run] WOULD PRUNE (deleted): {rel}")
                stats.pruned_deleted = len(deleted_entries)
            elif conn is not None and deleted_entries:
                with conn:
                    for _, row in deleted_entries:
                        _delete_file_records(conn, int(row["id"]))
                stats.pruned_deleted = len(deleted_entries)

        if not dry_run and conn is not None:
            now_iso = datetime.now(timezone.utc).isoformat()
            doc_scheme = DOC_PREFIX_SCHEME if is_embeddinggemma_model(embed_model) else "none"
            query_scheme = QUERY_PREFIX_SCHEME if is_embeddinggemma_model(embed_model) else "none"
            with conn:
                _set_kb_meta(conn, "embed_model", embed_model, now_iso)
                _set_kb_meta(conn, "embed_dim", str(embed_dim), now_iso)
                _set_kb_meta(conn, "doc_prefix_scheme", doc_scheme, now_iso)
                _set_kb_meta(conn, "query_prefix_scheme", query_scheme, now_iso)
                existing_built_at = conn.execute(
                    "SELECT value FROM kb_meta WHERE key = 'built_at'"
                ).fetchone()
                if existing_built_at is None:
                    _set_kb_meta(conn, "built_at", now_iso, now_iso)
                _set_kb_meta(conn, "last_sync_at", now_iso, now_iso)
                if limit is None:
                    _set_kb_meta(
                        conn,
                        "skipped_encrypted_count",
                        str(stats.skipped_encrypted),
                        now_iso,
                    )
                else:
                    existing_skipped = conn.execute(
                        "SELECT value FROM kb_meta WHERE key = 'skipped_encrypted_count'"
                    ).fetchone()
                    if existing_skipped is None:
                        _set_kb_meta(
                            conn,
                            "skipped_encrypted_count",
                            str(stats.skipped_encrypted),
                            now_iso,
                        )
            conn.commit()
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        if embedder_ctx is not None:
            embedder_ctx.close()
        if conn is not None:
            conn.close()

    return stats


def format_stats(db_path: Path = DB_PATH) -> str:
    """Read and format current SQLite index statistics."""
    if not db_path.is_file():
        return f"Database does not exist yet at {db_path}"

    conn = get_connection(db_path, read_only=True)
    try:
        total_files = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        vec_chunks = conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0]
        by_source = conn.execute(
            "SELECT source_origin, COUNT(*) AS cnt FROM files GROUP BY source_origin ORDER BY source_origin"
        ).fetchall()
        by_ext = conn.execute(
            "SELECT ext, COUNT(*) AS cnt FROM files GROUP BY ext ORDER BY cnt DESC, ext"
        ).fetchall()
        meta_rows = conn.execute("SELECT key, value FROM kb_meta ORDER BY key").fetchall()
    finally:
        conn.close()

    lines = [
        f"Database: {db_path}",
        f"Total indexed files: {total_files}",
        f"Total chunks: {total_chunks} (vec rows: {vec_chunks})",
    ]
    if by_source:
        lines.append(
            "Files by source: " + ", ".join(f"{r['source_origin']}={r['cnt']}" for r in by_source)
        )
    if by_ext:
        lines.append(
            "Files by extension: " + ", ".join(f"{r['ext']}={r['cnt']}" for r in by_ext)
        )
    if meta_rows:
        for row in meta_rows:
            lines.append(f"{row['key']}: {row['value']}")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Incremental RAG knowledge base indexer.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N new/changed files (disables deleted-file pruning).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report planned indexing/pruning without modifying DB or calling Ollama.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Display current knowledge base statistics and exit.",
    )
    parser.add_argument(
        "--docs-root",
        type=Path,
        default=DOCS_ROOT,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DB_PATH,
        help=f"SQLite index database path (default: {DB_PATH}).",
    )
    parser.add_argument(
        "--embed-model",
        default=RAG_EMBED_MODEL,
        help=f"Ollama embedding model name (default: {RAG_EMBED_MODEL}).",
    )
    parser.add_argument(
        "--skipped-log",
        type=Path,
        default=SKIPPED_ENCRYPTED_LOG,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.stats:
        print(format_stats(args.db_path))
        return 0

    stats = run_index(
        docs_root=args.docs_root,
        db_path=args.db_path,
        skipped_log_path=args.skipped_log,
        limit=args.limit,
        dry_run=args.dry_run,
        embed_model=args.embed_model,
    )
    mode = "dry-run" if stats.dry_run else "index"
    print(
        f"[{mode}] scanned={stats.scanned} unchanged={stats.unchanged} "
        f"meta_updated={stats.metadata_only_updated} new={stats.indexed_new} "
        f"changed={stats.reindexed_changed} skipped_encrypted={stats.skipped_encrypted} "
        f"pruned={stats.pruned_deleted} chunks={stats.chunks_written} errors={stats.errors}"
    )
    return 1 if stats.errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
