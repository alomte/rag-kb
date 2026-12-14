"""Hybrid BM25 + vector (RRF) retrieval and stats queries for rag-kb."""

from __future__ import annotations

import logging
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx

from schema import (
    DB_PATH,
    EMBED_KEEP_ALIVE,
    MAX_TOOL_RESPONSE_CHARS,
    OLLAMA_URL,
    RAG_EMBED_DIM,
    RAG_EMBED_MODEL,
    SKIPPED_ENCRYPTED_LOG,
    format_query_for_embedding,
    get_connection,
    serialize_f32,
)

logger = logging.getLogger(__name__)

RRF_K = 60
EMBED_TIMEOUT_SECONDS = 15.0
_TRUNCATION_SUFFIX = "\n...[truncated to 5000 chars]"


class EmbedModelMismatchError(RuntimeError):
    """Raised when an index database's embed_model/dim conflicts with active configuration."""


def cap_response(text: str, max_chars: int = MAX_TOOL_RESPONSE_CHARS) -> str:
    """Cap tool output to max_chars, preferring a clean line boundary."""
    if len(text) <= max_chars:
        return text
    budget = max(0, max_chars - len(_TRUNCATION_SUFFIX))
    cut = text.rfind("\n", 0, budget)
    if cut < budget // 2:
        cut = budget
    return text[:cut].rstrip() + _TRUNCATION_SUFFIX


def escape_fts5_query(query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 MATCH expression.

    Extracts alphanumeric/Unicode word tokens, double-quotes each token so FTS5
    operators (AND/OR/NOT/NEAR) and punctuation (-, :, *, /, .) cannot trigger
    syntax errors or column filters, and joins them with OR so bm25() ranks
    documents matching more terms higher.
    """
    tokens = re.findall(r"[^\W_]+", query, flags=re.UNICODE)
    if not tokens:
        return ""
    quoted = ['"' + tok.replace('"', '""') + '"' for tok in tokens]
    return " OR ".join(quoted)


def _normalize_filters(source_filter: str, ext_filter: str) -> tuple[str, str, str | None]:
    """Normalize source_filter and ext_filter (any top-level docs subfolder is allowed)."""
    src = source_filter.strip()

    ext = ext_filter.strip().lower()
    if ext and not ext.startswith("."):
        ext = f".{ext}"

    return src, ext, None


def embed_query(
    query: str,
    *,
    task: str = "search result",
    ollama_url: str = OLLAMA_URL,
    embed_model: str = RAG_EMBED_MODEL,
    embed_dim: int = RAG_EMBED_DIM,
    keep_alive: str = EMBED_KEEP_ALIVE,
    timeout: float = EMBED_TIMEOUT_SECONDS,
) -> list[float]:
    """Embed a search query via Ollama /api/embed using EmbeddingGemma 2 task prefix when applicable."""
    formatted_input = format_query_for_embedding(
        query,
        task=task,
        embed_model=embed_model,
    )
    url = f"{ollama_url.rstrip('/')}/api/embed"
    payload = {
        "model": embed_model,
        "input": formatted_input,
        "keep_alive": keep_alive,
    }
    resp = httpx.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    embeddings = data.get("embeddings")
    if not embeddings or not isinstance(embeddings, list):
        raise ValueError(f"Unexpected Ollama /api/embed response keys: {list(data.keys())}")
    vec = embeddings[0]
    if len(vec) != embed_dim:
        raise ValueError(f"Expected {embed_dim}-dim embedding, got {len(vec)}")
    return vec


def _verify_embed_model_compatibility(
    conn: sqlite3.Connection,
    *,
    db_path: Path,
    expected_model: str,
    expected_dim: int,
) -> None:
    """Verify kb_meta.embed_model (and dim) match active config before vector queries."""
    meta_rows = conn.execute(
        "SELECT key, value FROM kb_meta WHERE key IN ('embed_model', 'embed_dim')"
    ).fetchall()
    meta = {row["key"]: row["value"] for row in meta_rows}

    recorded_model = meta.get("embed_model")
    if recorded_model is not None:
        if recorded_model != expected_model:
            raise EmbedModelMismatchError(
                f"Embedding model mismatch for {db_path}: index kb_meta.embed_model="
                f"{recorded_model!r} != active RAG_EMBED_MODEL={expected_model!r}."
            )
    else:
        has_files = conn.execute("SELECT 1 FROM files LIMIT 1").fetchone() is not None
        if has_files and expected_model != "nomic-embed-text":
            raise EmbedModelMismatchError(
                f"Embedding model mismatch for {db_path}: index has no kb_meta.embed_model "
                f"(legacy nomic-embed-text), which does not match active RAG_EMBED_MODEL={expected_model!r}."
            )

    recorded_dim = meta.get("embed_dim")
    if recorded_dim is not None and str(recorded_dim) != str(expected_dim):
        raise EmbedModelMismatchError(
            f"Embedding dimension mismatch for {db_path}: index kb_meta.embed_dim="
            f"{recorded_dim!r} != active RAG_EMBED_DIM={expected_dim!r}."
        )


def _bm25_search(
    conn: sqlite3.Connection,
    fts_query: str,
    source_filter: str,
    ext_filter: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Run FTS5 BM25 search over chunks_fts joined with chunks."""
    if not fts_query:
        return []

    clauses = ["chunks_fts MATCH ?"]
    params: list[Any] = [fts_query]
    if source_filter:
        clauses.append("LOWER(c.source_origin) = LOWER(?)")
        params.append(source_filter)
    if ext_filter:
        clauses.append("c.ext = ?")
        params.append(ext_filter)

    where_sql = " AND ".join(clauses)
    params.append(limit)

    sql = f"""
        SELECT
            c.id AS chunk_id,
            c.file_id,
            c.chunk_index,
            c.rel_path,
            c.source_origin,
            c.ext,
            c.page_or_slide,
            c.content,
            bm25(chunks_fts) AS bm25_score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        WHERE {where_sql}
        ORDER BY bm25_score ASC
        LIMIT ?
    """
    rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def _vector_search(
    conn: sqlite3.Connection,
    query_vec_blob: bytes,
    source_filter: str,
    ext_filter: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Run sqlite-vec cosine KNN search over chunks_vec joined with chunks.

    Note: sqlite-vec applies k = ? before JOIN WHERE filters, so when filters
    are active we over-fetch and expand up to the total vector count if needed.
    """
    has_filter = bool(source_filter or ext_filter)
    total_vec_row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
    total_chunks = int(total_vec_row["cnt"]) if total_vec_row else 0
    if total_chunks == 0:
        return []

    clauses = ["v.embedding MATCH ?", "k = ?"]
    filter_params: list[Any] = []
    if source_filter:
        clauses.append("LOWER(c.source_origin) = LOWER(?)")
        filter_params.append(source_filter)
    if ext_filter:
        clauses.append("c.ext = ?")
        filter_params.append(ext_filter)

    where_sql = " AND ".join(clauses)
    sql = f"""
        SELECT
            v.chunk_id,
            v.distance,
            c.file_id,
            c.chunk_index,
            c.rel_path,
            c.source_origin,
            c.ext,
            c.page_or_slide,
            c.content
        FROM chunks_vec v
        JOIN chunks c ON c.id = v.chunk_id
        WHERE {where_sql}
        ORDER BY v.distance ASC
    """

    if not has_filter:
        fetch_k = min(limit, total_chunks)
        rows = conn.execute(sql, [query_vec_blob, fetch_k, *filter_params]).fetchall()
        return [dict(row) for row in rows[:limit]]

    fetch_k = min(total_chunks, max(limit * 10, 250))
    rows = conn.execute(sql, [query_vec_blob, fetch_k, *filter_params]).fetchall()
    if len(rows) < limit and fetch_k < total_chunks:
        fetch_k = min(total_chunks, 2500)
        rows = conn.execute(sql, [query_vec_blob, fetch_k, *filter_params]).fetchall()
    return [dict(row) for row in rows[:limit]]


def _collapse_whitespace(text: str) -> str:
    """Collapse excessive blank lines/whitespace for readable compact snippets."""
    lines = [line.strip() for line in text.splitlines()]
    compact = "\n".join(line for line in lines if line)
    return compact.strip()


def _format_search_results(
    query: str,
    results: list[dict[str, Any]],
    *,
    source_filter: str,
    ext_filter: str,
    vec_fallback_note: str | None = None,
) -> str:
    """Format hybrid RRF results within MAX_TOOL_RESPONSE_CHARS."""
    filters: list[str] = []
    if source_filter:
        filters.append(f"source={source_filter}")
    if ext_filter:
        filters.append(f"ext={ext_filter}")
    filter_desc = f" ({', '.join(filters)})" if filters else ""

    header_lines = [f'Found {len(results)} result(s) for "{query}"{filter_desc}:']
    if vec_fallback_note:
        header_lines.append(vec_fallback_note)
    header = "\n".join(header_lines)

    if not results:
        return cap_response(f"{header}\nNo matching chunks found.")

    # Allocate snippet budget evenly so every ranked hit remains visible under the 5000-char cap.
    overhead_per_item = 145
    available = max(600, MAX_TOOL_RESPONSE_CHARS - len(header) - 40)
    per_snippet_budget = max(180, (available // len(results)) - overhead_per_item)

    blocks: list[str] = [header]
    for idx, item in enumerate(results, start=1):
        loc = item.get("page_or_slide") or "n/a"
        snippet = _collapse_whitespace(str(item.get("content", "")))
        if len(snippet) > per_snippet_budget:
            snippet = snippet[: max(0, per_snippet_budget - 3)].rstrip() + "..."
        meta_line = (
            f"[{idx}] score={item['rrf_score']:.4f} | chunk_id={item['chunk_id']} | "
            f"source={item['source_origin']} | path={item['rel_path']} | loc={loc}"
        )
        blocks.append(f"{meta_line}\n{snippet}")

    return cap_response("\n\n".join(blocks))


def retrieve_chunks(
    query: str,
    source_filter: str = "",
    ext_filter: str = "",
    top_k: int = 6,
    *,
    task: str = "search result",
    db_path: Path | str = DB_PATH,
    embed_model: str = RAG_EMBED_MODEL,
    embed_dim: int = RAG_EMBED_DIM,
    embed_fn: Any = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Run hybrid BM25 + vector RRF search and return structured chunk dicts."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return [], None

    src, ext, filter_err = _normalize_filters(source_filter, ext_filter)
    if filter_err:
        raise ValueError(filter_err)

    clamped_k = max(1, min(int(top_k), 20))
    candidate_k = max(clamped_k * 4, 24)

    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"Knowledgebase index not found at {path}. Run the indexer first.")

    fts_query = escape_fts5_query(cleaned_query)

    with closing(get_connection(path, read_only=True)) as conn:
        _verify_embed_model_compatibility(
            conn,
            db_path=path,
            expected_model=embed_model,
            expected_dim=embed_dim,
        )
        bm25_rows = _bm25_search(conn, fts_query, src, ext, candidate_k)

        vec_rows: list[dict[str, Any]] = []
        vec_fallback_note: str | None = None
        try:
            if embed_fn is not None:
                query_vec = embed_fn(cleaned_query)
            else:
                query_vec = embed_query(
                    cleaned_query,
                    task=task,
                    embed_model=embed_model,
                    embed_dim=embed_dim,
                )
            query_blob = serialize_f32(query_vec, embed_dim=embed_dim)
            vec_rows = _vector_search(conn, query_blob, src, ext, candidate_k)
        except Exception as exc:
            logger.warning("Vector search failed (%s); falling back to BM25 only.", exc)
            vec_fallback_note = "[Note: vector embedding unavailable; showing BM25 lexical results only.]"

    by_id: dict[int, dict[str, Any]] = {}
    bm25_ranks: dict[int, int] = {}
    vec_ranks: dict[int, int] = {}

    for rank, row in enumerate(bm25_rows, start=1):
        cid = int(row["chunk_id"])
        bm25_ranks[cid] = rank
        by_id.setdefault(cid, row)

    for rank, row in enumerate(vec_rows, start=1):
        cid = int(row["chunk_id"])
        vec_ranks[cid] = rank
        by_id.setdefault(cid, row)

    scored: list[dict[str, Any]] = []
    for cid, row in by_id.items():
        rrf_score = 0.0
        if cid in bm25_ranks:
            rrf_score += 1.0 / (RRF_K + bm25_ranks[cid])
        if cid in vec_ranks:
            rrf_score += 1.0 / (RRF_K + vec_ranks[cid])
        best_rank = min(bm25_ranks.get(cid, 10**9), vec_ranks.get(cid, 10**9))
        entry = dict(row)
        entry["rrf_score"] = rrf_score
        entry["_best_rank"] = best_rank
        scored.append(entry)

    scored.sort(key=lambda item: (-item["rrf_score"], item["_best_rank"], int(item["chunk_id"])))
    return scored[:clamped_k], vec_fallback_note


def search_knowledgebase(
    query: str,
    source_filter: str = "",
    ext_filter: str = "",
    top_k: int = 6,
    *,
    task: str = "search result",
    db_path: Path | str = DB_PATH,
    embed_model: str = RAG_EMBED_MODEL,
    embed_dim: int = RAG_EMBED_DIM,
    embed_fn: Any = None,
) -> str:
    """Search the knowledgebase using hybrid BM25 + vector cosine similarity fused via RRF."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return "Please provide a non-empty search query."

    src, ext, filter_err = _normalize_filters(source_filter, ext_filter)
    if filter_err:
        return filter_err

    try:
        top_results, vec_fallback_note = retrieve_chunks(
            cleaned_query,
            source_filter=src,
            ext_filter=ext,
            top_k=top_k,
            task=task,
            db_path=db_path,
            embed_model=embed_model,
            embed_dim=embed_dim,
            embed_fn=embed_fn,
        )
    except FileNotFoundError as exc:
        return str(exc)
    except sqlite3.Error as exc:
        logger.error("Database error during search_knowledgebase: %s", exc)
        return f"Knowledgebase search failed due to database error: {exc}"

    return _format_search_results(
        cleaned_query,
        top_results,
        source_filter=src,
        ext_filter=ext,
        vec_fallback_note=vec_fallback_note,
    )


def get_chunk_context(
    chunk_id: int,
    window: int = 1,
    *,
    db_path: Path | str = DB_PATH,
) -> str:
    """Return adjacent chunks [chunk_index - window, chunk_index + window] from the same document."""
    path = Path(db_path)
    if not path.is_file():
        return f"Knowledgebase index not found at {path}. Run the indexer first."

    clamped_window = max(0, min(int(window), 10))
    target_id = int(chunk_id)

    try:
        with closing(get_connection(path, read_only=True)) as conn:
            target = conn.execute(
                """
                SELECT id, file_id, chunk_index, rel_path, source_origin, ext, page_or_slide, content
                FROM chunks
                WHERE id = ?
                """,
                (target_id,),
            ).fetchone()
            if target is None:
                return f"Chunk {target_id} not found."

            low = max(0, int(target["chunk_index"]) - clamped_window)
            high = int(target["chunk_index"]) + clamped_window

            rows = conn.execute(
                """
                SELECT id, file_id, chunk_index, rel_path, source_origin, ext, page_or_slide, content
                FROM chunks
                WHERE file_id = ? AND chunk_index BETWEEN ? AND ?
                ORDER BY chunk_index ASC
                """,
                (target["file_id"], low, high),
            ).fetchall()
    except sqlite3.Error as exc:
        logger.error("Database error during get_chunk_context: %s", exc)
        return f"Failed to load chunk context due to database error: {exc}"

    header = (
        f"Context for chunk_id={target['id']} (chunk_index={target['chunk_index']}, "
        f"window=+/-{clamped_window}) | source={target['source_origin']} | "
        f"path={target['rel_path']}"
    )

    sections: list[str] = [header]
    for row in rows:
        marker = " [TARGET]" if int(row["id"]) == target_id else ""
        loc = row["page_or_slide"] or "n/a"
        sections.append(
            f"--- chunk_id={row['id']} | index={row['chunk_index']} | loc={loc}{marker} ---\n"
            f"{str(row['content']).strip()}"
        )

    return cap_response("\n\n".join(sections))


def _count_skipped_encrypted_log(log_path: Path) -> int:
    """Count non-empty entries in skipped_encrypted.log if readable."""
    if not log_path.is_file():
        return 0
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def kb_stats(
    *,
    db_path: Path | str = DB_PATH,
    skipped_log_path: Path | str = SKIPPED_ENCRYPTED_LOG,
) -> str:
    """Return indexed file counts by source_origin and extension, total chunks, last sync, and skipped encrypted count."""
    path = Path(db_path)
    if not path.is_file():
        return f"Knowledgebase index not found at {path}. Run the indexer first."

    try:
        with closing(get_connection(path, read_only=True)) as conn:
            totals = conn.execute(
                "SELECT COUNT(*) AS file_count, COALESCE(SUM(size_bytes), 0) AS total_bytes FROM files"
            ).fetchone()
            total_chunks_row = conn.execute("SELECT COUNT(*) AS chunk_count FROM chunks").fetchone()
            by_source = conn.execute(
                """
                SELECT source_origin, COUNT(*) AS file_count, COALESCE(SUM(chunk_count), 0) AS chunk_count
                FROM files
                GROUP BY source_origin
                ORDER BY source_origin ASC
                """
            ).fetchall()
            by_ext = conn.execute(
                """
                SELECT ext, COUNT(*) AS file_count, COALESCE(SUM(chunk_count), 0) AS chunk_count
                FROM files
                GROUP BY ext
                ORDER BY file_count DESC, ext ASC
                """
            ).fetchall()
            meta_rows = conn.execute("SELECT key, value, updated_at FROM kb_meta").fetchall()
    except sqlite3.Error as exc:
        logger.error("Database error during kb_stats: %s", exc)
        return f"Failed to load knowledgebase stats due to database error: {exc}"

    meta = {row["key"]: (row["value"], row["updated_at"]) for row in meta_rows}
    last_sync = "never"
    for key in ("last_sync_at", "last_sync", "last_indexed_at"):
        if key in meta:
            last_sync = meta[key][0]
            break

    skipped_count: int
    if "skipped_encrypted_count" in meta:
        try:
            skipped_count = int(meta["skipped_encrypted_count"][0])
        except ValueError:
            skipped_count = _count_skipped_encrypted_log(Path(skipped_log_path))
    else:
        skipped_count = _count_skipped_encrypted_log(Path(skipped_log_path))

    total_files = int(totals["file_count"]) if totals else 0
    total_bytes = int(totals["total_bytes"]) if totals else 0
    total_chunks = int(total_chunks_row["chunk_count"]) if total_chunks_row else 0

    embed_model = (
        meta["embed_model"][0]
        if "embed_model" in meta
        else ("unrecorded (legacy nomic-embed-text)" if total_files > 0 else RAG_EMBED_MODEL)
    )
    embed_dim = meta["embed_dim"][0] if "embed_dim" in meta else str(RAG_EMBED_DIM)
    built_at = meta["built_at"][0] if "built_at" in meta else None

    lines = [
        "Knowledgebase Statistics:",
        f"- Total indexed files: {total_files} ({total_bytes / (1024 * 1024):.2f} MiB)",
        f"- Total chunks: {total_chunks}",
        f"- embed_model: {embed_model}",
        f"- embed_dim: {embed_dim}",
        f"- Last sync timestamp: {last_sync}",
        f"- Skipped encrypted PDFs: {skipped_count}",
    ]
    if built_at:
        lines.insert(5, f"- Built at: {built_at}")
    lines.extend([
        "",
        "Files by source_origin:",
    ])
    if by_source:
        for row in by_source:
            lines.append(
                f"  - {row['source_origin']}: {row['file_count']} file(s), {row['chunk_count']} chunk(s)"
            )
    else:
        lines.append("  - (none)")

    lines.append("")
    lines.append("Files by extension:")
    if by_ext:
        for row in by_ext:
            lines.append(f"  - {row['ext']}: {row['file_count']} file(s), {row['chunk_count']} chunk(s)")
    else:
        lines.append("  - (none)")

    return cap_response("\n".join(lines))
