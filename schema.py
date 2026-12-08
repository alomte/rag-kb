"""Shared SQLite schema, WAL pragmas, and path/runtime contract for rag-kb."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Sequence

import sqlite_vec

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback when dotenv isn't installed
    load_dotenv = None

PROJECT_DIR = Path(__file__).resolve().parent
ENV_PATH = PROJECT_DIR / ".env"


def load_env(env_path: Path = ENV_PATH) -> None:
    """Load environment variables from .env without overriding existing env vars."""
    if not env_path.is_file():
        return
    if load_dotenv is not None:
        load_dotenv(env_path, override=False)
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()

DOCS_ROOT = Path(os.environ.get("RAG_DOCS_ROOT", "/mnt/vm-storage/rag-docs"))
INDEX_DIR = Path(os.environ.get("RAG_INDEX_DIR", "/mnt/vm-storage/rag-index"))
DB_PATH = Path(os.environ.get("RAG_DB_PATH", str(INDEX_DIR / "rag.db")))
SKIPPED_ENCRYPTED_LOG = Path(
    os.environ.get("RAG_SKIPPED_LOG", str(INDEX_DIR / "skipped_encrypted.log"))
)
SYNC_LOG_PATH = Path(os.environ.get("RAG_SYNC_LOG", str(INDEX_DIR / "sync.log")))

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://192.168.29.113:11434").rstrip("/")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
EMBED_KEEP_ALIVE = os.environ.get("EMBED_KEEP_ALIVE", "5m")
EMBED_DIM = 768

VALID_SOURCES: tuple[str, ...] = ("gdrive", "onedrive", "manual")
SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".doc",
    ".pptx",
    ".xlsx",
    ".xls",
    ".csv",
    ".txt",
    ".md",
    ".html",
    ".mhtml",
    ".epub",
    ".rtf",
)

MCP_HOST = os.environ.get("RAG_MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.environ.get("RAG_MCP_PORT", "8100"))
MCP_PATH = "/mcp"
MAX_TOOL_RESPONSE_CHARS = 5000

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS kb_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path TEXT NOT NULL UNIQUE,
    source_origin TEXT NOT NULL CHECK(length(trim(source_origin)) > 0),
    ext TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    indexed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_files_source_ext ON files(source_origin, ext);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    rel_path TEXT NOT NULL,
    source_origin TEXT NOT NULL,
    ext TEXT NOT NULL,
    page_or_slide TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    UNIQUE(file_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_source_ext ON chunks(source_origin, ext);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    rel_path,
    page_or_slide,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content, rel_path, page_or_slide)
    VALUES (new.id, new.content, new.rel_path, new.page_or_slide);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, rel_path, page_or_slide)
    VALUES ('delete', old.id, old.content, old.rel_path, old.page_or_slide);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, rel_path, page_or_slide)
    VALUES ('delete', old.id, old.content, old.rel_path, old.page_or_slide);
    INSERT INTO chunks_fts(rowid, content, rel_path, page_or_slide)
    VALUES (new.id, new.content, new.rel_path, new.page_or_slide);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[{EMBED_DIM}] distance_metric=cosine
);
"""


def get_connection(db_path: Path | str = DB_PATH, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection with sqlite-vec loaded and appropriate pragmas."""
    path = Path(db_path)
    if read_only:
        if os.access(path.parent, os.W_OK):
            try:
                conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
                conn.execute("PRAGMA query_only = ON;")
            except sqlite3.OperationalError:
                conn = sqlite3.connect(
                    f"file:{path}?mode=ro&immutable=1", uri=True, check_same_thread=False
                )
                conn.execute("PRAGMA query_only = ON;")
        else:
            conn = sqlite3.connect(
                f"file:{path}?mode=ro&immutable=1", uri=True, check_same_thread=False
            )
            conn.execute("PRAGMA query_only = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
    else:
        conn = sqlite3.connect(str(path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA recursive_triggers = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")

    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def _migrate_files_table_if_needed(conn: sqlite3.Connection) -> None:
    """Drop legacy ('gdrive', 'onedrive') CHECK constraint on files.source_origin if present."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'files'"
    ).fetchone()
    if row is None:
        return
    table_sql = str(row["sql"] or "")
    if "IN ('gdrive', 'onedrive')" not in table_sql and 'IN ("gdrive", "onedrive")' not in table_sql:
        return

    conn.execute("PRAGMA foreign_keys = OFF;")
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE files_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rel_path TEXT NOT NULL UNIQUE,
                    source_origin TEXT NOT NULL CHECK(length(trim(source_origin)) > 0),
                    ext TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    indexed_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO files_new(
                    id, rel_path, source_origin, ext, size_bytes, mtime_ns, sha256, chunk_count, indexed_at
                )
                SELECT
                    id, rel_path, source_origin, ext, size_bytes, mtime_ns, sha256, chunk_count, indexed_at
                FROM files
                """
            )
            conn.execute("DROP TABLE files;")
            conn.execute("ALTER TABLE files_new RENAME TO files;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_files_source_ext ON files(source_origin, ext);"
            )
    finally:
        conn.execute("PRAGMA foreign_keys = ON;")

    fk_errors = conn.execute("PRAGMA foreign_key_check;").fetchall()
    if fk_errors:
        raise RuntimeError(f"Foreign key check failed after files migration: {fk_errors}")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")


def init_db(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Initialize rag.db schema in WAL mode and return an open read-write connection."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(path, read_only=False)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    _migrate_files_table_if_needed(conn)
    return conn


def serialize_f32(vector: Sequence[float]) -> bytes:
    """Serialize a 768-dim float vector for sqlite-vec insertion/querying."""
    if len(vector) != EMBED_DIM:
        raise ValueError(f"Expected {EMBED_DIM}-dim embedding, got {len(vector)}")
    return sqlite_vec.serialize_float32(list(vector))
