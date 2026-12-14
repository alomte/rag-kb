"""Read-only MCP server for rag-kb supporting Streamable HTTP (--http) and stdio (--stdio)."""

from __future__ import annotations

import argparse
import copy
import hmac
import json
import logging
import os
import sys
from typing import Any

import anyio
import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

import retrieval
from schema import DB_PATH, MCP_HOST, MCP_PATH, MCP_PORT, RAG_EMBED_DIM, RAG_EMBED_MODEL, load_env

logger = logging.getLogger("rag_kb.mcp_server")

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def _configure_logging(stdio_mode: bool) -> None:
    """Route all application logging strictly to sys.stderr."""
    level = logging.WARNING if stdio_mode else logging.INFO
    logging.basicConfig(
        stream=sys.stderr,
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    if stdio_mode:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("mcp").setLevel(logging.WARNING)


def _build_transport_security() -> TransportSecuritySettings:
    """Configure DNS rebinding protection allowing localhost, Docker DNS, and ai-hub gateway."""
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            "127.0.0.1:*",
            "localhost:*",
            "rag-mcp:*",
            "host.docker.internal:*",
            "0.0.0.0:*",
            "172.18.0.1:*",
            "127.0.0.1",
            "localhost",
            "rag-mcp",
            "host.docker.internal",
            "0.0.0.0",
            "172.18.0.1",
        ],
        allowed_origins=[
            "http://127.0.0.1:*",
            "http://localhost:*",
            "https://localhost:*",
            "http://rag-mcp:*",
            "http://host.docker.internal:*",
            "http://0.0.0.0:*",
            "http://172.18.0.1:*",
        ],
    )


class BearerAuthASGIMiddleware:
    """Pure ASGI middleware enforcing Bearer token authentication on /mcp."""

    def __init__(self, app: ASGIApp, expected_token: str, protected_path: str = MCP_PATH) -> None:
        self.app = app
        self.expected_token = expected_token
        self.protected_path = protected_path.rstrip("/") or "/mcp"

    def _is_protected(self, path: str) -> bool:
        return path == self.protected_path or path.startswith(self.protected_path + "/")

    def _extract_bearer_token(self, scope: Scope) -> str | None:
        for raw_name, raw_value in scope.get("headers", []):
            if raw_name.lower() == b"authorization":
                try:
                    value = raw_value.decode("latin-1").strip()
                except UnicodeDecodeError:
                    return None
                if len(value) >= 7 and value[:7].lower() == "bearer ":
                    token = value[7:].strip()
                    return token or None
                return None
        return None

    async def _send_unauthorized(self, send: Send) -> None:
        body = json.dumps(
            {
                "error": "unauthorized",
                "detail": "Missing or invalid Bearer token",
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if self._is_protected(path):
            presented = self._extract_bearer_token(scope)
            if not presented or not self.expected_token:
                await self._send_unauthorized(send)
                return
            if not hmac.compare_digest(
                presented.encode("utf-8"),
                self.expected_token.encode("utf-8"),
            ):
                await self._send_unauthorized(send)
                return

        await self.app(scope, receive, send)


def create_mcp_server(*, log_level: str = "INFO") -> MCPServer:
    """Create and configure the read-only rag-kb MCPServer instance."""
    mcp = MCPServer(
        name="rag-kb",
        title="RAG Knowledgebase",
        instructions=(
            "Read-only hybrid BM25 + vector search over personal Google Drive, OneDrive, and local "
            "manual documents. Only three tools exist: search_knowledgebase, get_chunk_context, "
            "and kb_stats (there is no view_file or filesystem read tool). Use "
            "search_knowledgebase to find relevant snippets, then call "
            "get_chunk_context(chunk_id=<id>, window=2) using a chunk_id returned by "
            "search_knowledgebase to read surrounding sections of that document, and kb_stats to "
            "inspect indexed document counts."
        ),
        log_level=log_level,  # type: ignore[arg-type]
    )

    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(request: Request) -> Response:
        return JSONResponse(
            {
                "status": "ok",
                "service": "rag-kb",
                "db_exists": DB_PATH.is_file(),
                "embed_model": RAG_EMBED_MODEL,
                "embed_dim": RAG_EMBED_DIM,
            }
        )

    @mcp.tool(
        name="search_knowledgebase",
        description=(
            "Search indexed personal documents using hybrid BM25 keyword search + vector cosine "
            "similarity fused via Reciprocal Rank Fusion (RRF). Optionally filter by source_origin "
            "(e.g. 'gdrive', 'onedrive', 'manual', or any top-level docs subfolder) and/or file "
            "extension (e.g. '.pdf', '.docx'). Only search_knowledgebase, get_chunk_context, and "
            "kb_stats exist (no view_file tool); pass a returned chunk_id to "
            "get_chunk_context(chunk_id=<id>, window=2) to read surrounding sections of that document."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=False,
    )
    async def search_knowledgebase(
        query: str,
        source_filter: str = "",
        ext_filter: str = "",
        top_k: int = 6,
    ) -> str:
        """Search the knowledgebase with hybrid BM25 + vector RRF."""
        return await anyio.to_thread.run_sync(
            lambda: retrieval.search_knowledgebase(
                query=query,
                source_filter=source_filter,
                ext_filter=ext_filter,
                top_k=top_k,
            )
        )

    @mcp.tool(
        name="get_chunk_context",
        description=(
            "Retrieve adjacent chunks [chunk_index - window, chunk_index + window] from the same "
            "document as chunk_id to read surrounding context."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=False,
    )
    async def get_chunk_context(chunk_id: int, window: int = 1) -> str:
        """Return neighboring chunks from the same document."""
        return await anyio.to_thread.run_sync(
            lambda: retrieval.get_chunk_context(chunk_id=chunk_id, window=window)
        )

    @mcp.tool(
        name="kb_stats",
        description=(
            "Return read-only knowledgebase statistics: indexed file counts by source_origin and "
            "extension, total chunk count, embed_model, embed_dim, last sync timestamp, and "
            "skipped encrypted PDF count."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=False,
    )
    async def kb_stats() -> str:
        """Return knowledgebase summary statistics."""
        return await anyio.to_thread.run_sync(retrieval.kb_stats)

    return mcp


def build_http_app(
    *,
    token: str,
    host: str = MCP_HOST,
    log_level: str = "INFO",
) -> ASGIApp:
    """Build the authenticated Streamable HTTP ASGI application."""
    mcp = create_mcp_server(log_level=log_level)
    starlette_app = mcp.streamable_http_app(
        streamable_http_path=MCP_PATH,
        transport_security=_build_transport_security(),
        host=host,
    )
    return BearerAuthASGIMiddleware(
        starlette_app,
        expected_token=token,
        protected_path=MCP_PATH,
    )


def _stderr_uvicorn_log_config() -> dict[str, Any]:
    """Return a uvicorn logging config that sends all logs (including access) to sys.stderr."""
    cfg = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    for handler in cfg.get("handlers", {}).values():
        if isinstance(handler, dict) and handler.get("stream") == "ext://sys.stdout":
            handler["stream"] = "ext://sys.stderr"
    return cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Read-only MCP server for rag-kb.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--http",
        action="store_true",
        help="Run Streamable HTTP server (default).",
    )
    mode_group.add_argument(
        "--stdio",
        action="store_true",
        help="Run MCP server over stdio (JSON-RPC on stdout, logs strictly on stderr).",
    )
    parser.add_argument(
        "--host",
        default=MCP_HOST,
        help=f"Bind host for HTTP mode (default: {MCP_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=MCP_PORT,
        help=f"Bind port for HTTP mode (default: {MCP_PORT}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for rag-kb MCP server."""
    load_env()
    args = parse_args(argv)
    stdio_mode = bool(args.stdio)
    _configure_logging(stdio_mode=stdio_mode)

    if stdio_mode:
        mcp = create_mcp_server(log_level="WARNING")
        mcp.run(transport="stdio")
        return 0

    token = os.environ.get("RAG_MCP_TOKEN", "").strip()
    if not token:
        logger.error("RAG_MCP_TOKEN is not set in environment or .env; refusing to start HTTP server.")
        return 1

    asgi_app = build_http_app(token=token, host=args.host, log_level="INFO")
    logger.info("Starting rag-kb MCP HTTP server on http://%s:%d%s", args.host, args.port, MCP_PATH)
    config = uvicorn.Config(
        asgi_app,
        host=args.host,
        port=args.port,
        log_level="info",
        log_config=_stderr_uvicorn_log_config(),
    )
    server = uvicorn.Server(config)
    anyio.run(server.serve)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
