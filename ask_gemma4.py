#!/usr/bin/env python3
"""Grounded local RAG Q&A CLI powered by Gemma 4 on AjMacM4 Ollama."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

import httpx

import retrieval
from schema import DB_PATH, OLLAMA_URL, QUERY_TASKS, RAG_EMBED_DIM, RAG_EMBED_MODEL, RAG_LLM_MODEL

CHAT_TIMEOUT_SECONDS = 180.0
DEFAULT_KEEP_ALIVE = "10m"
DEFAULT_TEMPERATURE = 0.2

SYSTEM_PROMPT = (
    "You are a precise local knowledgebase assistant. Answer the user's question strictly "
    "using ONLY the provided retrieved document excerpts.\n"
    "Rules:\n"
    "1. Every factual claim must include an inline citation in the exact format "
    "[<rel_path> | <loc> | chunk_id=<id>].\n"
    "2. Do not invent facts, numbers, dates, or file paths not present in the excerpts.\n"
    "3. If the excerpts do not contain enough information to answer, clearly state what is "
    "missing rather than guessing."
)


def _format_context_block(chunks: Sequence[dict[str, Any]]) -> str:
    """Format retrieved chunks into numbered citation blocks for Gemma 4."""
    sections: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        loc = item.get("page_or_slide") or "n/a"
        header = (
            f"[{idx}] source={item['source_origin']} | path={item['rel_path']} | "
            f"loc={loc} | chunk_id={item['chunk_id']} | rrf_score={item['rrf_score']:.4f}"
        )
        body = str(item.get("content", "")).strip()
        sections.append(f"{header}\n{body}")
    return "\n\n---\n\n".join(sections)


def ask_gemma4(
    question: str,
    *,
    db_path: Path | str = DB_PATH,
    top_k: int = 6,
    source_filter: str = "",
    ext_filter: str = "",
    task: str = "question answering",
    think: bool = False,
    llm_model: str = RAG_LLM_MODEL,
    embed_model: str = RAG_EMBED_MODEL,
    embed_dim: int = RAG_EMBED_DIM,
    ollama_url: str = OLLAMA_URL,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    temperature: float = DEFAULT_TEMPERATURE,
    show_context: bool = False,
) -> dict[str, Any]:
    """Retrieve relevant chunks and generate a grounded, cited answer via Ollama /api/chat."""
    chunks, fallback_note = retrieval.retrieve_chunks(
        question,
        source_filter=source_filter,
        ext_filter=ext_filter,
        top_k=top_k,
        task=task,
        db_path=db_path,
        embed_model=embed_model,
        embed_dim=embed_dim,
    )

    if fallback_note:
        print(fallback_note, file=sys.stderr)

    if not chunks:
        return {
            "answer": "No matching documents found in the knowledgebase for that query.",
            "thinking": "",
            "chunks": [],
        }

    context_block = _format_context_block(chunks)
    if show_context:
        print("=== Retrieved Context ===", file=sys.stderr)
        print(context_block, file=sys.stderr)
        print("=========================", file=sys.stderr)

    user_prompt = (
        f"Retrieved Knowledgebase Excerpts:\n\n{context_block}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer strictly from the excerpts above with inline citations:"
    )

    payload = {
        "model": llm_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": bool(think),
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
        },
    }

    url = f"{ollama_url.rstrip('/')}/api/chat"
    resp = httpx.post(url, json=payload, timeout=CHAT_TIMEOUT_SECONDS)
    resp.raise_for_status()
    data = resp.json()
    message = data.get("message") or {}

    return {
        "answer": str(message.get("content") or "").strip(),
        "thinking": str(message.get("thinking") or "").strip(),
        "chunks": chunks,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query rag-kb and generate a grounded, cited answer via Gemma 4 on Ollama."
    )
    parser.add_argument("question", help="Natural-language question to answer from the knowledgebase.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DB_PATH,
        help=f"SQLite index database path (default: {DB_PATH}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Number of top hybrid-ranked chunks to retrieve (default: 6).",
    )
    parser.add_argument(
        "--source",
        default="",
        help="Optional source_origin filter (e.g. gdrive, onedrive, manual).",
    )
    parser.add_argument(
        "--ext",
        default="",
        help="Optional file extension filter (e.g. .pdf, .docx).",
    )
    parser.add_argument(
        "--task",
        choices=sorted(QUERY_TASKS.keys()),
        default="question answering",
        help="EmbeddingGemma 2 query task prefix (default: 'question answering').",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable Gemma 4 thinking mode (default: disabled).",
    )
    parser.add_argument(
        "--model",
        default=RAG_LLM_MODEL,
        help=f"Ollama generation model (default: {RAG_LLM_MODEL}).",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Print retrieved chunks to stderr before generating the answer.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        result = ask_gemma4(
            args.question,
            db_path=args.db_path,
            top_k=args.top_k,
            source_filter=args.source,
            ext_filter=args.ext,
            task=args.task,
            think=args.think,
            llm_model=args.model,
            show_context=args.show_context,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.think and result["thinking"]:
        print("=== Thinking ===", file=sys.stderr)
        print(result["thinking"], file=sys.stderr)
        print("================", file=sys.stderr)

    print(result["answer"])
    chunks = result["chunks"]
    if chunks:
        print("\nSources:")
        for idx, item in enumerate(chunks, start=1):
            loc = item.get("page_or_slide") or "n/a"
            print(
                f"  [{idx}] {item['rel_path']} (loc={loc}, chunk_id={item['chunk_id']}, "
                f"source={item['source_origin']}, rrf={item['rrf_score']:.4f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
