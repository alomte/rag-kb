# Personal RAG Knowledgebase (`rag-kb`)

A zero-duplication, in-place personal Retrieval-Augmented Generation (RAG) pipeline on Linux (Kubuntu) that mirrors filtered documents from Google Drive and Microsoft OneDrive via split per-remote `rclone` syncs (preserving local-only folders such as `manual/`), builds a hybrid **SQLite FTS5 (BM25) + `sqlite-vec`** index using local Ollama embeddings (`embeddinggemma-2:latest`, 768-dim), provides grounded local RAG Q&A via **`gemma4-12b-rag:latest`** (`ask_gemma4.py`), and serves read-only search tools over **MCP 2.x** (`--http` Streamable HTTP and `--stdio`) to **Open WebUI**, **Antigravity**, and **Hermes Agent**.

---

## Architecture

```text
  Google Drive (gdrive-ro)              OneDrive (onedrive)
             │                                   │
             ▼  rclone sync (rag-filters.txt)    ▼  rclone sync (rag-filters.txt)
     /mnt/vm-storage/rag-docs/gdrive/    .../onedrive/      .../manual/ (local-only, untouched by rclone)
                         \                      │               /
                          └─────────────────────┼──────────────┘
                                                ▼  indexer.py (incremental mtime/size check)
           • PyMuPDF + pymupdf4llm (digital PDFs)
           • RapidOCR ONNX CPU fallback (< 40 chars/page, capped at MAX_OCR_PAGES=20)
           • python-docx / python-pptx / openpyxl / BeautifulSoup
                        │
                        ▼  Ollama /api/embed (embeddinggemma-2:latest, 768-dim, title/text prefix)
              AjMacM4 (192.168.29.113:11434)
                        │
                        ▼
           /mnt/vm-storage/rag-index/rag.db  (SQLite WAL: FTS5 + sqlite-vec)
                        │  opened strictly read-only (?mode=ro)
                        ├──▶ ask_gemma4.py  → Ollama /api/chat (gemma4-12b-rag:latest, 32K ctx)
                        ▼
                 mcp_server.py (MCP 2.x)
                 ├── --http  → Docker ai-hub (http://rag-mcp:8100/mcp, Bearer auth) → Open WebUI
                 └── --stdio → Local JSON-RPC over stdin/stdout                     → Antigravity / Hermes
```

---

## Key Features

- **Zero File Duplication:** Original synced files stay untouched in `/mnt/vm-storage/rag-docs`; `rag.db` stores only extracted text chunks, metadata, and 768-dim vectors (~190 MiB for ~2.6K+ documents).
- **Media-Filtered Cloud Sync & Local-Only Folder:** `rag-filters.txt` excludes OneDrive's locked `Personal Vault` and `EBooks`, plus photos, videos, archives, and binaries before transfer, mirroring only RAG-worthy document formats (`.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.txt`, `.md`, `.html`, `.mhtml`, `.epub`, `.rtf`) and auto-exporting Google Docs/Sheets/Slides. Split per-remote `rclone sync` targets keep `/mnt/vm-storage/rag-docs/manual/` (and any other local-only top-level subfolder) completely untouched while `indexer.py` indexes every top-level subfolder.
- **Selective OCR & Resilient Parsing:** Digital PDFs extract cleanly via `pymupdf4llm`; only image-only pages (`< 40` chars) invoke `rapidocr-onnxruntime` on CPU (capped at `MAX_OCR_PAGES = 20` per PDF, logging huge scanned PDFs to `skipped_large_ocr.log`). Encrypted or unreadable PDFs are logged to `skipped_encrypted.log` without interrupting runs.
- **Hybrid Retrieval (RRF):** Combines SQLite `FTS5` lexical matching with `sqlite-vec` cosine similarity fused via Reciprocal Rank Fusion (RRF), capped at 5,000 characters per tool response to protect local LLM context budgets.
- **Dual-Transport MCP 2.x Server:** Serves Streamable HTTP with Bearer authentication for Dockerized Open WebUI and clean `--stdio` JSON-RPC (all logs on `stderr`) for desktop/CLI agents.
- **Overnight Automation:** Runs via a persistent `systemd` user timer at `02:00` IST with `flock` overlap protection and an Ollama reachability pre-check.

---

## Repository Layout

```text
rag-kb/
├── .env                       # Local Bearer token & host vars (gitignored, chmod 600)
├── .env.example               # Tracked environment template
├── .gitignore                 # Excludes .env, .venv/, *.db, logs, caches, passwords.txt
├── README.md                  # Architecture, setup, operations & security guide
├── requirements.txt           # Python dependencies snapshot
├── schema.py                  # Shared SQLite WAL, FTS5, and sqlite-vec schema contract
├── indexer.py                 # Incremental in-place parser, chunker & Ollama embedder
├── retrieval.py               # Hybrid BM25 + sqlite-vec RRF search engine (read-only)
├── ask_gemma4.py              # Grounded local RAG Q&A CLI (gemma4-12b-rag:latest)
├── unlock_pdfs.py             # Batch password-protected PDF unlocker into manual/
├── mcp_server.py              # Dual-transport MCP 2.x server (--http / --stdio)
├── parsers/                   # Format-specific extractors (PDF/OCR, Office, web/text)
├── rag-filters.txt            # rclone include/exclude rules (skips media & Personal Vault)
├── sync_and_index.sh          # flock-guarded rclone sync + incremental indexer wrapper
├── deploy/
│   ├── Dockerfile.mcp         # Container image for Streamable HTTP MCP service
│   └── docker-compose.mcp.yml # Attaches rag-mcp to existing Docker ai-hub network
├── scripts/
│   └── verify_mcp.sh          # End-to-end HTTP 401/200 (from open-webui) + stdio test
├── systemd/
│   ├── rag-sync.service       # User systemd oneshot service reference
│   └── rag-sync.timer         # Daily 02:00 IST persistent timer reference
└── docs/
    ├── rclone_setup.md        # Step-by-step gdrive-ro, onedrive & rag-combined setup
    └── clients.md             # Open WebUI, Antigravity & Hermes MCP registration configs
```

---

## Exposed MCP Tools

| Tool | Purpose |
| :--- | :--- |
| `search_knowledgebase(query, source_filter="", ext_filter="", top_k=6)` | Hybrid BM25 + vector search with RRF fusion; filterable by `source_origin` (`gdrive`, `onedrive`, `manual`, etc.) and extension, returning snippets with `rel_path`, `source_origin`, `page_or_slide`, `chunk_id`, and score. |
| `get_chunk_context(chunk_id, window=1)` | Fetches adjacent chunks from the same document for expanded reading. |
| `kb_stats()` | Returns indexed file counts by origin/extension, total chunks, `embed_model`, `embed_dim`, last sync timestamp, and skipped encrypted PDF count. |

---

## Quick Setup

1. **Create virtual environment and configure secrets:**
   ```bash
   python3 -m venv ~/rag-kb/.venv
   ~/rag-kb/.venv/bin/pip install -r ~/rag-kb/requirements.txt
   cp ~/rag-kb/.env.example ~/rag-kb/.env
   chmod 600 ~/rag-kb/.env
   # Generate a strong Bearer token and set RAG_MCP_TOKEN in ~/rag-kb/.env
   ```
2. **Configure `rclone` remotes (`gdrive-ro`, `onedrive`, `rag-combined`):**
   Follow [`docs/rclone_setup.md`](docs/rclone_setup.md) and always preview first:
   ```bash
   ~/rag-kb/sync_and_index.sh --dry-run
   ```
3. **Run initial mirror & index build:**
   ```bash
   ~/rag-kb/sync_and_index.sh
   ```
4. **Deploy the Streamable HTTP MCP service for Open WebUI:**
   ```bash
   docker compose -f ~/rag-kb/deploy/docker-compose.mcp.yml up -d --build
   ~/rag-kb/scripts/verify_mcp.sh
   ```
5. **Register clients (Open WebUI, Antigravity, Hermes):**
   Use the exact URLs, Bearer token commands, and `--stdio` JSON/YAML blocks in [`docs/clients.md`](docs/clients.md).
6. **Enable nightly scheduling (`02:00` IST):**
   ```bash
   cp ~/rag-kb/systemd/rag-sync.{service,timer} ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now rag-sync.timer
   systemctl --user list-timers rag-sync.timer
   ```

---

## Operations & Maintenance

- **Ask grounded questions locally via Gemma 4 (`gemma4-12b-rag:latest`):**
  ```bash
  ~/rag-kb/.venv/bin/python ~/rag-kb/ask_gemma4.py --top-k 6 "How do I configure vCenter HA and DRS?"
  ```
- **Check index stats and skipped password-protected PDFs:**
  ```bash
  ~/rag-kb/.venv/bin/python ~/rag-kb/indexer.py --stats
  wc -l /mnt/vm-storage/rag-index/skipped_encrypted.log
  ```
- **Batch-unlock password-protected PDFs into `manual/`:**
  Place candidate passwords (one per line) in `~/rag-kb/passwords.txt` (gitignored), preview matches, then write unlocked `*_nopass.pdf` copies under `/mnt/vm-storage/rag-docs/manual/` and re-index:
  ```bash
  ~/rag-kb/.venv/bin/python ~/rag-kb/unlock_pdfs.py --dry-run
  ~/rag-kb/.venv/bin/python ~/rag-kb/unlock_pdfs.py
  ~/rag-kb/.venv/bin/python ~/rag-kb/indexer.py
  ```
- **Monitor sync/index logs:**
  ```bash
  tail -f /mnt/vm-storage/rag-index/sync.log
  ```
- **Optional legacy `.doc` / `.xls` support:**
  Install headless LibreOffice (`sudo apt install -y libreoffice-nogui`) and re-run `~/rag-kb/.venv/bin/python ~/rag-kb/indexer.py`—unchanged files are skipped automatically.
- **Re-verify MCP transports after code changes:**
  ```bash
  docker compose -f ~/rag-kb/deploy/docker-compose.mcp.yml up -d --build
  ~/rag-kb/scripts/verify_mcp.sh
  ```

---

## Security Notes

- `~/rag-kb/.env` (`RAG_MCP_TOKEN`) is gitignored and restricted to `chmod 600`; `/mnt/vm-storage/rag-docs` and `/mnt/vm-storage/rag-index` are stored entirely outside the repository.
- `rclone` uses a dedicated read-only Google Drive remote (`drive.readonly`), leaving any existing `drive.file` remote untouched, and mounts `/mnt/vm-storage/rag-index` read-only inside the `rag-mcp` container.
- All embeddings and document parsing stay strictly on your local LAN (`ajitltp` + `AjMacM4`).
