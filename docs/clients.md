# RAG Knowledgebase MCP Client Configuration

The personal RAG knowledgebase MCP server exposes three read-only tools:

- `search_knowledgebase(query, source_filter="", ext_filter="", top_k=6)`
- `get_chunk_context(chunk_id, window=1)`
- `kb_stats()`

It supports two transports:
- **Streamable HTTP** (`--http`, default): listens on `0.0.0.0:8100`, endpoint `/mcp`, healthcheck `/healthz`, protected by `Authorization: Bearer <RAG_MCP_TOKEN>` from `/home/ajit/rag-kb/.env`.
- **stdio** (`--stdio`): local JSON-RPC over stdin/stdout for CLI & desktop agents (no HTTP token required).

---

## 1. Open WebUI (Streamable HTTP)

Navigate to:
**Admin Settings → Integrations → External Tool Servers → `+ Add Connection`**

Enter the following fields:

| Field | Value |
| --- | --- |
| **Type** | `MCP (Streamable HTTP)` |
| **URL** (Docker Compose on `ai-hub`) | `http://rag-mcp:8100/mcp` |
| **URL** (Optional host HTTP mode via `rag-mcp.service`) | `http://172.18.0.1:8100/mcp` |
| **Auth** | `Bearer` |
| **Token** | Value of `RAG_MCP_TOKEN` from `/home/ajit/rag-kb/.env` |

Retrieve your token locally with:

```bash
grep '^RAG_MCP_TOKEN=' /home/ajit/rag-kb/.env | cut -d= -f2-
```

> **Note:** To run the `rag-mcp` container on the `ai-hub` Docker network:
> ```bash
> docker compose -f /home/ajit/rag-kb/deploy/docker-compose.mcp.yml up -d --build
> ```

---

## 2. Antigravity (`~/.gemini/config/mcp_config.json`, stdio)

Add the `"rag-kb"` entry inside `"mcpServers"` in `/home/ajit/.gemini/config/mcp_config.json`:

```json
{
  "mcpServers": {
    "rag-kb": {
      "command": "/home/ajit/rag-kb/.venv/bin/python",
      "args": [
        "/home/ajit/rag-kb/mcp_server.py",
        "--stdio"
      ],
      "timeoutSeconds": 120,
      "eager": false
    }
  }
}
```

*(Merge `"rag-kb"` into your existing `"mcpServers"` object rather than overwriting existing servers such as `"mac-ollama"`.)*

---

## 3. Hermes / Generic MCP Clients (`--stdio`)

### Standard JSON `mcpServers` format

```json
{
  "mcpServers": {
    "rag-kb": {
      "command": "/home/ajit/rag-kb/.venv/bin/python",
      "args": [
        "/home/ajit/rag-kb/mcp_server.py",
        "--stdio"
      ]
    }
  }
}
```

### Hermes YAML / CLI invocation reference

```yaml
mcp_servers:
  rag-kb:
    command: /home/ajit/rag-kb/.venv/bin/python
    args:
      - /home/ajit/rag-kb/mcp_server.py
      - --stdio
```

All logs and diagnostics in `--stdio` mode are written strictly to `stderr`, keeping `stdout` clean for JSON-RPC messages.

---

## 4. Verification

Run the end-to-end verification script (tests `/healthz`, `401` on missing/invalid Bearer token, authenticated Streamable HTTP `initialize` + `notifications/initialized` + `tools/list` from inside `open-webui`, and `--stdio` handshake):

```bash
/home/ajit/rag-kb/scripts/verify_mcp.sh
```
