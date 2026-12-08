#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/ajit/rag-kb"
ENV_FILE="${PROJECT_DIR}/.env"
VENV_PY="${PROJECT_DIR}/.venv/bin/python"
MCP_SERVER="${PROJECT_DIR}/mcp_server.py"
PORT="${RAG_MCP_PORT:-8100}"
GATEWAY_IP="172.18.0.1"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "ERROR: Missing ${ENV_FILE}" >&2
  exit 1
fi

if [[ ! -x "${VENV_PY}" ]]; then
  echo "ERROR: Missing venv python at ${VENV_PY}" >&2
  exit 1
fi

if [[ ! -f "${MCP_SERVER}" ]]; then
  echo "ERROR: Missing ${MCP_SERVER}" >&2
  exit 1
fi

# Extract RAG_MCP_TOKEN safely without printing it or sourcing arbitrary shell code.
RAG_MCP_TOKEN="$("${VENV_PY}" -c '
from pathlib import Path
import sys
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    s = line.strip()
    if not s or s.startswith("#") or "=" not in s:
        continue
    k, v = s.split("=", 1)
    if k.strip() == "RAG_MCP_TOKEN":
        print(v.strip().strip("\x27").strip("\""))
        break
' "${ENV_FILE}")"

if [[ -z "${RAG_MCP_TOKEN}" ]]; then
  echo "ERROR: RAG_MCP_TOKEN is empty or missing in ${ENV_FILE}" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d /tmp/verify-rag-mcp.XXXXXX)"
SERVER_PID=""

cleanup() {
  local rc=$?
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  rm -rf "${TMP_DIR}"
  exit "${rc}"
}
trap cleanup EXIT

# Determine whether rag-mcp container is already running on the ai-hub Docker network.
TARGET_HOST=""
if docker inspect -f '{{.State.Running}} {{json .NetworkSettings.Networks}}' rag-mcp 2>/dev/null | grep -q '^true .*"ai-hub":'; then
  echo "[1/4] Detected running rag-mcp container on ai-hub; probing http://rag-mcp:${PORT}"
  TARGET_HOST="rag-mcp"
else
  echo "[1/4] rag-mcp container not running on ai-hub; starting ephemeral local mcp_server.py --http"
  if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
    echo "ERROR: Port ${PORT} is already in use on host, cannot launch ephemeral test server." >&2
    exit 1
  fi
  "${VENV_PY}" "${MCP_SERVER}" --http >"${TMP_DIR}/server.stdout" 2>"${TMP_DIR}/server.stderr" &
  SERVER_PID=$!

  READY=0
  for _ in $(seq 1 30); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "ERROR: Ephemeral mcp_server.py exited prematurely. stderr:" >&2
      cat "${TMP_DIR}/server.stderr" >&2
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/healthz" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 0.5
  done

  if [[ "${READY}" -ne 1 ]]; then
    echo "ERROR: Ephemeral mcp_server.py did not become healthy within 15s. stderr:" >&2
    cat "${TMP_DIR}/server.stderr" >&2
    exit 1
  fi
  TARGET_HOST="${GATEWAY_IP}"
fi

BASE_URL="http://${TARGET_HOST}:${PORT}"
MCP_URL="${BASE_URL}/mcp"

echo "[2/4] Verifying /healthz and unauthenticated 401 rejection from inside open-webui (${BASE_URL})..."

HEALTH_CODE="$(docker exec open-webui curl -sS -o /dev/null -w '%{http_code}' "${BASE_URL}/healthz")"
if [[ "${HEALTH_CODE}" != "200" ]]; then
  echo "ERROR: Expected HTTP 200 from ${BASE_URL}/healthz inside open-webui, got ${HEALTH_CODE}" >&2
  exit 1
fi

INIT_PAYLOAD='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"verify-mcp","version":"1.0"}}}'

UNAUTH_CODE="$(docker exec open-webui curl -sS -o /dev/null -w '%{http_code}' \
  -X POST "${MCP_URL}" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d "${INIT_PAYLOAD}")"
if [[ "${UNAUTH_CODE}" != "401" ]]; then
  echo "ERROR: Expected HTTP 401 for unauthenticated POST ${MCP_URL}, got ${UNAUTH_CODE}" >&2
  exit 1
fi

BADAUTH_CODE="$(docker exec open-webui curl -sS -o /dev/null -w '%{http_code}' \
  -X POST "${MCP_URL}" \
  -H "Authorization: Bearer invalid-token-should-fail" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d "${INIT_PAYLOAD}")"
if [[ "${BADAUTH_CODE}" != "401" ]]; then
  echo "ERROR: Expected HTTP 401 for invalid Bearer token on POST ${MCP_URL}, got ${BADAUTH_CODE}" >&2
  exit 1
fi
echo "  OK: /healthz -> 200, missing/invalid auth -> 401"

echo "[3/4] Verifying authenticated MCP HTTP initialize -> notifications/initialized -> tools/list from inside open-webui..."
# Use python3 inside open-webui so headers (Mcp-Session-Id), SSE/JSON parsing, and token passing stay cleanly in memory.
docker exec -i \
  -e RAG_MCP_TOKEN="${RAG_MCP_TOKEN}" \
  -e MCP_URL="${MCP_URL}" \
  open-webui /usr/local/bin/python3 - <<'PY'
import json
import os
import sys
import urllib.error
import urllib.request

url = os.environ["MCP_URL"]
token = os.environ["RAG_MCP_TOKEN"]
expected_tools = {"search_knowledgebase", "get_chunk_context", "kb_stats"}


def parse_mcp_payload(raw_bytes: bytes) -> dict:
    text = raw_bytes.decode("utf-8").strip()
    if not text:
        raise ValueError("Empty MCP response body")
    if text.startswith("{"):
        return json.loads(text)
    # SSE stream: collect JSON payloads from `data:` lines
    for line in text.splitlines():
        if line.startswith("data:"):
            payload = line[len("data:"):].strip()
            if payload and payload.startswith("{"):
                return json.loads(payload)
    raise ValueError(f"Unable to parse MCP response: {text[:300]!r}")


def post_mcp(body: dict, session_id: str | None = None, protocol_version: str | None = None) -> tuple[int, dict, bytes]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    if protocol_version:
        headers["MCP-Protocol-Version"] = protocol_version
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, hdrs, resp.read()


# 1) initialize
status, hdrs, raw = post_mcp({
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "verify-mcp", "version": "1.0"},
    },
})
if status != 200:
    raise SystemExit(f"initialize expected HTTP 200, got {status}")

init_msg = parse_mcp_payload(raw)
if "result" not in init_msg:
    raise SystemExit(f"initialize missing result: {init_msg}")

session_id = hdrs.get("mcp-session-id")
proto = init_msg["result"].get("protocolVersion", "2025-03-26")

# 2) notifications/initialized
status, _, _ = post_mcp(
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    session_id=session_id,
    protocol_version=proto,
)
if status not in (200, 202):
    raise SystemExit(f"notifications/initialized expected HTTP 200/202, got {status}")

# 3) tools/list
status, _, raw = post_mcp(
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    session_id=session_id,
    protocol_version=proto,
)
if status != 200:
    raise SystemExit(f"tools/list expected HTTP 200, got {status}")

tools_msg = parse_mcp_payload(raw)
tools = tools_msg.get("result", {}).get("tools", [])
tool_names = {t.get("name") for t in tools}
missing = expected_tools - tool_names
if missing:
    raise SystemExit(f"Missing expected tools in HTTP tools/list: {sorted(missing)}; got {sorted(tool_names)}")

print(f"  OK: HTTP MCP verified tools: {sorted(tool_names)}")
PY

echo "[4/4] Verifying --stdio JSON-RPC handshake with zero stray stdout bytes..."
"${VENV_PY}" - "${VENV_PY}" "${MCP_SERVER}" <<'PY'
import json
import subprocess
import sys

py_bin = sys.argv[1]
server_py = sys.argv[2]
expected_tools = {"search_knowledgebase", "get_chunk_context", "kb_stats"}

proc = subprocess.Popen(
    [py_bin, server_py, "--stdio"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    encoding="utf-8",
)
assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

try:
    init_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "verify-mcp-stdio", "version": "1.0"},
        },
    }
    proc.stdin.write(json.dumps(init_req) + "\n")
    proc.stdin.flush()

    line1 = proc.stdout.readline()
    if not line1:
        raise SystemExit(f"--stdio EOF before initialize response; stderr={proc.stderr.read()!r}")
    try:
        msg1 = json.loads(line1)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Non-JSON-RPC output on stdout during initialize: {line1!r} ({exc})")
    if msg1.get("id") != 1 or "result" not in msg1:
        raise SystemExit(f"Unexpected initialize response: {msg1}")

    notif = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    proc.stdin.write(json.dumps(notif) + "\n")
    list_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    proc.stdin.write(json.dumps(list_req) + "\n")
    proc.stdin.flush()

    line2 = proc.stdout.readline()
    if not line2:
        raise SystemExit(f"--stdio EOF before tools/list response; stderr={proc.stderr.read()!r}")
    try:
        msg2 = json.loads(line2)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Non-JSON-RPC output on stdout during tools/list: {line2!r} ({exc})")
    if msg2.get("id") != 2 or "result" not in msg2:
        raise SystemExit(f"Unexpected tools/list response: {msg2}")

    tool_names = {t.get("name") for t in msg2["result"].get("tools", [])}
    missing = expected_tools - tool_names
    if missing:
        raise SystemExit(f"Missing expected tools in --stdio tools/list: {sorted(missing)}; got {sorted(tool_names)}")

    proc.stdin.close()
    remaining_stdout = proc.stdout.read()
    stderr_out = proc.stderr.read()
    rc = proc.wait(timeout=10)
    if rc != 0:
        raise SystemExit(f"--stdio process exited with {rc}; stderr={stderr_out!r}")

    for extra_line in remaining_stdout.splitlines():
        if extra_line.strip():
            try:
                json.loads(extra_line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Stray non-JSON-RPC stdout line after close: {extra_line!r} ({exc})")

    print(f"  OK: --stdio MCP verified tools: {sorted(tool_names)} (zero stray stdout bytes)")
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait()
PY

echo "ALL CHECKS PASSED."
