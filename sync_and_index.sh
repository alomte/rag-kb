#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/ajit/rag-kb"
ENV_FILE="${PROJECT_DIR}/.env"

if [[ -f "$ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

DOCS_ROOT="${RAG_DOCS_ROOT:-/mnt/vm-storage/rag-docs}"
INDEX_DIR="${RAG_INDEX_DIR:-/mnt/vm-storage/rag-index}"
SYNC_LOG="${RAG_SYNC_LOG:-${INDEX_DIR}/sync.log}"
OLLAMA_URL="${OLLAMA_URL:-http://192.168.29.113:11434}"
OLLAMA_URL="${OLLAMA_URL%/}"
RAG_EMBED_MODEL="${RAG_EMBED_MODEL:-${EMBED_MODEL:-embeddinggemma-2:latest}}"
FILTER_FILE="${PROJECT_DIR}/rag-filters.txt"
VENV_PYTHON="${PROJECT_DIR}/.venv/bin/python"
INDEXER_PY="${PROJECT_DIR}/indexer.py"
LOCK_FILE="/tmp/rag-kb-sync.lock"
GDRIVE_REMOTE="gdrive-ro:"
ONEDRIVE_REMOTE="onedrive:"
MAX_LOG_BYTES=$((5 * 1024 * 1024))
MAX_ROTATED_LOGS=3

DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: sync_and_index.sh [--dry-run] [--help]

Synchronize Google Drive (gdrive-ro: -> gdrive/) and OneDrive (onedrive: -> onedrive/)
into /mnt/vm-storage/rag-docs (leaving local-only subfolders such as manual/ untouched)
and update the SQLite RAG index.

Options:
  --dry-run   Preview rclone sync and run indexer.py --dry-run without modifying files or index.
  -h, --help  Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'Unknown option: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

log() {
    printf '[%s] %s\n' "$(date -Iseconds)" "$*"
}

rotate_log() {
    local log_file="$1"
    [[ -f "$log_file" ]] || return 0
    local size
    size=$(stat -c%s "$log_file" 2>/dev/null || echo 0)
    if (( size > MAX_LOG_BYTES )); then
        local i prev
        for (( i = MAX_ROTATED_LOGS; i >= 2; i-- )); do
            prev=$((i - 1))
            if [[ -f "${log_file}.${prev}" ]]; then
                mv -f "${log_file}.${prev}" "${log_file}.${i}"
            fi
        done
        mv -f "$log_file" "${log_file}.1"
    fi
}

check_ollama() {
    local tags_url="${OLLAMA_URL}/api/tags"
    local tags_json
    local py_bin="python3"
    if [[ -x "$VENV_PYTHON" ]]; then
        py_bin="$VENV_PYTHON"
    fi

    log "[INFO] Checking Ollama reachability at ${tags_url} (model: ${RAG_EMBED_MODEL})..."
    if ! tags_json="$(curl -fsS --max-time 10 "$tags_url")"; then
        log "[ERROR] Ollama is unreachable at ${tags_url}"
        return 1
    fi

    if ! "$py_bin" -c '
import json, sys
target = sys.argv[1]
data = json.load(sys.stdin)
models = data.get("models") or []
names = [m.get("name", "") for m in models] + [m.get("model", "") for m in models]
found = any(n == target or n.startswith(target + ":") for n in names if n)
if not found:
    sys.stderr.write(f"Model {target!r} not found in Ollama /api/tags\n")
    sys.exit(1)
' "$RAG_EMBED_MODEL" <<< "$tags_json"; then
        log "[ERROR] Required embedding model '${RAG_EMBED_MODEL}' is missing on Ollama (${OLLAMA_URL})."
        return 1
    fi

    log "[INFO] Ollama OK and model '${RAG_EMBED_MODEL}' is available."
}

sync_remote() {
    local remote="$1"
    local dest="$2"
    shift 2

    local -a rclone_cmd=(
        rclone sync "$remote" "$dest"
        --filter-from "$FILTER_FILE"
        --ignore-case
        --delete-excluded
        "$@"
    )
    if (( DRY_RUN )); then
        rclone_cmd+=(--dry-run)
    fi

    if rclone listremotes | grep -Fxq "$remote"; then
        if (( ! DRY_RUN )); then
            mkdir -p "$dest"
        fi
        log "[INFO] Found remote '${remote}'. Executing: ${rclone_cmd[*]}"
        "${rclone_cmd[@]}"
        log "[INFO] rclone sync finished for '${remote}'."
    else
        if (( DRY_RUN )); then
            log "[NOTICE] rclone remote '${remote}' is not configured yet (pre-OAuth dry-run)."
            log "[NOTICE] Follow ${PROJECT_DIR}/docs/rclone_setup.md to configure gdrive-ro and onedrive."
            log "[DRY-RUN] Exact rclone sync command preview:"
            log "  ${rclone_cmd[*]}"
        else
            log "[ERROR] rclone remote '${remote}' is not configured. See ${PROJECT_DIR}/docs/rclone_setup.md."
            return 1
        fi
    fi
}

run_pipeline() {
    log "[INFO] Starting rag-kb sync_and_index (dry_run=${DRY_RUN})"

    if [[ ! -f "$FILTER_FILE" ]]; then
        log "[ERROR] Filter file not found: $FILTER_FILE"
        return 1
    fi
    if [[ ! -d "$DOCS_ROOT" ]]; then
        log "[ERROR] Docs root directory does not exist: $DOCS_ROOT"
        return 1
    fi

    check_ollama

    if ! command -v rclone >/dev/null 2>&1; then
        log "[ERROR] rclone binary not found on PATH."
        return 1
    fi

    sync_remote "$GDRIVE_REMOTE" "${DOCS_ROOT}/gdrive" --drive-export-formats docx,xlsx,pptx
    sync_remote "$ONEDRIVE_REMOTE" "${DOCS_ROOT}/onedrive"

    if [[ ! -x "$VENV_PYTHON" ]]; then
        log "[ERROR] Python interpreter not found or not executable: $VENV_PYTHON"
        return 1
    fi
    if [[ ! -f "$INDEXER_PY" ]]; then
        log "[ERROR] Indexer script not found: $INDEXER_PY"
        return 1
    fi

    local -a indexer_cmd=("$VENV_PYTHON" "$INDEXER_PY")
    if (( DRY_RUN )); then
        indexer_cmd+=(--dry-run)
    fi

    log "[INFO] Invoking indexer: ${indexer_cmd[*]}"
    "${indexer_cmd[@]}"
    log "[INFO] sync_and_index finished successfully."
}

mkdir -p "$INDEX_DIR"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    printf '[%s] [INFO] Another sync_and_index.sh instance holds %s; exiting cleanly.\n' \
        "$(date -Iseconds)" "$LOCK_FILE" >&2
    exit 0
fi

rotate_log "$SYNC_LOG"
run_pipeline 2>&1 | tee -a "$SYNC_LOG" 9>&-
