#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<EOF
Usage: ./scripts/clear-cache.sh [OPTIONS]

Manually clear cached sessions, uploaded media, and SRT jobs from ./.cache/
(preserves certs/, bin/, runtime_settings.json, and LocalTranscribeServer.app).

Options (forwarded to 'local-transcribe clear-cache'):
  --scope {all,sessions,uploads_and_jobs}  Cache buckets to clear (default: all)
  --client-id ID                           Clear only one client ID (default: all clients)
  --dry-run                                Preview items and bytes without deleting
  -y, --yes                                Skip confirmation prompt
EOF
  exit 0
fi

cd "${REPO_ROOT}"
exec uv run local-transcribe clear-cache "$@"
