#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<EOF
Usage: ./scripts/start-server.sh [OPTIONS]

Starts only the isolated backend + static Web UI (LocalTranscribeServer.app).

Common options (forwarded to 'local-transcribe server-app'):
  --host HOST        Bind host (e.g. 0.0.0.0 for LAN access)
  --lan              Shortcut for --host 0.0.0.0 (Wi-Fi / LAN access)
  --port PORT        Bind port (default: 8765)
  --https            Serve over HTTPS with a self-signed cert
  --preload          Preload Whisper model on startup
  --no-keep-loaded   Unload Whisper after stopping a live session
  --detach           Run in background and return immediately
  --status           Check if LocalTranscribeServer.app is running
  --stop             Stop running LocalTranscribeServer.app
EOF
  exit 0
fi

cd "${REPO_ROOT}"
exec uv run local-transcribe server-app "$@"
