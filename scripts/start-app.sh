#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DESKTOP_DIR="${REPO_ROOT}/desktop"
APP_BUNDLE="${DESKTOP_DIR}/src-tauri/target/debug/bundle/macos/Local Transcribe.app"
LOG_DIR="${REPO_ROOT}/.cache/logs"
BACKEND_LOG="${LOG_DIR}/backend.log"

DEV_MODE=false
DETACH_MODE=false
REBUILD_APP=false

for arg in "$@"; do
  case "${arg}" in
    --dev) DEV_MODE=true ;;
    --detach) DETACH_MODE=true ;;
    --rebuild) REBUILD_APP=true ;;
    -h|--help)
      cat <<EOF
Usage: ./scripts/start-app.sh [OPTIONS]

Starts the local-transcribe Python backend (if not already running) and the
macOS Local Transcribe desktop app.

Options:
  --dev       Launch Tauri in hot-reload dev mode (npm run tauri dev)
  --rebuild   Force rebuild Local Transcribe.app before launching
  --detach    Start backend & app in background and return immediately
  -h, --help  Show this help message
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      exit 2
      ;;
  esac
done

PORT="${LOCAL_TRANSCRIBE_PORT:-8765}"
HEALTH_URL="http://127.0.0.1:${PORT}/api/status"
STARTED_BACKEND_PID=""

cleanup() {
  if [[ -n "${STARTED_BACKEND_PID}" ]] && [[ "${DETACH_MODE}" == "false" ]]; then
    if kill -0 "${STARTED_BACKEND_PID}" 2>/dev/null; then
      echo ""
      echo "Stopping local-transcribe backend (PID ${STARTED_BACKEND_PID})..."
      kill "${STARTED_BACKEND_PID}" 2>/dev/null || true
      wait "${STARTED_BACKEND_PID}" 2>/dev/null || true
    fi
  fi
}
trap cleanup EXIT INT TERM

if curl -sf "${HEALTH_URL}" >/dev/null 2>&1; then
  echo "Backend already running at http://127.0.0.1:${PORT}"
else
  mkdir -p "${LOG_DIR}"
  echo "Starting local-transcribe backend on http://127.0.0.1:${PORT} (log: ${BACKEND_LOG})..."
  (
    cd "${REPO_ROOT}"
    exec uv run local-transcribe serve
  ) >"${BACKEND_LOG}" 2>&1 &
  STARTED_BACKEND_PID=$!

  ready=false
  for _ in $(seq 1 40); do
    if curl -sf "${HEALTH_URL}" >/dev/null 2>&1; then
      ready=true
      break
    fi
    if ! kill -0 "${STARTED_BACKEND_PID}" 2>/dev/null; then
      echo "Backend exited unexpectedly. Check ${BACKEND_LOG}:" >&2
      tail -n 30 "${BACKEND_LOG}" >&2 || true
      exit 1
    fi
    sleep 0.4
  done

  if [[ "${ready}" != "true" ]]; then
    echo "Timed out waiting for backend at ${HEALTH_URL}. Check ${BACKEND_LOG}." >&2
    exit 1
  fi
  echo "Backend ready."
fi

if [[ "${DEV_MODE}" == "true" ]]; then
  echo "Launching desktop app in dev mode..."
  cd "${DESKTOP_DIR}"
  npm run tauri dev
  exit 0
fi

if [[ "${REBUILD_APP}" == "true" ]] || [[ ! -d "${APP_BUNDLE}" ]]; then
  echo "Building Local Transcribe.app..."
  (
    cd "${DESKTOP_DIR}"
    npx tauri build --debug --bundles app
  )
  if [[ "$(uname -s)" == "Darwin" ]]; then
    "${REPO_ROOT}/scripts/sign-app.sh" "${APP_BUNDLE}"
  fi
fi

echo "Launching Local Transcribe.app..."
if [[ "${DETACH_MODE}" == "true" ]]; then
  open "${APP_BUNDLE}"
  echo "Running in background (backend PID: ${STARTED_BACKEND_PID:-existing})."
else
  echo "Quit Local Transcribe (or press Ctrl+C) to stop."
  open -W "${APP_BUNDLE}"
fi
