#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  exit 0
fi

APP_PATH="${1:-}"
if [[ -z "${APP_PATH}" || ! -d "${APP_PATH}" ]]; then
  echo "Usage: $0 <path-to-Local-Transcribe.app>" >&2
  exit 2
fi

IDENTITY="${LOCAL_TRANSCRIBE_SIGN_IDENTITY:-}"

if [[ -z "${IDENTITY}" ]]; then
  # Prefer an Apple Development or Local Transcribe code-signing cert if present
  IDENTITIES="$(security find-identity -v -p codesigning 2>/dev/null || true)"
  IDENTITY="$(printf '%s\n' "${IDENTITIES}" | sed -n 's/.*"\(Apple Development: [^"]*\)".*/\1/p' | head -n 1)"
  if [[ -z "${IDENTITY}" ]]; then
    IDENTITY="$(printf '%s\n' "${IDENTITIES}" | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -n 1)"
  fi
  if [[ -z "${IDENTITY}" ]]; then
    IDENTITY="$(printf '%s\n' "${IDENTITIES}" | sed -n 's/.*"\(Local Trans[^"]*\)".*/\1/p' | head -n 1)"
  fi
  if [[ -z "${IDENTITY}" ]]; then
    IDENTITY="$(printf '%s\n' "${IDENTITIES}" | sed -n 's/^[[:space:]]*[0-9][0-9]*)[[:space:]]*[0-9A-Fa-f]*[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  fi
fi

if [[ -n "${IDENTITY}" ]]; then
  echo "Signing ${APP_PATH} with identity: ${IDENTITY}"
  codesign --force --deep --sign "${IDENTITY}" "${APP_PATH}"
else
  echo "No persistent code-signing identity found; using ad-hoc signature (-)."
  echo "Tip: Create an 'Apple Development' cert in Xcode or a 'Local Transcribe Dev' Code Signing cert in Keychain Access so macOS keeps permissions across rebuilds."
  codesign --force --deep --sign - "${APP_PATH}"
fi
