#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESKTOP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${DESKTOP_DIR}/.." && pwd)"
NATIVE_DIR="${REPO_ROOT}/src/local_transcribe/native"
BIN_DIR="${DESKTOP_DIR}/src-tauri/binaries"
MOD_CACHE="${DESKTOP_DIR}/src-tauri/target/swift-module-cache"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Skipping macOS ScreenCaptureKit helper build on $(uname -s)."
  exit 0
fi

TARGET_TRIPLE="${TAURI_ENV_TARGET_TRIPLE:-$(rustc -vV | sed -n 's/^host: //p')}"
mkdir -p "${BIN_DIR}" "${MOD_CACHE}"

AUDIO_PLIST="${MOD_CACHE}/sc_audio_capture-Info.plist"
SCREEN_PLIST="${MOD_CACHE}/sc_screen_capture-Info.plist"

cat > "${AUDIO_PLIST}" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key>
  <string>ai.localtranscribe.desktop.scaudio</string>
  <key>CFBundleName</key>
  <string>sc_audio_capture</string>
  <key>LSUIElement</key>
  <true/>
</dict>
</plist>
PLIST

cat > "${SCREEN_PLIST}" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key>
  <string>ai.localtranscribe.desktop.scscreen</string>
  <key>CFBundleName</key>
  <string>sc_screen_capture</string>
  <key>LSUIElement</key>
  <true/>
</dict>
</plist>
PLIST

echo "Building macOS ScreenCaptureKit sidecars for ${TARGET_TRIPLE}..."

swiftc -O -parse-as-library \
  -module-cache-path "${MOD_CACHE}" \
  "${NATIVE_DIR}/sc_audio_capture.swift" \
  -framework AppKit \
  -framework ScreenCaptureKit \
  -framework AVFoundation \
  -framework CoreMedia \
  -framework Foundation \
  -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "${AUDIO_PLIST}" \
  -o "${BIN_DIR}/sc_audio_capture-${TARGET_TRIPLE}"

swiftc -O -parse-as-library \
  -module-cache-path "${MOD_CACHE}" \
  "${NATIVE_DIR}/sc_screen_capture.swift" \
  -framework AppKit \
  -framework ScreenCaptureKit \
  -framework CoreGraphics \
  -framework ImageIO \
  -framework UniformTypeIdentifiers \
  -framework Foundation \
  -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "${SCREEN_PLIST}" \
  -o "${BIN_DIR}/sc_screen_capture-${TARGET_TRIPLE}"

chmod +x "${BIN_DIR}/sc_audio_capture-${TARGET_TRIPLE}" "${BIN_DIR}/sc_screen_capture-${TARGET_TRIPLE}"
echo "Built sidecars in ${BIN_DIR}"
