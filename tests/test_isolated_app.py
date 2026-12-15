"""Tests for the isolated macOS LocalTranscribeServer.app bundle builder."""

import plistlib
import sys
from pathlib import Path

import pytest

from local_transcribe.config import load_settings
from local_transcribe.server.isolated_app import (
    BUNDLE_IDENTIFIER,
    ensure_server_app_bundle,
    get_server_app_status,
    server_app_paths,
)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS .app bundle test")
def test_build_server_app_bundle(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)

    app_dir = ensure_server_app_bundle(settings)
    paths = server_app_paths(settings)

    assert app_dir.is_dir()
    assert paths["executable"].is_file()
    assert paths["info_plist"].is_file()

    plist = plistlib.loads(paths["info_plist"].read_bytes())
    assert plist["CFBundleIdentifier"] == BUNDLE_IDENTIFIER
    assert plist["LSUIElement"] is True
    assert "NSMicrophoneUsageDescription" in plist
    assert "NSScreenCaptureUsageDescription" in plist

    # Second call should keep existing binary mtime cleanly
    first_mtime = paths["executable"].stat().st_mtime
    ensure_server_app_bundle(settings)
    assert paths["executable"].stat().st_mtime == first_mtime

    st = get_server_app_status(settings)
    assert st["running"] is False
