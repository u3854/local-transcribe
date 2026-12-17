"""Isolated macOS `.app` wrapper for scoping TCC permissions away from terminal apps."""

from __future__ import annotations

import json
import os
import plistlib
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from local_transcribe import __version__
from local_transcribe.audio.server_capture import compile_swift_helper
from local_transcribe.config import Settings

APP_BUNDLE_NAME = "LocalTranscribeServer.app"
BUNDLE_IDENTIFIER = "ai.localtranscribe.server"
EXECUTABLE_NAME = "LocalTranscribeServer"

_LAUNCHER_SWIFT_SOURCE = (
    Path(__file__).resolve().parent.parent / "native" / "server_app_launcher.swift"
)


def server_app_paths(settings: Settings) -> dict[str, Path]:
    """Return canonical paths inside `CACHE_DIR` for the isolated server `.app`."""
    app_dir = settings.cache_dir / APP_BUNDLE_NAME
    contents = app_dir / "Contents"
    macos = contents / "MacOS"
    return {
        "app_dir": app_dir,
        "contents_dir": contents,
        "macos_dir": macos,
        "info_plist": contents / "Info.plist",
        "executable": macos / EXECUTABLE_NAME,
        "launch_json": settings.cache_dir / "server_launch.json",
        "pid_file": settings.cache_dir / "server_app.pid",
        "log_file": settings.cache_dir / "logs" / "server_app.log",
    }


def ensure_server_app_bundle(settings: Settings) -> Path:
    """Create, compile, and ad-hoc sign `LocalTranscribeServer.app` inside `CACHE_DIR`."""
    if sys.platform != "darwin":
        raise RuntimeError("Isolated .app launcher is only supported on macOS.")

    paths = server_app_paths(settings)
    paths["macos_dir"].mkdir(parents=True, exist_ok=True)
    paths["log_file"].parent.mkdir(parents=True, exist_ok=True)

    plist_data = {
        "CFBundleIdentifier": BUNDLE_IDENTIFIER,
        "CFBundleName": EXECUTABLE_NAME,
        "CFBundleDisplayName": "Local Transcribe Server",
        "CFBundleExecutable": EXECUTABLE_NAME,
        "CFBundlePackageType": "APPL",
        "CFBundleVersion": __version__,
        "CFBundleShortVersionString": __version__,
        "LSUIElement": True,
        "NSMicrophoneUsageDescription": (
            "local-transcribe captures microphone audio when Server Mac mode is enabled."
        ),
        "NSScreenCaptureUsageDescription": (
            "local-transcribe captures system audio and selected meeting windows in Server Mac mode."
        ),
    }
    plist_bytes = plistlib.dumps(plist_data)
    plist_changed = (
        not paths["info_plist"].is_file()
        or paths["info_plist"].read_bytes() != plist_bytes
    )
    if plist_changed:
        paths["info_plist"].write_bytes(plist_bytes)

    compiled_bin = compile_swift_helper(
        settings,
        source_path=_LAUNCHER_SWIFT_SOURCE,
        bin_name=EXECUTABLE_NAME,
        frameworks=["Foundation"],
        label="LocalTranscribeServer launcher",
    )

    exe_path = paths["executable"]
    needs_copy_and_sign = (
        plist_changed
        or not exe_path.is_file()
        or exe_path.stat().st_mtime < compiled_bin.stat().st_mtime
    )
    if needs_copy_and_sign:
        shutil.copy2(compiled_bin, exe_path)
        exe_path.chmod(0o755)
        codesign = shutil.which("codesign")
        if codesign:
            res = subprocess.run(
                [codesign, "--force", "--deep", "--sign", "-", str(paths["app_dir"])],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"codesign failed: {res.stderr.strip()}")

    return paths["app_dir"]


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def get_server_app_status(settings: Settings) -> dict[str, Any]:
    """Return running state and PIDs for `LocalTranscribeServer.app`."""
    paths = server_app_paths(settings)
    pid_file = paths["pid_file"]
    if not pid_file.is_file():
        return {"running": False, "app_pid": None, "server_pid": None, "log_file": str(paths["log_file"])}

    lines = [line.strip() for line in pid_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    app_pid = int(lines[0]) if len(lines) >= 1 and lines[0].isdigit() else None
    server_pid = int(lines[1]) if len(lines) >= 2 and lines[1].isdigit() else None

    alive = bool((app_pid and _pid_alive(app_pid)) or (server_pid and _pid_alive(server_pid)))
    if not alive:
        pid_file.unlink(missing_ok=True)
        return {"running": False, "app_pid": None, "server_pid": None, "log_file": str(paths["log_file"])}

    return {
        "running": True,
        "app_pid": app_pid,
        "server_pid": server_pid,
        "log_file": str(paths["log_file"]),
        "app_dir": str(paths["app_dir"]),
    }


def stop_server_app(settings: Settings) -> bool:
    """Terminate a running `LocalTranscribeServer.app` instance cleanly."""
    status = get_server_app_status(settings)
    if not status["running"]:
        return False

    for pid in (status["app_pid"], status["server_pid"]):
        if pid and _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        if not get_server_app_status(settings)["running"]:
            return True
        time.sleep(0.1)

    for pid in (status["server_pid"], status["app_pid"]):
        if pid and _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    server_app_paths(settings)["pid_file"].unlink(missing_ok=True)
    return True


def _build_preserved_env(settings: Settings) -> dict[str, str]:
    keep_keys = ("PATH", "HOME", "LANG", "LC_ALL", "HF_HOME", "VIRTUAL_ENV", "PYTHONPATH")
    env: dict[str, str] = {}
    for key in keep_keys:
        if key in os.environ:
            env[key] = os.environ[key]
    for key, val in os.environ.items():
        if key.startswith("LOCAL_TRANSCRIBE_"):
            env[key] = val
    env.setdefault("HF_HOME", str(settings.hf_home))
    env["PYTHONUNBUFFERED"] = "1"
    return env


def launch_server_app(
    settings: Settings,
    *,
    serve_args: list[str],
    detach: bool = False,
) -> None:
    """Launch `LocalTranscribeServer.app` via macOS LaunchServices (`open`)."""
    existing = get_server_app_status(settings)
    if existing["running"]:
        raise RuntimeError(
            f"LocalTranscribeServer.app is already running (PID {existing['app_pid']}). "
            "Stop it first with `uv run local-transcribe server-app --stop`."
        )

    app_dir = ensure_server_app_bundle(settings)
    paths = server_app_paths(settings)
    paths["pid_file"].unlink(missing_ok=True)

    launch_payload = {
        "python_executable": sys.executable,
        "project_root": str(settings.project_root),
        "log_file": str(paths["log_file"]),
        "pid_file": str(paths["pid_file"]),
        "args": ["-u", "-m", "local_transcribe", "serve", *serve_args],
        "env": _build_preserved_env(settings),
    }
    paths["launch_json"].write_text(json.dumps(launch_payload, indent=2), encoding="utf-8")

    open_bin = "/usr/bin/open"
    subprocess.run(
        [open_bin, "-n", str(app_dir), "--args", str(paths["launch_json"])],
        check=True,
    )

    deadline = time.monotonic() + 6.0
    status = get_server_app_status(settings)
    while time.monotonic() < deadline and not status["running"]:
        time.sleep(0.1)
        status = get_server_app_status(settings)

    if not status["running"]:
        log_tail = ""
        if paths["log_file"].is_file():
            log_tail = paths["log_file"].read_text(encoding="utf-8", errors="replace")[-1000:]
        raise RuntimeError(
            f"LocalTranscribeServer.app failed to stay running.\n{log_tail}".strip()
        )

    print(f"Launched isolated app: {app_dir}")
    print(
        "macOS permissions (Microphone / Screen & System Audio Recording) are now scoped "
        "to LocalTranscribeServer.app instead of your terminal."
    )
    print(f"PID: {status['app_pid']} (server: {status['server_pid']}) · Logs: {paths['log_file']}")

    if detach:
        print("Running in background. Stop with: uv run local-transcribe server-app --stop")
        return

    print("Press Ctrl+C to stop the isolated server...\n")
    pos = 0
    try:
        while True:
            if paths["log_file"].is_file():
                with paths["log_file"].open("r", encoding="utf-8", errors="replace") as fh:
                    fh.seek(pos)
                    chunk = fh.read()
                    if chunk:
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                        pos = fh.tell()
            if not get_server_app_status(settings)["running"]:
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopping LocalTranscribeServer.app...")
    finally:
        stop_server_app(settings)
