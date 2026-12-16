"""macOS ScreenCaptureKit window picker and screenshot capture wrapper."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

from local_transcribe.audio.server_capture import compile_swift_helper, swift_helper_status
from local_transcribe.config import Settings

TargetType = Literal["window", "display"]

_SWIFT_SCREEN_SOURCE = (
    Path(__file__).resolve().parent.parent / "native" / "sc_screen_capture.swift"
)


def sc_screen_helper_status(settings: Settings) -> dict[str, Any]:
    """Report whether the ScreenCaptureKit visual helper is supported and compiled."""
    return swift_helper_status(settings, "sc_screen_capture")


def ensure_sc_screen_helper(settings: Settings) -> Path:
    """Compile the ScreenCaptureKit Swift visual helper on macOS if needed."""
    return compile_swift_helper(
        settings,
        source_path=_SWIFT_SCREEN_SOURCE,
        bin_name="sc_screen_capture",
        frameworks=[
            "AppKit",
            "ScreenCaptureKit",
            "CoreGraphics",
            "ImageIO",
            "UniformTypeIdentifiers",
            "Foundation",
        ],
        label="ScreenCaptureKit visual helper",
    )


def list_capture_targets(settings: Settings) -> dict[str, Any]:
    """Enumerate capturable macOS windows (Zoom/Teams prioritized) and displays."""
    try:
        bin_path = ensure_sc_screen_helper(settings)
    except Exception as exc:
        return {"supported": False, "targets": [], "apps": [], "error": str(exc)}

    try:
        res = subprocess.run(
            [str(bin_path), "--list-windows"],
            capture_output=True,
            text=True,
            timeout=8.0,
        )
    except subprocess.TimeoutExpired:
        return {
            "supported": True,
            "targets": [],
            "apps": [],
            "error": "ScreenCaptureKit timed out listing windows. Check Screen Recording permission.",
        }
    if res.returncode != 0:
        err = res.stderr.strip() or f"Helper exited with code {res.returncode}"
        return {"supported": True, "targets": [], "apps": [], "error": err}

    try:
        payload = json.loads(res.stdout.strip() or "{}")
    except json.JSONDecodeError as exc:
        return {"supported": True, "targets": [], "apps": [], "error": f"Invalid helper output: {exc}"}

    return {
        "supported": True,
        "targets": payload.get("targets", []),
        "apps": payload.get("apps", []),
        "error": None,
    }


def grab_mac_target_jpeg(
    settings: Settings,
    *,
    target_type: TargetType = "display",
    target_id: int = 0,
) -> tuple[bytes, str]:
    """Capture a single JPEG snapshot from a macOS window or display."""
    bin_path = ensure_sc_screen_helper(settings)
    quality = max(0.2, min(1.0, settings.visual_jpeg_quality / 100.0))

    with tempfile.NamedTemporaryFile(
        prefix="grab_",
        suffix=".jpg",
        dir=settings.cache_dir,
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)

    try:
        cmd = [
            str(bin_path),
            "--grab",
            "--target-type",
            target_type,
            "--target-id",
            str(target_id),
            "--max-width",
            str(settings.visual_max_width),
            "--quality",
            f"{quality:.2f}",
            "--out",
            str(tmp_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10.0)
        if res.returncode != 0:
            err = res.stderr.strip() or f"Screen grab failed (exit {res.returncode})"
            raise RuntimeError(err)

        meta = json.loads(res.stdout.strip() or "{}")
        label = str(meta.get("target_label") or f"{target_type}:{target_id}")
        jpeg_bytes = tmp_path.read_bytes()
        if not jpeg_bytes:
            raise RuntimeError("ScreenCaptureKit returned an empty image.")
        return jpeg_bytes, label
    finally:
        tmp_path.unlink(missing_ok=True)
