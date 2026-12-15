"""ffmpeg-based visual keyframe extraction and deduplication for videos."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from local_transcribe.visual.frames import (
    FrameSignature,
    VisualFrame,
    compute_signature,
    is_significant_change,
    save_frame_bytes,
)

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


def has_video_stream(media_path: Path, ffprobe_bin: str = "ffprobe") -> bool:
    """Return True if `media_path` contains a non-cover-art video stream."""
    exe = shutil.which(ffprobe_bin) or ffprobe_bin
    cmd = [
        exe,
        "-v",
        "error",
        "-select_streams",
        "v",
        "-show_entries",
        "stream=codec_type:stream_disposition=attached_pic",
        "-of",
        "csv=p=0",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return False
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if parts and parts[0] == "video":
            # Exclude static MP3 album cover art (`attached_pic == 1`)
            if len(parts) < 2 or parts[1] != "1":
                return True
    return False


def _qscale_from_jpeg_quality(quality: int) -> int:
    """Map JPEG quality (1-100) to ffmpeg MJPEG q:v scale (2-31, lower is better)."""
    clamped = max(20, min(100, quality))
    return max(2, min(20, round(2 + (100 - clamped) * 0.2)))


def extract_video_keyframes(
    media_path: Path,
    frames_dir: Path,
    *,
    scene_threshold: float = 0.18,
    fallback_interval_sec: float = 20.0,
    max_width: int = 1280,
    jpeg_quality: int = 82,
    change_threshold: float = 0.05,
    max_dup_distance: int = 4,
    max_frames: int = 300,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    on_progress: Callable[[float, str], None] | None = None,
) -> list[VisualFrame]:
    """Extract scene-change keyframes from a video, deduplicate them, and store in `frames_dir`."""
    if not media_path.is_file():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    if not has_video_stream(media_path, ffprobe_bin=ffprobe_bin):
        return []

    exe = shutil.which(ffmpeg_bin)
    if not exe:
        raise RuntimeError(f"ffmpeg binary not found: {ffmpeg_bin}")

    frames_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = frames_dir / "_cand"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Clear any prior frame files in frames_dir before writing new extraction
    for existing in frames_dir.glob("frame_*.jpg"):
        existing.unlink(missing_ok=True)
    (frames_dir / "frames.jsonl").unlink(missing_ok=True)

    if on_progress:
        on_progress(0.0, "Extracting visual keyframes with ffmpeg...")

    vf_expr = (
        f"select='isnan(prev_selected_t)+gt(scene,{scene_threshold:.3f})+gte(t-prev_selected_t,{fallback_interval_sec:.2f})',"
        f"scale='min({max_width},iw)':-2,"
        f"showinfo"
    )
    q_val = _qscale_from_jpeg_quality(jpeg_quality)
    pattern = str(tmp_dir / "cand_%05d.jpg")

    cmd = [
        exe,
        "-y",
        "-i",
        str(media_path),
        "-vf",
        vf_expr,
        "-fps_mode",
        "vfr",
        "-q:v",
        str(q_val),
        pattern,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg keyframe extraction failed:\n{res.stderr.strip()}")

        pts_times: list[float] = []
        for line in res.stderr.splitlines():
            if "Parsed_showinfo" in line or "showinfo" in line:
                match = _PTS_TIME_RE.search(line)
                if match:
                    pts_times.append(float(match.group(1)))

        cand_files = sorted(tmp_dir.glob("cand_*.jpg"))
        kept: list[VisualFrame] = []
        prev_sig: FrameSignature | None = None

        for idx, cand_path in enumerate(cand_files):
            if len(kept) >= max_frames:
                break
            raw_bytes = cand_path.read_bytes()
            sig = compute_signature(raw_bytes)
            changed, diff_score = is_significant_change(
                prev_sig,
                sig,
                change_threshold=change_threshold,
                max_dup_distance=max_dup_distance,
                mode="change",
            )
            if not changed:
                continue

            pts_sec = pts_times[idx] if idx < len(pts_times) else float(idx) * fallback_interval_sec
            ts_ms = max(0, int(round(pts_sec * 1000)))
            record, saved_sig = save_frame_bytes(
                frames_dir,
                raw_bytes,
                index=len(kept) + 1,
                timestamp_ms=ts_ms,
                capture_mode="video",
                trigger="scene",
                target_label=media_path.name,
                max_width=max_width,
                jpeg_quality=jpeg_quality,
                diff_score=diff_score,
                signature=sig,
            )
            kept.append(record)
            prev_sig = saved_sig

        if on_progress:
            on_progress(1.0, f"Extracted {len(kept)} unique keyframe(s)")
        return kept
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
