"""Unified cache, session persistence, and export management under CACHE_DIR."""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from local_transcribe.config import Settings

ClearScope = Literal["uploads_and_jobs", "sessions", "all"]


def format_ms_clock(ms: int) -> str:
    """Format milliseconds as HH:MM:SS for readable transcript lines."""
    total_seconds = max(0, ms // 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_ms_srt(ms: int) -> str:
    """Format milliseconds as SubRip timestamp HH:MM:SS,mmm."""
    clamped = max(0, int(ms))
    hours, rem = divmod(clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


@dataclass
class TranscriptSegment:
    """Single transcribed utterance stored in a session."""

    index: int
    start_ms: int
    end_ms: int
    wall_time: str
    source: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CacheManager:
    """Manages cached sessions, uploaded media, SRT jobs, and disk cleanup."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_cache_dirs()

    def create_session(
        self,
        *,
        capture_mode: str,
        source_type: str,
    ) -> dict[str, Any]:
        """Create a new timestamped session folder inside `./.cache/sessions/`."""
        now = datetime.now()
        short_id = uuid.uuid4().hex[:6]
        session_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{short_id}"
        session_dir = self.settings.sessions_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "session_id": session_id,
            "created_at": now.isoformat(timespec="seconds"),
            "capture_mode": capture_mode,
            "source_type": source_type,
            "model_id": self.settings.model_id,
        }
        (session_dir / "meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        (session_dir / "segments.jsonl").touch()
        (session_dir / "transcript.txt").touch()
        return meta

    def append_segment(self, session_id: str, segment: TranscriptSegment) -> None:
        """Append a transcribed segment to `segments.jsonl` and `transcript.txt`."""
        session_dir = self._session_dir(session_id)
        if not session_dir.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")

        jsonl_path = session_dir / "segments.jsonl"
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(segment.to_dict(), ensure_ascii=False) + "\n")

        txt_path = session_dir / "transcript.txt"
        line = f"[{segment.wall_time}] {segment.text}\n"
        with txt_path.open("a", encoding="utf-8") as f:
            f.write(line)

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return all cached sessions ordered newest first."""
        sessions: list[dict[str, Any]] = []
        if not self.settings.sessions_dir.exists():
            return sessions

        for path in sorted(self.settings.sessions_dir.iterdir(), reverse=True):
            if not path.is_dir():
                continue
            meta_file = path / "meta.json"
            if not meta_file.is_file():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            segments = self.read_segments(path.name)
            meta["segment_count"] = len(segments)
            meta["preview"] = " ".join(s.text for s in segments[:3])[:140]
            meta["size_bytes"] = _dir_size(path)
            sessions.append(meta)
        return sessions

    def read_segments(self, session_id: str) -> list[TranscriptSegment]:
        """Load all segments for a cached session."""
        session_dir = self._session_dir(session_id)
        jsonl_path = session_dir / "segments.jsonl"
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")

        segments: list[TranscriptSegment] = []
        for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            data = json.loads(raw)
            segments.append(TranscriptSegment(**data))
        return segments

    def get_session(self, session_id: str) -> dict[str, Any]:
        """Return session metadata and segments."""
        session_dir = self._session_dir(session_id)
        meta_path = session_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        segments = [s.to_dict() for s in self.read_segments(session_id)]
        return {"meta": meta, "segments": segments}

    def export_session(
        self,
        session_id: str,
        *,
        fmt: Literal["txt", "md", "srt"] = "txt",
        include_timestamps: bool = False,
    ) -> str:
        """Render a session transcript in `txt`, `md`, or `srt` format."""
        data = self.get_session(session_id)
        meta = data["meta"]
        segments = [TranscriptSegment(**s) for s in data["segments"]]

        if fmt == "srt":
            blocks: list[str] = []
            for idx, seg in enumerate(segments, start=1):
                start = format_ms_srt(seg.start_ms)
                end = format_ms_srt(max(seg.end_ms, seg.start_ms + 500))
                blocks.append(f"{idx}\n{start} --> {end}\n{seg.text}\n")
            return "\n".join(blocks)

        lines: list[str] = []
        if fmt == "md":
            lines.append(f"# Transcript — {meta.get('created_at', session_id)}")
            lines.append(
                f"_Mode: {meta.get('capture_mode')} · Source: {meta.get('source_type')} · Model: {meta.get('model_id')}_"
            )
            lines.append("")

        for seg in segments:
            if include_timestamps:
                ts = f"[{seg.wall_time}] "
                lines.append(f"{ts}{seg.text}")
            else:
                lines.append(seg.text)

        return "\n".join(lines) + ("\n" if lines else "")

    def get_cache_stats(self) -> dict[str, Any]:
        """Compute disk usage across all cache buckets."""
        buckets = {
            "sessions": self.settings.sessions_dir,
            "uploads": self.settings.uploads_dir,
            "jobs": self.settings.jobs_dir,
            "certs": self.settings.certs_dir,
            "bin": self.settings.bin_dir,
        }
        details: dict[str, dict[str, int]] = {}
        total_bytes = 0
        for name, directory in buckets.items():
            size = _dir_size(directory)
            count = _entry_count(directory)
            details[name] = {"bytes": size, "items": count}
            total_bytes += size

        return {
            "cache_dir": str(self.settings.cache_dir),
            "total_bytes": total_bytes,
            "buckets": details,
        }

    def clear_cache(
        self,
        scope: ClearScope = "uploads_and_jobs",
        *,
        exclude_session_id: str | None = None,
        exclude_job_id: str | None = None,
    ) -> dict[str, Any]:
        """Remove cached files safely within the requested scope."""
        removed_bytes = 0
        removed_items = 0

        targets: list[tuple[Path, str | None]] = []
        if scope in ("uploads_and_jobs", "all"):
            targets.append((self.settings.uploads_dir, None))
            targets.append((self.settings.jobs_dir, exclude_job_id))
        if scope in ("sessions", "all"):
            targets.append((self.settings.sessions_dir, exclude_session_id))

        for directory, exclude_name in targets:
            if not directory.exists():
                continue
            for item in list(directory.iterdir()):
                if exclude_name and item.name == exclude_name:
                    continue
                size = _dir_size(item) if item.is_dir() else item.stat().st_size
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
                removed_bytes += size
                removed_items += 1

        return {
            "scope": scope,
            "removed_bytes": removed_bytes,
            "removed_items": removed_items,
            "stats": self.get_cache_stats(),
        }

    def _session_dir(self, session_id: str) -> Path:
        safe_id = Path(session_id).name
        return self.settings.sessions_dir / safe_id


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


def _entry_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for _ in path.iterdir())
