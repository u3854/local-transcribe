"""Unified cache, session persistence, and export management under CACHE_DIR."""

from __future__ import annotations

import json
import re
import shutil
import uuid
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Literal

from local_transcribe.config import Settings
from local_transcribe.storage.html_export import render_notes_html_document
from local_transcribe.visual.frames import (
    FrameSignature,
    FrameTrigger,
    VisualFrame,
    deduplicate_frames_in_dir,
    delete_frame_file,
    read_frame_records,
    save_frame_bytes,
)

ClearScope = Literal["uploads_and_jobs", "sessions", "all"]


_DT_PREFIX_RE = re.compile(r"^(\d{8}_\d{6})(?:_|$)")
_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def sanitize_client_id(raw: str | None) -> str | None:
    """Normalize an optional client isolation identifier (`^[A-Za-z0-9_-]{1,64}$`)."""
    cleaned = str(raw or "").strip()
    if not cleaned or not _CLIENT_ID_RE.fullmatch(cleaned):
        return None
    return cleaned


def sanitize_session_name(raw: str | None) -> str:
    """Normalize user-provided transcript/session display name."""
    cleaned = " ".join(str(raw or "").split())
    return cleaned[:100]


def slugify_export_prefix(name: str | None) -> str:
    """Convert a session name into a clean, filesystem-safe filename prefix."""
    cleaned = sanitize_session_name(name)
    if not cleaned:
        return ""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", cleaned).strip("-_")
    return slug[:60]


def _session_datetime_stamp(session_id: str, created_at: str = "") -> str:
    """Extract YYYYMMDD_HHMMSS datetime suffix for exported filenames."""
    m = _DT_PREFIX_RE.match(Path(session_id).name)
    if m:
        return m.group(1)
    if created_at:
        try:
            return datetime.fromisoformat(created_at).strftime("%Y%m%d_%H%M%S")
        except ValueError:
            pass
    return Path(session_id).name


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
        model_id: str | None = None,
        name: str = "",
        client_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new timestamped session folder inside `./.cache/sessions/`."""
        now = datetime.now()
        short_id = uuid.uuid4().hex[:6]
        session_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{short_id}"
        session_dir = self.settings.sessions_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        norm_client_id = sanitize_client_id(client_id)
        meta: dict[str, Any] = {
            "session_id": session_id,
            "name": sanitize_session_name(name),
            "created_at": now.isoformat(timespec="seconds"),
            "capture_mode": capture_mode,
            "source_type": source_type,
            "model_id": model_id or self.settings.model_id,
        }
        if norm_client_id is not None:
            meta["client_id"] = norm_client_id
        (session_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (session_dir / "segments.jsonl").touch()
        (session_dir / "transcript.txt").touch()
        (session_dir / "frames").mkdir(parents=True, exist_ok=True)
        return meta

    def get_session_client_id(self, session_id: str) -> str | None:
        """Return the owning `client_id` for a session, raising FileNotFoundError if missing."""
        session_dir = self._session_dir(session_id)
        meta_path = session_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return sanitize_client_id(meta.get("client_id"))

    def verify_session_owner(self, session_id: str, client_id: str | None) -> None:
        """Ensure `session_id` exists and belongs to `client_id` when scoped."""
        owner = self.get_session_client_id(session_id)
        norm_client_id = sanitize_client_id(client_id)
        if norm_client_id is not None and owner != norm_client_id:
            raise FileNotFoundError(f"Session not found: {session_id}")

    def rename_session(self, session_id: str, name: str) -> dict[str, Any]:
        """Update and persist the optional display/export name for a session."""
        session_dir = self._session_dir(session_id)
        meta_path = session_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["name"] = sanitize_session_name(name)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta

    def update_session_source(self, session_id: str, source_type: str) -> dict[str, Any]:
        """Update and persist the active session source_type (e.g. system <-> both)."""
        session_dir = self._session_dir(session_id)
        meta_path = session_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["source_type"] = source_type
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta

    def session_export_filename(
        self,
        session_id: str,
        *,
        kind: Literal["transcript", "notes"] = "transcript",
        ext: str = "txt",
    ) -> str:
        """Build `<name>_<YYYYMMDD_HHMMSS>.<ext>` when named, else legacy `<kind>_<session_id>.<ext>`."""
        session_dir = self._session_dir(session_id)
        meta_path = session_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Session not found: {session_id}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        prefix = slugify_export_prefix(str(meta.get("name", "")))
        clean_ext = ext.lstrip(".")
        if prefix:
            dt_stamp = _session_datetime_stamp(
                session_dir.name, str(meta.get("created_at", ""))
            )
            if kind == "notes":
                return f"{prefix}_notes_{dt_stamp}.{clean_ext}"
            return f"{prefix}_{dt_stamp}.{clean_ext}"
        return f"{kind}_{session_dir.name}.{clean_ext}"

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

    def list_sessions(self, *, client_id: str | None = None) -> list[dict[str, Any]]:
        """Return cached sessions ordered newest first, optionally scoped to `client_id`."""
        sessions: list[dict[str, Any]] = []
        if not self.settings.sessions_dir.exists():
            return sessions

        norm_client_id = sanitize_client_id(client_id)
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
            if norm_client_id is not None and sanitize_client_id(meta.get("client_id")) != norm_client_id:
                continue
            segments = self.read_segments(path.name)
            frames = self.list_session_frames(path.name)
            meta["segment_count"] = len(segments)
            meta["frame_count"] = len(frames)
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
        frames = [f.to_dict() for f in self.list_session_frames(session_id)]
        return {"meta": meta, "segments": segments, "frames": frames}

    def session_frames_dir(self, session_id: str) -> Path:
        session_dir = self._session_dir(session_id)
        if not session_dir.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")
        return session_dir / "frames"

    def list_session_frames(self, session_id: str) -> list[VisualFrame]:
        frames_dir = self.session_frames_dir(session_id)
        return read_frame_records(frames_dir)

    def save_session_frame(
        self,
        session_id: str,
        image_bytes: bytes,
        *,
        index: int,
        timestamp_ms: int,
        capture_mode: str,
        trigger: FrameTrigger,
        target_label: str,
        diff_score: float = 1.0,
        signature: FrameSignature | None = None,
    ) -> tuple[VisualFrame, FrameSignature]:
        frames_dir = self.session_frames_dir(session_id)
        return save_frame_bytes(
            frames_dir,
            image_bytes,
            index=index,
            timestamp_ms=timestamp_ms,
            capture_mode=capture_mode,
            trigger=trigger,
            target_label=target_label,
            max_width=self.settings.visual_max_width,
            jpeg_quality=self.settings.visual_jpeg_quality,
            diff_score=diff_score,
            signature=signature,
        )

    def get_session_frame_path(self, session_id: str, filename: str) -> Path:
        frames_dir = self.session_frames_dir(session_id)
        safe_name = Path(filename).name
        path = frames_dir / safe_name
        if not path.is_file():
            raise FileNotFoundError(f"Frame not found: {safe_name}")
        return path

    def delete_session_frame(self, session_id: str, filename: str) -> bool:
        frames_dir = self.session_frames_dir(session_id)
        return delete_frame_file(frames_dir, filename)

    def dedupe_session_frames(self, session_id: str) -> dict[str, Any]:
        frames_dir = self.session_frames_dir(session_id)
        return deduplicate_frames_in_dir(
            frames_dir,
            change_threshold=self.settings.visual_change_threshold,
            max_dup_distance=self.settings.visual_dhash_dup_distance,
            keep_manual=True,
        )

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
            frames = self.list_session_frames(session_id)
            heading = str(meta.get("name") or meta.get("created_at") or session_id)
            lines.append(f"# Transcript — {heading}")
            lines.append(
                f"_Mode: {meta.get('capture_mode')} · Source: {meta.get('source_type')} · Model: {meta.get('model_id')}_"
            )
            lines.append("")

            timeline: list[tuple[int, int, Any]] = [
                (seg.start_ms, 0, seg) for seg in segments
            ]
            for frame in frames:
                timeline.append((frame.timestamp_ms, 1, frame))
            timeline.sort(key=lambda item: (item[0], item[1]))

            for _, kind, item in timeline:
                if kind == 0:
                    if include_timestamps:
                        lines.append(f"[{item.wall_time}] {item.text}")
                    else:
                        lines.append(item.text)
                else:
                    clock = format_ms_clock(item.timestamp_ms)
                    alt = f"{clock} · {item.trigger} · {item.target_label}"
                    lines.append("")
                    lines.append(f"![{alt}](frames/{item.filename})")
                    lines.append("")
            return "\n".join(lines) + ("\n" if lines else "")

        for seg in segments:
            if include_timestamps:
                ts = f"[{seg.wall_time}] "
                lines.append(f"{ts}{seg.text}")
            else:
                lines.append(seg.text)

        return "\n".join(lines) + ("\n" if lines else "")

    def export_session_zip(
        self,
        session_id: str,
        *,
        include_timestamps: bool = False,
    ) -> bytes:
        """Bundle `transcript.md` plus captured `frames/` JPEGs and `frames.jsonl` into a ZIP."""
        md_text = self.export_session(
            session_id, fmt="md", include_timestamps=include_timestamps
        )
        frames_dir = self.session_frames_dir(session_id)
        frames = self.list_session_frames(session_id)

        buf = BytesIO()
        md_arcname = (
            self.session_export_filename(session_id, kind="transcript", ext="md")
            if slugify_export_prefix(
                json.loads((self._session_dir(session_id) / "meta.json").read_text(encoding="utf-8")).get("name", "")
            )
            else "transcript.md"
        )
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(md_arcname, md_text.encode("utf-8"))
            jsonl_path = frames_dir / "frames.jsonl"
            if jsonl_path.is_file():
                zf.write(jsonl_path, arcname="frames/frames.jsonl")
            for frame in frames:
                img_path = frames_dir / Path(frame.filename).name
                if img_path.is_file():
                    zf.write(img_path, arcname=f"frames/{img_path.name}")
        return buf.getvalue()

    def _iter_job_entries(self) -> list[tuple[Path, dict[str, Any]]]:
        """Return `(job_dir, meta_dict)` pairs for directories under `jobs_dir`."""
        if not self.settings.jobs_dir.exists():
            return []
        entries: list[tuple[Path, dict[str, Any]]] = []
        for path in self.settings.jobs_dir.iterdir():
            if not path.is_dir():
                continue
            meta: dict[str, Any] = {}
            meta_file = path / "meta.json"
            if meta_file.is_file():
                try:
                    loaded = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        meta = loaded
                except json.JSONDecodeError:
                    meta = {}
            entries.append((path, meta))
        return entries

    def _resolve_upload_path(self, raw_media_path: Any) -> Path | None:
        """Return resolved `Path` if `raw_media_path` points to a file inside `uploads_dir`."""
        if not raw_media_path or not isinstance(raw_media_path, str):
            return None
        try:
            uploads_root = self.settings.uploads_dir.resolve()
            candidate = Path(raw_media_path).resolve()
        except OSError:
            return None
        if candidate == uploads_root or uploads_root not in candidate.parents:
            return None
        if not candidate.is_file():
            return None
        return candidate

    def get_cache_stats(self, *, client_id: str | None = None) -> dict[str, Any]:
        """Compute disk usage across cache buckets (global or scoped to `client_id`)."""
        norm_client_id = sanitize_client_id(client_id)
        if norm_client_id is None:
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
                "total_human": _format_bytes_human(total_bytes),
                "sessions_count": details["sessions"]["items"],
                "jobs_count": details["jobs"]["items"],
                "buckets": details,
            }

        sessions_bytes = 0
        sessions_count = 0
        if self.settings.sessions_dir.exists():
            for path in self.settings.sessions_dir.iterdir():
                if not path.is_dir():
                    continue
                meta_file = path / "meta.json"
                if not meta_file.is_file():
                    continue
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                if sanitize_client_id(meta.get("client_id")) == norm_client_id:
                    sessions_bytes += _dir_size(path)
                    sessions_count += 1

        jobs_bytes = 0
        jobs_count = 0
        owned_uploads: set[Path] = set()
        for job_dir, meta in self._iter_job_entries():
            if sanitize_client_id(meta.get("client_id")) != norm_client_id:
                continue
            jobs_bytes += _dir_size(job_dir)
            jobs_count += 1
            up = self._resolve_upload_path(meta.get("source_media_path"))
            if up is not None:
                owned_uploads.add(up)

        uploads_bytes = sum(p.stat().st_size for p in owned_uploads if p.is_file())
        uploads_count = len(owned_uploads)
        total_bytes = sessions_bytes + uploads_bytes + jobs_bytes
        details = {
            "sessions": {"bytes": sessions_bytes, "items": sessions_count},
            "uploads": {"bytes": uploads_bytes, "items": uploads_count},
            "jobs": {"bytes": jobs_bytes, "items": jobs_count},
        }
        return {
            "cache_dir": str(self.settings.cache_dir),
            "client_id": norm_client_id,
            "total_bytes": total_bytes,
            "total_human": _format_bytes_human(total_bytes),
            "sessions_count": sessions_count,
            "jobs_count": jobs_count,
            "buckets": details,
        }

    def clear_cache(
        self,
        scope: ClearScope = "uploads_and_jobs",
        *,
        client_id: str | None = None,
        exclude_session_id: str | None = None,
        exclude_session_ids: Iterable[str] | None = None,
        exclude_job_id: str | None = None,
        exclude_job_ids: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Remove cached files safely within the requested scope (optionally for one `client_id`)."""
        removed_bytes = 0
        removed_items = 0
        removed_job_ids: list[str] = []

        excluded_sessions: set[str] = set(exclude_session_ids or ())
        if exclude_session_id:
            excluded_sessions.add(exclude_session_id)
        excluded_jobs: set[str] = set(exclude_job_ids or ())
        if exclude_job_id:
            excluded_jobs.add(exclude_job_id)

        norm_client_id = sanitize_client_id(client_id)
        if norm_client_id is None:
            targets: list[tuple[Path, set[str]]] = []
            if scope in ("uploads_and_jobs", "all"):
                targets.append((self.settings.uploads_dir, set()))
                targets.append((self.settings.jobs_dir, excluded_jobs))
            if scope in ("sessions", "all"):
                targets.append((self.settings.sessions_dir, excluded_sessions))

            for directory, exclude_names in targets:
                if not directory.exists():
                    continue
                for item in list(directory.iterdir()):
                    if item.name in exclude_names:
                        continue
                    size = _dir_size(item) if item.is_dir() else item.stat().st_size
                    if item.is_dir():
                        if directory == self.settings.jobs_dir:
                            removed_job_ids.append(item.name)
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)
                    removed_bytes += size
                    removed_items += 1
        else:
            if scope in ("uploads_and_jobs", "all"):
                entries = self._iter_job_entries()
                still_referenced_uploads: set[Path] = set()
                jobs_to_delete: list[tuple[Path, Path | None]] = []
                for job_dir, meta in entries:
                    up = self._resolve_upload_path(meta.get("source_media_path"))
                    is_owned = sanitize_client_id(meta.get("client_id")) == norm_client_id
                    if is_owned and job_dir.name not in excluded_jobs:
                        jobs_to_delete.append((job_dir, up))
                    elif up is not None:
                        still_referenced_uploads.add(up)

                deleted_uploads: set[Path] = set()
                for job_dir, up in jobs_to_delete:
                    size = _dir_size(job_dir)
                    shutil.rmtree(job_dir, ignore_errors=True)
                    removed_bytes += size
                    removed_items += 1
                    removed_job_ids.append(job_dir.name)
                    if up is not None and up not in still_referenced_uploads and up not in deleted_uploads and up.is_file():
                        up_size = up.stat().st_size
                        up.unlink(missing_ok=True)
                        deleted_uploads.add(up)
                        removed_bytes += up_size
                        removed_items += 1

            if scope in ("sessions", "all") and self.settings.sessions_dir.exists():
                for item in list(self.settings.sessions_dir.iterdir()):
                    if not item.is_dir() or item.name in excluded_sessions:
                        continue
                    meta_file = item / "meta.json"
                    if not meta_file.is_file():
                        continue
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        continue
                    if sanitize_client_id(meta.get("client_id")) != norm_client_id:
                        continue
                    size = _dir_size(item)
                    shutil.rmtree(item, ignore_errors=True)
                    removed_bytes += size
                    removed_items += 1

        return {
            "scope": scope,
            "removed_bytes": removed_bytes,
            "removed_items": removed_items,
            "removed_job_ids": removed_job_ids,
            "stats": self.get_cache_stats(client_id=norm_client_id),
        }

    def save_session_note(
        self,
        session_id: str,
        *,
        preset: str,
        custom_instruction: str,
        markdown: str,
        referenced_frames: list[str],
        include_visuals: bool,
        embed_images: bool,
        consolidated: bool,
        chunk_count: int,
        model_id: str,
        session_title: str = "",
        trace_summary: dict[str, Any] | None = None,
        trace_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist generated Markdown notes and metadata inside `./.cache/sessions/<id>/notes/`."""
        session_dir = self._session_dir(session_id)
        if not session_dir.is_dir():
            raise FileNotFoundError(f"Session not found: {session_id}")
        notes_dir = session_dir / "notes"
        notes_dir.mkdir(parents=True, exist_ok=True)

        now = datetime.now()
        note_id = f"note_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        md_path = notes_dir / f"{note_id}.md"
        md_path.write_text(markdown, encoding="utf-8")

        has_trace = trace_data is not None
        if has_trace:
            traces_dir = notes_dir / "traces"
            traces_dir.mkdir(parents=True, exist_ok=True)
            trace_payload = dict(trace_data or {})
            trace_payload.setdefault("result_id", note_id)
            trace_payload.setdefault("session_id", Path(session_id).name)
            (traces_dir / f"{note_id}.json").write_text(
                json.dumps(trace_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        record = {
            "note_id": note_id,
            "session_id": Path(session_id).name,
            "session_title": session_title or Path(session_id).name,
            "created_at": now.isoformat(timespec="seconds"),
            "preset": preset,
            "custom_instruction": custom_instruction,
            "include_visuals": include_visuals,
            "embed_images": embed_images,
            "consolidated": consolidated,
            "chunk_count": chunk_count,
            "referenced_frames": list(referenced_frames),
            "model_id": model_id,
            "has_trace": has_trace,
            "trace_summary": trace_summary,
            "markdown": markdown,
        }
        (notes_dir / f"{note_id}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return record

    def list_session_notes(self, session_id: str) -> list[dict[str, Any]]:
        """List saved notes for a session ordered newest first."""
        session_dir = self._session_dir(session_id)
        if not session_dir.is_dir():
            raise FileNotFoundError(f"Session not found: {session_id}")
        notes_dir = session_dir / "notes"
        if not notes_dir.is_dir():
            return []
        notes: list[dict[str, Any]] = []
        for path in sorted(notes_dir.glob("*.json"), reverse=True):
            try:
                notes.append(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
        return notes

    def get_session_note(self, session_id: str, note_id: str) -> dict[str, Any]:
        """Load one saved session note record."""
        session_dir = self._session_dir(session_id)
        note_path = session_dir / "notes" / f"{Path(note_id).name}.json"
        if not note_path.is_file():
            raise FileNotFoundError(f"Note not found: {note_id}")
        return json.loads(note_path.read_text(encoding="utf-8"))

    def get_session_note_trace(self, session_id: str, note_id: str) -> dict[str, Any]:
        """Load stored LLM process trace for one saved session note."""
        session_dir = self._session_dir(session_id)
        trace_path = session_dir / "notes" / "traces" / f"{Path(note_id).name}.json"
        if not trace_path.is_file():
            raise FileNotFoundError(f"Trace not found for note: {note_id}")
        return json.loads(trace_path.read_text(encoding="utf-8"))

    def export_session_note_zip(self, session_id: str, note_id: str) -> bytes:
        """Bundle `<notes_stem>.md` with referenced `frames/*.jpg` inside a zip."""
        note = self.get_session_note(session_id, note_id)
        session_dir = self._session_dir(session_id)
        md_arcname = self.session_export_filename(session_id, kind="notes", ext="md")
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(md_arcname, str(note.get("markdown", "")))
            for fname in note.get("referenced_frames") or []:
                safe_fname = Path(str(fname)).name
                img_path = session_dir / "frames" / safe_fname
                if img_path.is_file():
                    zf.write(img_path, arcname=f"frames/{safe_fname}")
        return buf.getvalue()

    def export_session_note_html(self, session_id: str, note_id: str) -> str:
        """Render a standalone single-file HTML note with base64-embedded visual cue images."""
        note = self.get_session_note(session_id, note_id)
        session_dir = self._session_dir(session_id)
        meta_path = session_dir / "meta.json"
        sess_name = ""
        if meta_path.is_file():
            try:
                sess_name = str(json.loads(meta_path.read_text(encoding="utf-8")).get("name", ""))
            except Exception:
                sess_name = ""
        frames_dir = session_dir / "frames"
        return render_notes_html_document(
            str(note.get("markdown", "")),
            title=str(sess_name or note.get("session_title") or session_dir.name),
            session_id=session_dir.name,
            created_at=str(note.get("created_at", "")),
            preset=str(note.get("preset", "")),
            model_id=str(note.get("model_id", "")),
            custom_instruction=str(note.get("custom_instruction", "")),
            frames_dir=frames_dir if frames_dir.is_dir() else None,
        )

    def save_srt_translation(
        self,
        job_id: str,
        *,
        target_language: str,
        srt_text: str,
        cue_count: int,
        batch_count: int,
        used_frame_count: int,
        fallback_cues: int,
        bilingual: bool,
        model_id: str,
        profile_id: str = "",
        strategy: str = "",
        trace_summary: dict[str, Any] | None = None,
        trace_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save translated SubRip output and metadata under `./.cache/jobs/<job_id>/translations/`."""
        job_dir = self.settings.jobs_dir / Path(job_id).name
        if not job_dir.is_dir():
            raise FileNotFoundError(f"SRT job directory not found: {job_id}")
        trans_dir = job_dir / "translations"
        trans_dir.mkdir(parents=True, exist_ok=True)

        now = datetime.now()
        slug = "".join(
            ch.lower() if ch.isalnum() else "_" for ch in target_language.strip()
        ).strip("_") or "translated"
        trans_id = f"tr_{slug}_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        srt_path = trans_dir / f"{trans_id}.srt"
        srt_path.write_text(srt_text, encoding="utf-8")

        has_trace = trace_data is not None
        if has_trace:
            traces_dir = trans_dir / "traces"
            traces_dir.mkdir(parents=True, exist_ok=True)
            trace_payload = dict(trace_data or {})
            trace_payload.setdefault("result_id", trans_id)
            trace_payload.setdefault("job_id", Path(job_id).name)
            (traces_dir / f"{trans_id}.json").write_text(
                json.dumps(trace_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        record = {
            "trans_id": trans_id,
            "job_id": Path(job_id).name,
            "created_at": now.isoformat(timespec="seconds"),
            "target_language": target_language,
            "cue_count": cue_count,
            "batch_count": batch_count,
            "used_frame_count": used_frame_count,
            "fallback_cues": fallback_cues,
            "bilingual": bilingual,
            "model_id": model_id,
            "profile_id": profile_id,
            "strategy": strategy,
            "has_trace": has_trace,
            "trace_summary": trace_summary,
            "srt_text": srt_text,
        }
        (trans_dir / f"{trans_id}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return record

    def list_srt_translations(self, job_id: str) -> list[dict[str, Any]]:
        """List saved SRT translations for a job ordered newest first."""
        trans_dir = self.settings.jobs_dir / Path(job_id).name / "translations"
        if not trans_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(trans_dir.glob("*.json"), reverse=True):
            try:
                items.append(json.loads(path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
        return items

    def get_srt_translation_path(self, job_id: str, trans_id: str) -> tuple[Path, dict[str, Any]]:
        """Return `(srt_path, metadata_dict)` for a translated SRT output."""
        trans_dir = self.settings.jobs_dir / Path(job_id).name / "translations"
        safe_id = Path(trans_id).name
        srt_path = trans_dir / f"{safe_id}.srt"
        meta_path = trans_dir / f"{safe_id}.json"
        if not srt_path.is_file():
            raise FileNotFoundError(f"Translated SRT not found: {safe_id}")
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return srt_path, meta

    def get_srt_translation_trace(self, job_id: str, trans_id: str) -> dict[str, Any]:
        """Load stored LLM process trace for one translated SRT output."""
        trace_path = (
            self.settings.jobs_dir
            / Path(job_id).name
            / "translations"
            / "traces"
            / f"{Path(trans_id).name}.json"
        )
        if not trace_path.is_file():
            raise FileNotFoundError(f"Trace not found for translation: {trans_id}")
        return json.loads(trace_path.read_text(encoding="utf-8"))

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


def _format_bytes_human(num_bytes: int) -> str:
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return "0 B"
