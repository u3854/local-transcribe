"""Video/audio to SubRip (.srt) subtitle generation pipeline."""

from __future__ import annotations

import shutil
import subprocess
import threading
import uuid
import wave
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from local_transcribe.config import Settings
from local_transcribe.storage.cache import format_ms_srt
from local_transcribe.visual.frames import VisualFrame, read_frame_records
from local_transcribe.visual.video_frames import extract_video_keyframes


class TranscriberBackend(Protocol):
    def transcribe_array(
        self,
        audio: np.ndarray,
        *,
        return_timestamps: bool = False,
        condition_on_previous_text: bool = False,
        language: str | None = None,
    ) -> Any: ...


@dataclass
class SrtCue:
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass
class SrtJob:
    job_id: str
    source_name: str
    extract_frames: bool = True
    status: str = "queued"  # queued | extracting | transcribing | done | error
    progress: float = 0.0
    message: str = "Queued"
    duration_sec: float = 0.0
    srt_path: Path | None = None
    srt_text: str = ""
    frames_dir: Path | None = None
    frame_count: int = 0
    error: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "source_name": self.source_name,
            "extract_frames": self.extract_frames,
            "status": self.status,
            "progress": round(self.progress, 3),
            "message": self.message,
            "duration_sec": round(self.duration_sec, 2),
            "has_output": self.srt_path is not None and self.srt_path.is_file(),
            "srt_text": self.srt_text,
            "frame_count": self.frame_count,
            "error": self.error,
            "created_at": self.created_at,
        }


def wrap_subtitle_lines(text: str, *, max_chars: int = 42, max_lines: int = 2) -> str:
    """Wrap subtitle text cleanly without exceeding max line length."""
    words = text.strip().split()
    if not words:
        return ""

    lines: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        added = len(word) + (1 if current else 0)
        if current and current_len + added > max_chars:
            lines.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added

    if current:
        lines.append(" ".join(current))

    if len(lines) > max_lines:
        # Merge overflow lines into the last allowed line to avoid dropping words
        head = lines[: max_lines - 1]
        tail = " ".join(lines[max_lines - 1 :])
        lines = [*head, tail]

    return "\n".join(lines)


def format_srt(cues: list[SrtCue]) -> str:
    """Render SrtCue entries into valid SubRip (.srt) text."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        start_str = format_ms_srt(cue.start_ms)
        end_str = format_ms_srt(max(cue.end_ms, cue.start_ms + 250))
        blocks.append(f"{idx}\n{start_str} --> {end_str}\n{cue.text}\n")
    return "\n".join(blocks)


def probe_duration_sec(media_path: Path, ffprobe_bin: str = "ffprobe") -> float:
    """Read media duration in seconds using ffprobe, returning 0.0 if unknown."""
    exe = shutil.which(ffprobe_bin) or ffprobe_bin
    cmd = [
        exe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return 0.0
    try:
        return max(0.0, float(res.stdout.strip()))
    except ValueError:
        return 0.0


def extract_audio_wav(
    input_path: Path,
    wav_path: Path,
    *,
    sample_rate: int = 16000,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> float:
    """Extract 16 kHz mono 16-bit PCM WAV from a video/audio file via ffmpeg."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Media file not found: {input_path}")

    exe = shutil.which(ffmpeg_bin)
    if not exe:
        raise RuntimeError(f"ffmpeg binary not found: {ffmpeg_bin}")

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        exe,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg extraction failed:\n{res.stderr.strip()}")

    duration = probe_duration_sec(wav_path, ffprobe_bin=ffprobe_bin)
    if duration <= 0.0:
        with wave.open(str(wav_path), "rb") as wf:
            duration = wf.getnframes() / float(wf.getframerate() or sample_rate)
    return duration


def read_wav_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM mono WAV file as normalized float32 samples."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")

    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return arr, sr


def plan_energy_windows(
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    target_window_sec: float = 26.0,
    search_back_sec: float = 4.0,
) -> list[tuple[int, int]]:
    """Split long audio into <= target_window_sec slices at local energy minima."""
    total = samples.size
    if total == 0:
        return []

    target = int(target_window_sec * sample_rate)
    if total <= target:
        return [(0, total)]

    hop = max(1, int(0.1 * sample_rate))  # 100 ms energy resolution
    search = int(search_back_sec * sample_rate)
    windows: list[tuple[int, int]] = []
    start = 0

    while start < total:
        ideal_end = start + target
        if ideal_end >= total:
            windows.append((start, total))
            break

        search_start = max(start + int(5.0 * sample_rate), ideal_end - search)
        best_split = ideal_end
        best_rms = float("inf")

        pos = search_start
        while pos + hop <= ideal_end:
            seg = samples[pos : pos + hop]
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms < best_rms:
                best_rms = rms
                best_split = pos + hop // 2
            pos += hop

        windows.append((start, best_split))
        start = best_split

    return windows


def transcribe_wav_to_srt(
    wav_path: Path,
    engine: TranscriberBackend,
    settings: Settings,
    *,
    on_progress: Callable[[float, str], None] | None = None,
) -> str:
    """Transcribe a 16 kHz mono WAV file into formatted `.srt` text."""
    samples, sr = read_wav_float32(wav_path)
    if samples.size == 0:
        return ""

    windows = plan_energy_windows(samples, sample_rate=sr)
    cues: list[SrtCue] = []
    prev_end_ms = 0

    for idx, (s_idx, e_idx) in enumerate(windows):
        if on_progress:
            on_progress(idx / max(1, len(windows)), f"Transcribing segment {idx + 1}/{len(windows)}...")

        window_audio = samples[s_idx:e_idx]
        window_offset_ms = int(round(s_idx * 1000 / sr))
        window_dur_ms = int(round((e_idx - s_idx) * 1000 / sr))

        # Skip near-silent windows cleanly
        if float(np.sqrt(np.mean(window_audio * window_audio))) < settings.energy_threshold * 0.25:
            continue

        result = engine.transcribe_array(
            window_audio,
            return_timestamps=True,
            condition_on_previous_text=True,
        )

        segments = getattr(result, "segments", None) or []
        if segments:
            for seg in segments:
                raw_text = (seg.get("text") or "").strip()
                if not raw_text:
                    continue
                wrapped = wrap_subtitle_lines(
                    raw_text,
                    max_chars=settings.srt_max_chars_per_line,
                    max_lines=settings.srt_max_lines,
                )
                if not wrapped:
                    continue
                seg_start = window_offset_ms + int(round(float(seg.get("start", 0.0)) * 1000))
                seg_end = window_offset_ms + int(round(float(seg.get("end", 0.0)) * 1000))
                seg_start = max(prev_end_ms, seg_start)
                seg_end = max(seg_start + 300, min(window_offset_ms + window_dur_ms, seg_end))
                cues.append(SrtCue(index=len(cues) + 1, start_ms=seg_start, end_ms=seg_end, text=wrapped))
                prev_end_ms = seg_end
        elif getattr(result, "text", "").strip():
            wrapped = wrap_subtitle_lines(
                result.text,
                max_chars=settings.srt_max_chars_per_line,
                max_lines=settings.srt_max_lines,
            )
            if wrapped:
                seg_start = max(prev_end_ms, window_offset_ms)
                seg_end = max(seg_start + 500, window_offset_ms + window_dur_ms)
                cues.append(SrtCue(index=len(cues) + 1, start_ms=seg_start, end_ms=seg_end, text=wrapped))
                prev_end_ms = seg_end

    if on_progress:
        on_progress(1.0, "Done")

    return format_srt(cues)


class SrtJobManager:
    """Runs Video-to-SRT jobs asynchronously and stores outputs in `CACHE_DIR/jobs/`."""

    def __init__(self, settings: Settings, engine: TranscriberBackend) -> None:
        self.settings = settings
        self.engine = engine
        self._lock = threading.Lock()
        self._jobs: dict[str, SrtJob] = {}
        self._active_job_id: str | None = None

    @property
    def active_job_id(self) -> str | None:
        return self._active_job_id

    def start_job(
        self,
        media_path: Path,
        *,
        source_name: str | None = None,
        extract_frames: bool | None = None,
    ) -> SrtJob:
        job_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        should_extract = (
            self.settings.srt_extract_frames_default
            if extract_frames is None
            else bool(extract_frames)
        )
        job = SrtJob(
            job_id=job_id,
            source_name=source_name or media_path.name,
            extract_frames=should_extract,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._active_job_id = job_id

        thread = threading.Thread(
            target=self._run_job,
            args=(job, media_path),
            daemon=True,
        )
        thread.start()
        return job

    def get_job(self, job_id: str) -> SrtJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_job_frames(self, job_id: str) -> list[VisualFrame]:
        job_dir = self.settings.jobs_dir / Path(job_id).name
        frames_dir = job_dir / "frames"
        return read_frame_records(frames_dir)

    def get_job_frame_path(self, job_id: str, filename: str) -> Path:
        job_dir = self.settings.jobs_dir / Path(job_id).name
        safe_name = Path(filename).name
        path = job_dir / "frames" / safe_name
        if not path.is_file():
            raise FileNotFoundError(f"Job frame not found: {safe_name}")
        return path

    def _run_job(self, job: SrtJob, media_path: Path) -> None:
        job_dir = self.settings.jobs_dir / job.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        wav_path = job_dir / "audio.wav"
        srt_path = job_dir / "output.srt"
        frames_dir = job_dir / "frames"

        try:
            job.status = "extracting"
            job.progress = 0.05
            job.message = "Extracting 16 kHz mono audio with ffmpeg..."

            duration = extract_audio_wav(
                media_path,
                wav_path,
                sample_rate=self.settings.sample_rate,
                ffmpeg_bin=self.settings.ffmpeg_bin,
                ffprobe_bin=self.settings.ffprobe_bin,
            )
            job.duration_sec = duration

            if job.extract_frames:
                job.progress = 0.09
                job.message = "Extracting visual keyframes with ffmpeg..."
                frames = extract_video_keyframes(
                    media_path,
                    frames_dir,
                    scene_threshold=self.settings.video_scene_threshold,
                    fallback_interval_sec=self.settings.video_fallback_interval_sec,
                    max_width=self.settings.visual_max_width,
                    jpeg_quality=self.settings.visual_jpeg_quality,
                    change_threshold=self.settings.visual_change_threshold,
                    max_dup_distance=self.settings.visual_dhash_dup_distance,
                    max_frames=self.settings.visual_max_frames_per_session,
                    ffmpeg_bin=self.settings.ffmpeg_bin,
                    ffprobe_bin=self.settings.ffprobe_bin,
                )
                job.frames_dir = frames_dir
                job.frame_count = len(frames)

            job.status = "transcribing"
            job.progress = 0.14
            job.message = "Loading Whisper model & transcribing..."

            def on_progress(frac: float, msg: str) -> None:
                job.progress = 0.14 + 0.86 * frac
                job.message = msg

            srt_text = transcribe_wav_to_srt(
                wav_path,
                self.engine,
                self.settings,
                on_progress=on_progress,
            )
            srt_path.write_text(srt_text, encoding="utf-8")
            job.srt_path = srt_path
            job.srt_text = srt_text
            job.status = "done"
            job.progress = 1.0
            job.message = (
                f"SRT ready ({job.frame_count} keyframe(s))"
                if job.extract_frames and job.frame_count > 0
                else "SRT ready"
            )
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.message = f"Failed: {exc}"
        finally:
            if self._active_job_id == job.job_id:
                self._active_job_id = None
