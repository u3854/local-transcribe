"""Tests for Video-to-SRT extraction and subtitle formatting."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_transcribe.config import load_settings
from local_transcribe.stt.srt import (
    SrtCue,
    extract_audio_wav,
    format_srt,
    transcribe_wav_to_srt,
    wrap_subtitle_lines,
)


class FakeEngine:
    def transcribe_array(self, audio, **kwargs):
        return SimpleNamespace(
            text="First line of speech. Second line here.",
            segments=[
                {"start": 0.1, "end": 1.2, "text": "First line of speech."},
                {"start": 1.3, "end": 2.4, "text": "Second line here."},
            ],
        )


def test_wrap_and_format_srt() -> None:
    wrapped = wrap_subtitle_lines(
        "This is a fairly long subtitle line that should wrap cleanly across two lines",
        max_chars=42,
        max_lines=2,
    )
    lines = wrapped.splitlines()
    assert len(lines) == 2
    assert len(lines[0]) <= 42

    rendered = format_srt([SrtCue(index=1, start_ms=120, end_ms=2340, text=wrapped)])
    assert "1\n00:00:00,120 --> 00:00:02,340\n" in rendered


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_ffmpeg_extract_and_srt_generation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)

    video_path = tmp_path / "synthetic.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:d=2.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.5",
            "-shortest",
            str(video_path),
        ],
        check=True,
        capture_output=True,
    )

    wav_path = settings.jobs_dir / "test_job" / "audio.wav"
    dur = extract_audio_wav(video_path, wav_path)
    assert 2.0 <= dur <= 3.0
    assert wav_path.is_file()

    srt_text = transcribe_wav_to_srt(wav_path, FakeEngine(), settings)
    assert "00:00:00,100 --> 00:00:01,200" in srt_text
    assert "First line of speech." in srt_text
    assert "Second line here." in srt_text
