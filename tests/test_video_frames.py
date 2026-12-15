"""Tests for ffmpeg video keyframe extraction and deduplication."""

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from local_transcribe.visual.video_frames import extract_video_keyframes, has_video_stream


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_extract_video_keyframes_and_audio_only(tmp_path: Path) -> None:
    # Build a 3-second synthetic slide change video (1s black, 1s bright white, 1s blue)
    mp4_path = tmp_path / "slides.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:d=1:r=10",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=320x180:d=1:r=10",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:d=1:r=10",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map",
            "[v]",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )

    assert has_video_stream(mp4_path) is True
    frames_dir = tmp_path / "frames"
    frames = extract_video_keyframes(
        mp4_path,
        frames_dir,
        scene_threshold=0.15,
        fallback_interval_sec=10.0,
        max_width=640,
    )
    assert len(frames) >= 2
    assert frames[0].timestamp_ms == 0
    assert all((frames_dir / f.filename).is_file() for f in frames)
    assert (frames_dir / "frames.jsonl").is_file()

    # Audio-only file should cleanly return []
    wav_path = tmp_path / "audio.wav"
    samples = (np.zeros(1600, dtype=np.int16)).tobytes()
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples)

    assert has_video_stream(wav_path) is False
    assert extract_video_keyframes(wav_path, tmp_path / "audio_frames") == []
