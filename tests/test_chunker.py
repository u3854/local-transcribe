"""Tests for streaming SilenceChunker VAD."""

import numpy as np

from local_transcribe.audio.chunker import SilenceChunker


def _tone(duration_sec: float, amp: float = 0.2, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration_sec, int(duration_sec * sr), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def _silence(duration_sec: float, sr: int = 16000) -> np.ndarray:
    return np.zeros(int(duration_sec * sr), dtype=np.float32)


def test_silence_emits_nothing() -> None:
    chunker = SilenceChunker()
    chunks = chunker.push_samples(_silence(2.0))
    chunks.extend(chunker.flush())
    assert chunks == []


def test_short_click_is_filtered() -> None:
    chunker = SilenceChunker(min_speech_sec=0.35, silence_gap_sec=0.6)
    chunks = chunker.push_samples(np.concatenate([_tone(0.1), _silence(1.0)]))
    chunks.extend(chunker.flush())
    assert chunks == []


def test_speech_followed_by_silence_gap_emits_chunk() -> None:
    chunker = SilenceChunker(
        energy_threshold=0.015,
        silence_gap_sec=1.0,
        min_speech_sec=0.35,
        pre_roll_sec=0.2,
    )
    stream = np.concatenate([_silence(0.5), _tone(1.2), _silence(1.1)])
    chunks = chunker.push_samples(stream)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert 1.0 <= chunk.duration_sec <= 1.6
    assert chunk.start_ms < 500  # includes pre-roll


def test_continuous_speech_splits_at_max_chunk() -> None:
    chunker = SilenceChunker(max_chunk_sec=5.0, silence_gap_sec=1.0)
    chunks = chunker.push_samples(_tone(6.5))
    assert len(chunks) == 1
    assert chunks[0].duration_sec <= 5.05

    tail = chunker.flush()
    assert len(tail) == 1


def test_pause_flushes_and_ignores_until_resume() -> None:
    chunker = SilenceChunker(min_speech_sec=0.3, silence_gap_sec=1.0)
    assert chunker.push_samples(_tone(0.6)) == []
    paused_chunks = chunker.set_paused(True)
    assert len(paused_chunks) == 1

    # Audio during pause is ignored
    assert chunker.push_samples(_tone(1.0)) == []
    assert chunker.set_paused(False) == []
    chunks = chunker.push_samples(np.concatenate([_tone(0.6), _silence(1.1)]))
    assert len(chunks) == 1
