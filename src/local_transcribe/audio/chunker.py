"""Streaming energy-based VAD and silence-gap audio chunker."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class AudioChunk:
    """Bounded speech segment ready for Whisper transcription."""

    samples: np.ndarray  # float32 mono 16 kHz
    start_ms: int
    end_ms: int

    @property
    def duration_sec(self) -> float:
        return len(self.samples) / 16000.0


@dataclass
class MeterReading:
    """Live audio level snapshot sent to UI."""

    rms: float
    is_speech: bool


class SilenceChunker:
    """Splits a continuous 16 kHz mono float32 stream on silence gaps.

    Uses fixed 50 ms hops (800 samples at 16 kHz), a pre-roll ring buffer so word
    onsets are preserved, a configurable trailing silence gap before emitting, a
    minimum speech duration filter against clicks, and a max-chunk guard that
    looks for a low-energy split point during continuous speech.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        energy_threshold: float = 0.015,
        silence_gap_sec: float = 1.0,
        min_speech_sec: float = 0.35,
        max_chunk_sec: float = 25.0,
        pre_roll_sec: float = 0.25,
        hop_ms: int = 50,
    ) -> None:
        self.sample_rate = sample_rate
        self.hop_samples = max(1, int(sample_rate * hop_ms / 1000))
        self.hop_sec = self.hop_samples / sample_rate

        self.energy_threshold = float(energy_threshold)
        self.silence_gap_sec = float(silence_gap_sec)
        self.min_speech_sec = float(min_speech_sec)
        self.max_chunk_sec = float(max_chunk_sec)
        self.pre_roll_sec = float(pre_roll_sec)

        self.paused = False
        self._residual = np.empty(0, dtype=np.float32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_hops())

        self._in_speech = False
        self._speech_hops: list[np.ndarray] = []
        self._speech_rms: list[float] = []
        self._active_speech_samples = 0
        self._trailing_silence_hops = 0
        self._chunk_start_sample = 0
        self._processed_samples = 0

        self.latest_meter = MeterReading(rms=0.0, is_speech=False)

    def _pre_roll_hops(self) -> int:
        return max(1, int(round(self.pre_roll_sec / self.hop_sec)))

    def update_params(
        self,
        *,
        energy_threshold: float | None = None,
        silence_gap_sec: float | None = None,
        min_speech_sec: float | None = None,
        max_chunk_sec: float | None = None,
    ) -> None:
        if energy_threshold is not None:
            self.energy_threshold = max(0.0005, float(energy_threshold))
        if silence_gap_sec is not None:
            self.silence_gap_sec = max(0.2, float(silence_gap_sec))
        if min_speech_sec is not None:
            self.min_speech_sec = max(0.1, float(min_speech_sec))
        if max_chunk_sec is not None:
            self.max_chunk_sec = max(5.0, float(max_chunk_sec))

    def set_paused(self, paused: bool) -> list[AudioChunk]:
        """Pause or resume chunking; pausing flushes any active speech buffer."""
        if paused == self.paused:
            return []
        self.paused = paused
        if paused:
            return self.flush()
        self._residual = np.empty(0, dtype=np.float32)
        self._pre_roll.clear()
        return []

    def push_samples(self, samples: np.ndarray) -> list[AudioChunk]:
        """Ingest 1D float32 audio samples and return any completed chunks."""
        if self.paused or samples.size == 0:
            if self.paused:
                self.latest_meter = MeterReading(rms=0.0, is_speech=False)
            return []

        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        if self._residual.size > 0:
            data = np.concatenate((self._residual, mono))
        else:
            data = mono

        chunks: list[AudioChunk] = []
        offset = 0
        total = data.size
        while offset + self.hop_samples <= total:
            hop = data[offset : offset + self.hop_samples]
            offset += self.hop_samples
            emitted = self._process_hop(hop)
            if emitted is not None:
                chunks.append(emitted)

        self._residual = data[offset:].copy()
        return chunks

    def flush(self) -> list[AudioChunk]:
        """Emit any buffered speech at end-of-stream if it meets min_speech_sec."""
        chunks: list[AudioChunk] = []
        if self._residual.size > 0 and self._in_speech:
            self._speech_hops.append(self._residual)
            rms = float(np.sqrt(np.mean(self._residual * self._residual)))
            self._speech_rms.append(rms)
            self._residual = np.empty(0, dtype=np.float32)

        if self._in_speech:
            emitted = self._finalize_current_chunk(trim_trailing_silence=True)
            if emitted is not None:
                chunks.append(emitted)

        self._reset_speech_state()
        return chunks

    def _process_hop(self, hop: np.ndarray) -> AudioChunk | None:
        rms = float(np.sqrt(np.mean(hop * hop)))
        is_speech = rms >= self.energy_threshold
        self.latest_meter = MeterReading(rms=rms, is_speech=is_speech)

        hop_start_sample = self._processed_samples
        self._processed_samples += self.hop_samples

        if not self._in_speech:
            if is_speech:
                pre_hops = list(self._pre_roll)
                self._pre_roll.clear()
                self._in_speech = True
                self._speech_hops = [*pre_hops, hop]
                self._speech_rms = [self.energy_threshold] * len(pre_hops) + [rms]
                self._active_speech_samples = self.hop_samples
                self._trailing_silence_hops = 0
                self._chunk_start_sample = max(
                    0, hop_start_sample - len(pre_hops) * self.hop_samples
                )
            else:
                self._pre_roll.append(hop)
            return None

        # Currently inside a speech segment
        self._speech_hops.append(hop)
        self._speech_rms.append(rms)
        if is_speech:
            self._active_speech_samples += self.hop_samples
            self._trailing_silence_hops = 0
        else:
            self._trailing_silence_hops += 1

        silence_gap_hops = max(1, int(round(self.silence_gap_sec / self.hop_sec)))
        if self._trailing_silence_hops >= silence_gap_hops:
            chunk = self._finalize_current_chunk(trim_trailing_silence=True)
            self._reset_speech_state()
            return chunk

        max_hops = max(1, int(round(self.max_chunk_sec / self.hop_sec)))
        if len(self._speech_hops) >= max_hops:
            return self._split_at_low_energy()

        return None

    def _split_at_low_energy(self) -> AudioChunk | None:
        """Split a long continuous utterance near the lowest-energy hop in the tail."""
        total_hops = len(self._speech_hops)
        search_hops = min(total_hops - 1, max(1, int(round(2.0 / self.hop_sec))))
        tail_start = total_hops - search_hops
        min_idx = tail_start + int(np.argmin(self._speech_rms[tail_start:]))

        emit_hops = self._speech_hops[: min_idx + 1]
        carry_hops = self._speech_hops[min_idx + 1 :]
        carry_rms = self._speech_rms[min_idx + 1 :]

        chunk = self._build_chunk(emit_hops)

        if carry_hops:
            self._speech_hops = carry_hops
            self._speech_rms = carry_rms
            self._chunk_start_sample += len(emit_hops) * self.hop_samples
            self._active_speech_samples = sum(
                self.hop_samples for r in carry_rms if r >= self.energy_threshold
            )
            self._trailing_silence_hops = 0
        else:
            self._reset_speech_state()

        return chunk

    def _finalize_current_chunk(self, *, trim_trailing_silence: bool) -> AudioChunk | None:
        min_speech_samples = int(round(self.min_speech_sec * self.sample_rate))
        if self._active_speech_samples < min_speech_samples:
            return None

        hops = self._speech_hops
        if trim_trailing_silence and self._trailing_silence_hops > 2:
            # Keep ~100 ms trailing context instead of the full 1.0s silence gap
            keep_tail = self._trailing_silence_hops - 2
            if keep_tail > 0 and len(hops) > keep_tail:
                hops = hops[:-keep_tail]

        return self._build_chunk(hops)

    def _build_chunk(self, hops: list[np.ndarray]) -> AudioChunk | None:
        if not hops:
            return None
        audio = np.concatenate(hops).astype(np.float32, copy=False)
        start_ms = int(round(self._chunk_start_sample * 1000 / self.sample_rate))
        end_ms = start_ms + int(round(audio.size * 1000 / self.sample_rate))
        return AudioChunk(samples=audio, start_ms=start_ms, end_ms=end_ms)

    def _reset_speech_state(self) -> None:
        self._in_speech = False
        self._speech_hops = []
        self._speech_rms = []
        self._active_speech_samples = 0
        self._trailing_silence_hops = 0
        self._chunk_start_sample = self._processed_samples
