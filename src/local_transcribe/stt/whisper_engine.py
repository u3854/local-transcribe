"""MLX Whisper inference engine with warm caching and clean unload."""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from local_transcribe.config import Settings


@dataclass
class TranscriptionResult:
    """Normalized output from Whisper inference."""

    text: str
    segments: list[dict[str, Any]] = field(default_factory=list)
    language: str | None = None
    inference_ms: int = 0


class WhisperEngine:
    """Thread-safe wrapper around `mlx_audio.stt` Whisper models."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._model: Any = None
        self._loading = False
        self._last_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_loading(self) -> bool:
        return self._loading

    def status(self) -> dict[str, Any]:
        return {
            "model_id": self.settings.model_id,
            "loaded": self.is_loaded,
            "loading": self._loading,
            "last_error": self._last_error,
            "hf_home": str(self.settings.hf_home),
        }

    def ensure_loaded(self) -> Any:
        """Load the MLX Whisper model if not already resident in memory."""
        with self._lock:
            if self._model is not None:
                return self._model
            self._loading = True
            self._last_error = None
            try:
                from mlx_audio.stt import load as stt_load

                model = stt_load(self.settings.model_id)
                if getattr(model, "_processor", None) is None:
                    self._attach_fallback_processor(model)
                self._model = model
                return self._model
            except Exception as exc:
                self._last_error = str(exc)
                raise
            finally:
                self._loading = False

    def _attach_fallback_processor(self, model: Any) -> None:
        """Attach an upstream WhisperProcessor when an MLX repo omits tokenizer files."""
        from transformers import WhisperProcessor

        mid = self.settings.model_id.lower()
        processor_repo = "openai/whisper-small"
        for variant in (
            "large-v3-turbo",
            "large-v3",
            "large-v2",
            "medium.en",
            "medium",
            "small.en",
            "small",
            "base.en",
            "base",
            "tiny.en",
            "tiny",
        ):
            if variant in mid:
                processor_repo = f"openai/whisper-{variant}"
                break
        model._processor = WhisperProcessor.from_pretrained(processor_repo)

    def transcribe_array(
        self,
        audio: np.ndarray,
        *,
        return_timestamps: bool = False,
        condition_on_previous_text: bool = False,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe a 16 kHz mono float32 waveform."""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return TranscriptionResult(text="")

        model = self.ensure_loaded()
        lang = language if language is not None else self.settings.language

        t0 = time.perf_counter()
        with self._lock:
            kwargs: dict[str, Any] = {
                "return_timestamps": return_timestamps,
                "condition_on_previous_text": condition_on_previous_text,
            }
            if lang:
                kwargs["language"] = lang
            output = model.generate(arr, **kwargs)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        text = (getattr(output, "text", "") or "").strip()
        raw_segments = getattr(output, "segments", None) or []
        norm_segments: list[dict[str, Any]] = []
        for seg in raw_segments:
            if isinstance(seg, dict):
                seg_text = (seg.get("text") or "").strip()
                if seg_text:
                    norm_segments.append(
                        {
                            "start": float(seg.get("start", 0.0)),
                            "end": float(seg.get("end", 0.0)),
                            "text": seg_text,
                        }
                    )

        return TranscriptionResult(
            text=text,
            segments=norm_segments,
            language=getattr(output, "language", None),
            inference_ms=elapsed_ms,
        )

    def unload(self) -> None:
        """Unload model from memory and clear MLX Metal cache."""
        with self._lock:
            if self._model is None:
                return
            self._model = None
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass
