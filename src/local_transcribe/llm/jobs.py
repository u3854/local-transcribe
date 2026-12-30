"""Background serial job runner for Phase 2 Notes & SRT Translation."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from local_transcribe.config import Settings
from local_transcribe.llm.client import LlmTraceRecorder, OpenAICompatClient
from local_transcribe.llm.notes import PipelineCancelled, run_notes_pipeline
from local_transcribe.llm.profiles import resolve_profile
from local_transcribe.llm.translate import (
    SrtTranslationCancelled,
    run_srt_translation_pipeline,
)
from local_transcribe.storage.cache import CacheManager
from local_transcribe.stt.srt import SrtJobManager


@dataclass
class LlmJob:
    job_id: str
    kind: str  # "notes" | "translate"
    target_id: str  # session_id or srt_job_id
    status: str = "queued"  # queued | running | done | cancelled | error
    progress: float = 0.0
    completed_steps: int = 0
    total_steps: int = 0
    message: str = "Queued"
    result_id: str | None = None
    result_payload: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    trace_recorder: LlmTraceRecorder | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        trace_summary = (
            self.trace_recorder.summary()
            if self.trace_recorder is not None
            else (
                self.result_payload.get("trace_summary")
                if isinstance(self.result_payload, dict)
                else None
            )
        )
        has_trace = bool(
            (self.trace_recorder is not None and self.trace_recorder.record_prompts)
            or (
                isinstance(self.result_payload, dict)
                and self.result_payload.get("has_trace")
            )
        )
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "target_id": self.target_id,
            "status": self.status,
            "progress": round(self.progress, 3),
            "completed_steps": self.completed_steps,
            "total_steps": self.total_steps,
            "message": self.message,
            "result_id": self.result_id,
            "result": self.result_payload,
            "has_trace": has_trace,
            "trace_summary": trace_summary,
            "error": self.error,
            "created_at": self.created_at,
        }


class LlmJobManager:
    """Runs Phase 2 LLM pipelines serially in background threads with cancellation."""

    def __init__(
        self,
        settings: Settings,
        cache: CacheManager,
        srt_jobs: SrtJobManager,
        *,
        client: OpenAICompatClient | None = None,
        on_before_heavy_llm: Callable[[], None] | None = None,
    ) -> None:
        self.settings = settings
        self.cache = cache
        self.srt_jobs = srt_jobs
        self.client = client or OpenAICompatClient(settings)
        self.on_before_heavy_llm = on_before_heavy_llm
        self._lock = threading.Lock()
        self._run_serial_lock = threading.Lock()
        self._jobs: dict[str, LlmJob] = {}

    def get_job(self, llm_job_id: str) -> LlmJob | None:
        with self._lock:
            return self._jobs.get(llm_job_id)

    def has_active_job(self) -> bool:
        """Return True when any LLM job is queued or running."""
        with self._lock:
            return any(j.status in ("queued", "running") for j in self._jobs.values())

    def update_settings(self, settings: Settings) -> None:
        """Update settings and underlying LLM client for future jobs."""
        self.settings = settings
        self.client.update_settings(settings)

    def get_job_trace(self, llm_job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(llm_job_id)
        if job is None or job.trace_recorder is None:
            return None
        payload = job.trace_recorder.to_dict()
        payload["job_id"] = job.job_id
        payload["status"] = job.status
        if job.result_id:
            payload["result_id"] = job.result_id
        return payload

    def cancel_job(self, llm_job_id: str) -> LlmJob | None:
        with self._lock:
            job = self._jobs.get(llm_job_id)
        if job is None:
            return None
        job.cancel_event.set()
        if job.status in ("queued", "running"):
            job.message = "Cancelling after current LLM step..."
        return job

    def start_notes_job(
        self,
        session_id: str,
        *,
        preset: str = "detailed",
        custom_instruction: str = "",
        include_visuals: bool = True,
        embed_images: bool = True,
        consolidate: bool = False,
        reasoning_effort: str | None = None,
        cooldown_every_n: int | None = None,
        cooldown_sec: float | None = None,
    ) -> LlmJob:
        # Verify session exists eagerly
        self.cache.read_segments(session_id)
        profile = resolve_profile(self.settings.llm_profile, self.settings.cache_dir)
        if not profile.supports_notes:
            raise ValueError(
                f"Active LLM profile '{profile.label}' does not support Notes generation. "
                "Switch to a general/VLM profile (e.g., Gemma 4) in Settings."
            )

        job_id = f"llm_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job = LlmJob(job_id=job_id, kind="notes", target_id=session_id)
        with self._lock:
            self._jobs[job_id] = job

        thread = threading.Thread(
            target=self._run_notes_job,
            kwargs={
                "job": job,
                "session_id": session_id,
                "preset": preset,
                "custom_instruction": custom_instruction,
                "include_visuals": include_visuals,
                "embed_images": embed_images,
                "consolidate": consolidate,
                "reasoning_effort": reasoning_effort,
                "cooldown_every_n": cooldown_every_n,
                "cooldown_sec": cooldown_sec,
            },
            daemon=True,
        )
        thread.start()
        return job

    def start_translate_job(
        self,
        srt_job_id: str,
        *,
        target_language: str,
        include_visuals: bool = True,
        bilingual: bool = False,
        glossary: str = "",
        background_context: str = "",
        strategy: str | None = None,
        batch_size: int | None = None,
        reasoning_effort: str | None = None,
        cooldown_every_n: int | None = None,
        cooldown_sec: float | None = None,
    ) -> LlmJob:
        srt_job = self.srt_jobs.get_job(srt_job_id)
        if srt_job is None or srt_job.status != "done" or not srt_job.srt_text.strip():
            raise FileNotFoundError(f"Completed SRT job not found: {srt_job_id}")
        if not target_language.strip():
            raise ValueError("Target language is required.")

        job_id = f"llm_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job = LlmJob(job_id=job_id, kind="translate", target_id=srt_job_id)
        with self._lock:
            self._jobs[job_id] = job

        thread = threading.Thread(
            target=self._run_translate_job,
            kwargs={
                "job": job,
                "srt_job_id": srt_job_id,
                "target_language": target_language.strip(),
                "include_visuals": include_visuals,
                "bilingual": bilingual,
                "glossary": glossary,
                "background_context": background_context,
                "strategy": strategy,
                "batch_size": batch_size,
                "reasoning_effort": reasoning_effort,
                "cooldown_every_n": cooldown_every_n,
                "cooldown_sec": cooldown_sec,
            },
            daemon=True,
        )
        thread.start()
        return job

    def _prepare_memory(self) -> None:
        if self.settings.llm_auto_unload_whisper and self.on_before_heavy_llm:
            self.on_before_heavy_llm()

    def _run_notes_job(
        self,
        *,
        job: LlmJob,
        session_id: str,
        preset: str,
        custom_instruction: str,
        include_visuals: bool,
        embed_images: bool,
        consolidate: bool,
        reasoning_effort: str | None,
        cooldown_every_n: int | None,
        cooldown_sec: float | None,
    ) -> None:
        try:
            with self._run_serial_lock:
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    job.message = "Cancelled"
                    return
                job.status = "running"
                job.message = "Preparing transcript & visual timeline..."
                self._prepare_memory()

                session = self.cache.get_session(session_id)
                segments = self.cache.read_segments(session_id)
                frames = self.cache.list_session_frames(session_id)
                frames_dir = self.settings.sessions_dir / Path(session_id).name / "frames"

                active_profile = resolve_profile(self.settings.llm_profile, self.settings.cache_dir)
                trace_recorder = LlmTraceRecorder(
                    kind="notes",
                    target_id=session_id,
                    model_id=self.settings.llm_model,
                    profile_id=active_profile.id,
                    record_prompts=self.settings.llm_save_trace,
                )
                job.trace_recorder = trace_recorder

                def on_progress(frac: float, done: int, total: int, msg: str) -> None:
                    job.progress = frac
                    job.completed_steps = done
                    job.total_steps = total
                    job.message = msg

                result = run_notes_pipeline(
                    self.client,
                    self.settings,
                    segments,
                    frames,
                    frames_dir=frames_dir,
                    preset=preset,
                    custom_instruction=custom_instruction,
                    include_visuals=include_visuals,
                    embed_images=embed_images,
                    consolidate=consolidate,
                    reasoning_effort=reasoning_effort,
                    cooldown_every_n=cooldown_every_n,
                    cooldown_sec=cooldown_sec,
                    cancel_event=job.cancel_event,
                    on_progress=on_progress,
                    trace_recorder=trace_recorder,
                )

                trace_summary = trace_recorder.summary()
                saved = self.cache.save_session_note(
                    session_id,
                    preset=preset,
                    custom_instruction=custom_instruction,
                    markdown=result.markdown,
                    referenced_frames=result.referenced_frames,
                    include_visuals=include_visuals,
                    embed_images=embed_images,
                    consolidated=result.consolidated,
                    chunk_count=result.chunk_count,
                    model_id=self.settings.llm_model,
                    session_title=str(
                        session.get("name") or session.get("created_at") or session_id
                    ),
                    trace_summary=trace_summary,
                    trace_data=trace_recorder.to_dict() if self.settings.llm_save_trace else None,
                )
                job.result_id = saved["note_id"]
                job.result_payload = saved
                job.status = "done"
                job.progress = 1.0
                job.message = (
                    f"Notes ready ({result.chunk_count} chunk(s), {len(result.referenced_frames)} image(s))"
                )
        except PipelineCancelled:
            job.status = "cancelled"
            job.message = "Cancelled"
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.message = f"Failed: {exc}"

    def _run_translate_job(
        self,
        *,
        job: LlmJob,
        srt_job_id: str,
        target_language: str,
        include_visuals: bool,
        bilingual: bool,
        glossary: str,
        background_context: str,
        strategy: str | None,
        batch_size: int | None,
        reasoning_effort: str | None,
        cooldown_every_n: int | None,
        cooldown_sec: float | None,
    ) -> None:
        try:
            with self._run_serial_lock:
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    job.message = "Cancelled"
                    return
                job.status = "running"
                job.message = "Preparing SRT translation..."
                self._prepare_memory()

                srt_job = self.srt_jobs.get_job(srt_job_id)
                if srt_job is None or not srt_job.srt_text.strip():
                    raise FileNotFoundError(f"SRT job not found: {srt_job_id}")

                active_profile = resolve_profile(self.settings.llm_profile, self.settings.cache_dir)
                eff_strategy = (strategy or "").strip() or active_profile.translate_strategy
                want_frames = (
                    include_visuals
                    and self.settings.llm_enable_vision
                    and active_profile.supports_vision
                    and eff_strategy == "scene_grounded"
                )

                frames = []
                frames_dir: Path | None = None
                if want_frames:
                    job.message = "Checking / extracting video keyframes for scene context..."
                    frames = self.srt_jobs.ensure_job_frames(
                        srt_job_id,
                        on_progress=lambda _f, msg: setattr(job, "message", msg),
                    )
                    if frames:
                        frames_dir = self.settings.jobs_dir / Path(srt_job_id).name / "frames"

                def on_progress(frac: float, done: int, total: int, msg: str) -> None:
                    job.progress = frac
                    job.completed_steps = done
                    job.total_steps = total
                    job.message = msg

                trace_recorder = LlmTraceRecorder(
                    kind="translate",
                    target_id=srt_job_id,
                    model_id=self.settings.llm_model,
                    profile_id=active_profile.id,
                    strategy=eff_strategy,
                    record_prompts=self.settings.llm_save_trace,
                )
                job.trace_recorder = trace_recorder

                result = run_srt_translation_pipeline(
                    self.client,
                    self.settings,
                    srt_job.srt_text,
                    target_language=target_language,
                    frames=frames,
                    frames_dir=frames_dir,
                    batch_size=batch_size,
                    include_visuals=include_visuals,
                    bilingual=bilingual,
                    glossary=glossary,
                    background_context=background_context,
                    strategy=strategy,
                    profile=active_profile,
                    reasoning_effort=reasoning_effort,
                    cooldown_every_n=cooldown_every_n,
                    cooldown_sec=cooldown_sec,
                    cancel_event=job.cancel_event,
                    on_progress=on_progress,
                    trace_recorder=trace_recorder,
                )

                trace_summary = trace_recorder.summary()
                saved = self.cache.save_srt_translation(
                    srt_job_id,
                    target_language=result.target_language,
                    srt_text=result.srt_text,
                    cue_count=result.cue_count,
                    batch_count=result.batch_count,
                    used_frame_count=result.used_frame_count,
                    fallback_cues=result.fallback_cues,
                    bilingual=bilingual,
                    model_id=self.settings.llm_model,
                    profile_id=result.profile_id,
                    strategy=result.strategy,
                    trace_summary=trace_summary,
                    trace_data=trace_recorder.to_dict() if self.settings.llm_save_trace else None,
                )
                job.result_id = saved["trans_id"]
                job.result_payload = saved
                job.status = "done"
                job.progress = 1.0
                job.message = (
                    f"Translated {result.cue_count} cues ({result.used_frame_count} frame(s) used)"
                )
        except SrtTranslationCancelled:
            job.status = "cancelled"
            job.message = "Cancelled"
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.message = f"Failed: {exc}"
