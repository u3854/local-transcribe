"""FastAPI backend, WebSocket live coordinator, and REST APIs."""

from __future__ import annotations

import asyncio
import json
import queue
import shutil
import socket
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from local_transcribe import __version__
from local_transcribe.audio.chunker import AudioChunk, SilenceChunker
from local_transcribe.audio.server_capture import (
    ServerAudioCapture,
    list_input_devices,
    sc_helper_status,
)
from local_transcribe.config import (
    Settings,
    detect_lan_ip,
    get_settings,
    normalize_llm_base_url,
    save_runtime_llm_overrides,
    save_runtime_model_override,
    update_env_host_setting,
)
from local_transcribe.llm.client import OpenAICompatClient
from local_transcribe.llm.jobs import LlmJobManager
from local_transcribe.llm.notes import NOTE_PRESETS
from local_transcribe.llm.profiles import list_profiles, resolve_profile
from local_transcribe.storage.cache import (
    CacheManager,
    ClearScope,
    TranscriptSegment,
    format_ms_clock,
    sanitize_client_id,
)
from local_transcribe.stt.srt import SrtJobManager, display_upload_name
from local_transcribe.stt.whisper_engine import WhisperEngine
from local_transcribe.visual.frames import (
    FrameSignature,
    FrameTrigger,
    compute_signature,
    is_significant_change,
)
from local_transcribe.visual.mac_capture import (
    grab_mac_target_jpeg,
    list_capture_targets,
    sc_screen_helper_status,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class ClearCacheRequest(BaseModel):
    scope: ClearScope = "uploads_and_jobs"


class SelectModelRequest(BaseModel):
    model_id: str


class LocalSrtRequest(BaseModel):
    path: str
    extract_frames: bool | None = None
    language: str | None = None


class RetranscribeRequest(BaseModel):
    extract_frames: bool | None = None
    language: str | None = None


class VisualTarget(BaseModel):
    target_type: Literal["window", "display"] = "display"
    target_id: int = 0
    label: str = "Primary Display"


class RenameSessionRequest(BaseModel):
    name: str = ""


class NotesGenerateRequest(BaseModel):
    preset: str = "detailed"
    custom_instruction: str = ""
    include_visuals: bool = True
    embed_images: bool = True
    consolidate: bool = False
    reasoning_effort: str | None = None
    cooldown_every_n: int | None = None
    cooldown_sec: float | None = None


class SrtTranslateRequest(BaseModel):
    target_language: str
    include_visuals: bool = True
    bilingual: bool = False
    glossary: str = ""
    background_context: str = ""
    strategy: str | None = None
    batch_size: int | None = None
    reasoning_effort: str | None = None
    cooldown_every_n: int | None = None
    cooldown_sec: float | None = None


class LlmConfigUpdateRequest(BaseModel):
    base_url: str
    model: str = "local-model"
    profile: str | None = None
    vision_base_url: str = ""
    vision_model: str = ""
    api_key: str | None = None
    clear_api_key: bool = False


class LanConfigUpdateRequest(BaseModel):
    allow_lan: bool


class LiveSession:
    """State and background threads for a single live transcription session."""

    def __init__(
        self,
        coordinator: LiveCoordinator,
        *,
        settings: Settings,
        cache: CacheManager,
        engine: WhisperEngine,
        session_meta: dict[str, Any],
        mode: Literal["client", "server"],
        source: Literal["mic", "system", "both"],
        client_label: str,
        owner_ws: WebSocket | None,
        chunker: SilenceChunker,
        visual_recording: bool,
        visual_mode: Literal["change", "interval"],
        visual_target: dict[str, Any],
        ephemeral: bool = False,
    ) -> None:
        self.coordinator = coordinator
        self.settings = settings
        self.cache = cache
        self.engine = engine

        self.meta = session_meta
        self.session_id: str = session_meta["session_id"]
        self.client_id: str | None = sanitize_client_id(session_meta.get("client_id"))
        self.capture_mode = mode
        self.source_type = source
        self.client_label = client_label
        self.owner_ws = owner_ws
        self.ephemeral = ephemeral

        self._lock = threading.Lock()
        self.state: Literal["idle", "recording", "paused"] = "recording"
        self.chunker = chunker
        self.segment_index = 0

        self.server_capture: ServerAudioCapture | None = None
        self.chunk_queue: queue.Queue[AudioChunk | None] = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.meter_stop = threading.Event()
        self.meter_thread: threading.Thread | None = None

        self.visual_recording = visual_recording
        self.visual_mode = visual_mode
        self.visual_target = visual_target
        self.visual_index = 0
        self.last_saved_sig: FrameSignature | None = None
        self.last_saved_monotonic = 0.0
        self.started_monotonic = time.monotonic()
        self.paused_started_monotonic = 0.0
        self.paused_total_sec = 0.0
        self.visual_stop = threading.Event()
        self.visual_thread: threading.Thread | None = None
        self.visual_grab_lock = threading.Lock()

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "capture_mode": self.capture_mode,
                "source_type": self.source_type,
                "client_label": self.client_label,
                "session": self.meta,
                "vad": {
                    "energy_threshold": self.chunker.energy_threshold,
                    "silence_gap_sec": self.chunker.silence_gap_sec,
                    "min_speech_sec": self.chunker.min_speech_sec,
                    "max_chunk_sec": self.chunker.max_chunk_sec,
                },
                "visual": {
                    "recording": self.visual_recording,
                    "mode": self.visual_mode,
                    "target": dict(self.visual_target),
                    "frame_count": self.visual_index,
                },
            }

    def summary_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "state": self.state,
                "capture_mode": self.capture_mode,
                "source_type": self.source_type,
                "client_label": self.client_label,
                "name": self.meta.get("name", ""),
                "created_at": self.meta.get("created_at"),
                "segment_count": self.segment_index,
                "frame_count": self.visual_index,
                "visual_recording": self.visual_recording,
            }

    def active_elapsed_ms(self) -> int:
        with self._lock:
            if self.started_monotonic <= 0:
                return 0
            now = (
                self.paused_started_monotonic
                if self.state == "paused" and self.paused_started_monotonic > 0
                else time.monotonic()
            )
            return max(
                0,
                int((now - self.started_monotonic - self.paused_total_sec) * 1000),
            )

    def start(
        self,
        *,
        device_id: int | None = None,
        audio_app: dict[str, Any] | None = None,
    ) -> None:
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

        self.meter_stop.clear()
        self.meter_thread = threading.Thread(target=self._meter_loop, daemon=True)
        self.meter_thread.start()

        if self.capture_mode == "server":
            app_cfg = audio_app or {}
            capture = ServerAudioCapture(
                self.settings,
                source=self.source_type,
                device_id=device_id,
                on_samples=self.ingest_float32,
                on_error=self._on_capture_error,
                audio_app_bundle_id=app_cfg.get("bundle_id"),
                audio_app_pid=app_cfg.get("process_id"),
                audio_app_name=app_cfg.get("app_name"),
            )
            try:
                capture.start()
            except Exception:
                self._abort_startup()
                raise
            self.server_capture = capture

        if self.capture_mode == "server" and self.visual_recording:
            self.ensure_visual_thread()

    def _abort_startup(self) -> None:
        self.meter_stop.set()
        self.visual_stop.set()
        self.chunk_queue.put(None)
        if self.worker_thread is not None:
            self.worker_thread.join(timeout=1.0)
        if self.meter_thread is not None:
            self.meter_thread.join(timeout=1.0)
        with self._lock:
            self.state = "idle"

    def pause(self) -> None:
        with self._lock:
            if self.state != "recording":
                return
            self.state = "paused"
            self.paused_started_monotonic = time.monotonic()
            flushed = self.chunker.set_paused(True)
            for chunk in flushed:
                self.chunk_queue.put(chunk)

    def resume(self) -> None:
        with self._lock:
            if self.state != "paused":
                return
            if self.paused_started_monotonic > 0:
                self.paused_total_sec += max(0.0, time.monotonic() - self.paused_started_monotonic)
                self.paused_started_monotonic = 0.0
            self.state = "recording"
            self.chunker.set_paused(False)

    def stop(self) -> None:
        with self._lock:
            if self.state == "idle":
                return
            capture = self.server_capture
            self.server_capture = None
            worker = self.worker_thread
            meter = self.meter_thread
            visual = self.visual_thread
            self.meter_stop.set()
            self.visual_stop.set()

        if capture is not None:
            capture.stop()
        if visual is not None:
            visual.join(timeout=3.0)

        with self._lock:
            flushed = self.chunker.flush()
            for chunk in flushed:
                self.chunk_queue.put(chunk)
            self.chunk_queue.put(None)

        if worker is not None:
            worker.join(timeout=20.0)
        if meter is not None:
            meter.join(timeout=1.0)

        with self._lock:
            self.state = "idle"
            self.worker_thread = None
            self.meter_thread = None
            self.visual_thread = None
            self.visual_recording = False

    def update_vad(self, vad_config: dict[str, Any]) -> None:
        with self._lock:
            self.chunker.update_params(
                energy_threshold=vad_config.get("energy_threshold"),
                silence_gap_sec=vad_config.get("silence_gap_sec"),
                min_speech_sec=vad_config.get("min_speech_sec"),
                max_chunk_sec=vad_config.get("max_chunk_sec"),
            )

    def update_visual(self, visual_config: dict[str, Any]) -> tuple[bool, bool]:
        should_start = False
        should_stop = False
        with self._lock:
            if "mode" in visual_config and visual_config["mode"] in ("change", "interval"):
                self.visual_mode = visual_config["mode"]
            if isinstance(visual_config.get("target"), dict):
                self.visual_target = LiveCoordinator._sanitize_target(visual_config["target"])
            if "recording" in visual_config:
                next_rec = bool(visual_config["recording"])
                if next_rec != self.visual_recording:
                    self.visual_recording = next_rec
                    if self.capture_mode == "server" and self.state != "idle":
                        should_start = next_rec
                        should_stop = not next_rec
        return should_start, should_stop

    def ensure_visual_thread(self) -> None:
        with self._lock:
            if self.visual_thread is not None and self.visual_thread.is_alive():
                return
            self.visual_stop.clear()
            thread = threading.Thread(target=self._visual_loop, daemon=True)
            self.visual_thread = thread
            thread.start()

    def stop_visual_thread(self) -> None:
        with self._lock:
            thread = self.visual_thread
            self.visual_stop.set()
        if thread is not None:
            thread.join(timeout=3.0)
        with self._lock:
            self.visual_thread = None

    def ingest_float32(self, samples: np.ndarray) -> None:
        with self._lock:
            if self.state != "recording":
                return
            chunks = self.chunker.push_samples(samples)
        for chunk in chunks:
            self.chunk_queue.put(chunk)

    def _on_capture_error(self, message: str) -> None:
        self.coordinator._broadcast_session(
            self.session_id,
            {"type": "error", "session_id": self.session_id, "message": message},
        )

    def _visual_loop(self) -> None:
        while not self.visual_stop.is_set():
            with self._lock:
                state = self.state
                mode = self.capture_mode
                rec = self.visual_recording
                vmode = self.visual_mode
                target = dict(self.visual_target)

            if state == "idle" or mode != "server" or not rec:
                break

            if state == "recording":
                try:
                    raw_bytes, label = grab_mac_target_jpeg(
                        self.settings,
                        target_type=target["target_type"],
                        target_id=int(target["target_id"]),
                    )
                    self.coordinator.ingest_frame_bytes(
                        self.session_id,
                        raw_bytes,
                        trigger=vmode,
                        capture_mode="server",
                        target_label=label,
                    )
                except Exception as exc:
                    self._on_capture_error(f"Visual capture error: {exc}")
                    if "no longer visible" in str(exc).lower():
                        with self._lock:
                            self.visual_recording = False
                        self.coordinator._broadcast_state()
                        break

            wait_sec = (
                self.settings.visual_fixed_interval_sec
                if vmode == "interval"
                else self.settings.visual_poll_interval_sec
            )
            if self.visual_stop.wait(max(0.5, wait_sec)):
                break

    def _worker_loop(self) -> None:
        while True:
            chunk = self.chunk_queue.get()
            if chunk is None:
                break
            try:
                result = self.engine.transcribe_array(
                    chunk.samples,
                    return_timestamps=False,
                    condition_on_previous_text=False,
                )
                text = result.text.strip()
                if not text:
                    continue

                with self._lock:
                    source_label = f"{self.capture_mode}:{self.source_type}"
                    self.segment_index += 1
                    idx = self.segment_index

                seg = TranscriptSegment(
                    index=idx,
                    start_ms=chunk.start_ms,
                    end_ms=chunk.end_ms,
                    wall_time=datetime.now().strftime("%H:%M:%S"),
                    source=source_label,
                    text=text,
                )
                if not self.ephemeral:
                    self.cache.append_segment(self.session_id, seg)

                self.coordinator._broadcast_session(
                    self.session_id,
                    {
                        "type": "segment",
                        "session_id": self.session_id,
                        "segment": {
                            **seg.to_dict(),
                            "elapsed_clock": format_ms_clock(seg.start_ms),
                            "inference_ms": result.inference_ms,
                        },
                    },
                )
            except Exception as exc:
                self._on_capture_error(f"Transcription error: {exc}")

    def _meter_loop(self) -> None:
        while not self.meter_stop.wait(0.08):
            with self._lock:
                if self.state != "recording":
                    continue
                meter = self.chunker.latest_meter
            self.coordinator._broadcast_session(
                self.session_id,
                {
                    "type": "meter",
                    "session_id": self.session_id,
                    "rms": round(meter.rms, 5),
                    "is_speech": meter.is_speech,
                },
            )


class LiveCoordinator:
    """Coordinates up to `max_concurrent_live_sessions` simultaneous live sessions."""

    def __init__(
        self,
        settings: Settings,
        cache: CacheManager,
        engine: WhisperEngine,
    ) -> None:
        self.settings = settings
        self.cache = cache
        self.engine = engine

        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[WebSocket] = set()
        self._sessions: dict[str, LiveSession] = {}
        self._ws_session: dict[WebSocket, str] = {}
        self._ws_client_id: dict[WebSocket, str | None] = {}

        self.default_visual_mode: Literal["change", "interval"] = settings.visual_mode_default
        self.default_visual_target: dict[str, Any] = {
            "target_type": "display",
            "target_id": 0,
            "label": "Primary Display",
        }

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def active_session_ids(self) -> list[str]:
        with self._lock:
            return list(self._sessions.keys())

    @property
    def active_session_id(self) -> str | None:
        with self._lock:
            for sid in self._sessions:
                return sid
            return None

    @property
    def state(self) -> Literal["idle", "recording", "paused"]:
        with self._lock:
            for sess in self._sessions.values():
                if sess.state == "recording":
                    return "recording"
            for sess in self._sessions.values():
                return sess.state
            return "idle"

    def _idle_status(self) -> dict[str, Any]:
        return {
            "state": "idle",
            "capture_mode": None,
            "source_type": None,
            "client_label": None,
            "session": None,
            "vad": {
                "energy_threshold": self.settings.energy_threshold,
                "silence_gap_sec": self.settings.silence_gap_sec,
                "min_speech_sec": self.settings.min_speech_sec,
                "max_chunk_sec": self.settings.max_chunk_sec,
            },
            "visual": {
                "recording": False,
                "mode": self.default_visual_mode,
                "target": dict(self.default_visual_target),
                "frame_count": 0,
            },
        }

    def status_dict_for_ws(
        self,
        ws: WebSocket | None = None,
        *,
        client_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            scope_cid = sanitize_client_id(client_id)
            if scope_cid is None and ws is not None:
                scope_cid = self._ws_client_id.get(ws)

            if scope_cid is not None:
                visible_sessions = [
                    s for s in self._sessions.values() if s.client_id == scope_cid
                ]
            else:
                visible_sessions = list(self._sessions.values())

            summaries = [s.summary_dict() for s in visible_sessions]
            server_busy = any(s.capture_mode == "server" for s in self._sessions.values())
            target_sess: LiveSession | None = None
            if ws is not None:
                bound_id = self._ws_session.get(ws)
                if bound_id and bound_id in self._sessions:
                    candidate = self._sessions[bound_id]
                    if scope_cid is None or candidate.client_id == scope_cid:
                        target_sess = candidate
            elif visible_sessions:
                target_sess = visible_sessions[0]

        base = target_sess.status_dict() if target_sess is not None else self._idle_status()
        base.update(
            {
                "active_count": len(summaries),
                "max_sessions": self.settings.max_concurrent_live_sessions,
                "server_capture_busy": server_busy,
                "active_sessions": summaries,
            }
        )
        return base

    def status_dict(self, *, client_id: str | None = None) -> dict[str, Any]:
        return self.status_dict_for_ws(None, client_id=client_id)

    async def register_client(self, ws: WebSocket) -> None:
        await ws.accept()
        ws_cid = sanitize_client_id(ws.query_params.get("client_id"))
        with self._lock:
            self._clients.add(ws)
            self._ws_client_id[ws] = ws_cid
        await ws.send_json({"type": "state", **self.status_dict_for_ws(ws)})

    async def unregister_client(self, ws: WebSocket) -> None:
        owned_sid: str | None = None
        with self._lock:
            self._clients.discard(ws)
            self._ws_session.pop(ws, None)
            self._ws_client_id.pop(ws, None)
            for sid, sess in self._sessions.items():
                if sess.owner_ws is ws and sess.capture_mode == "client":
                    owned_sid = sid
                    break
        if owned_sid:
            await asyncio.to_thread(self.stop_session, session_id=owned_sid)

    def subscribe_client(self, ws: WebSocket, *, session_id: str | None) -> dict[str, Any]:
        with self._lock:
            ws_cid = self._ws_client_id.get(ws)
            if not session_id:
                own_id = next(
                    (sid for sid, s in self._sessions.items() if s.owner_ws is ws),
                    None,
                )
                if own_id:
                    self._ws_session[ws] = own_id
                else:
                    self._ws_session.pop(ws, None)
            elif session_id in self._sessions:
                sess = self._sessions[session_id]
                if ws_cid is not None and sess.client_id != ws_cid:
                    raise RuntimeError("Selected live session is no longer active.")
                self._ws_session[ws] = session_id
            else:
                raise RuntimeError("Selected live session is no longer active.")
            return self.status_dict_for_ws(ws)

    def _resolve_session(
        self,
        *,
        session_id: str | None = None,
        ws: WebSocket | None = None,
        prefer_server: bool = False,
    ) -> LiveSession | None:
        with self._lock:
            ws_cid = self._ws_client_id.get(ws) if ws is not None else None
            if session_id:
                sess = self._sessions.get(session_id)
                if sess is not None and ws_cid is not None and sess.client_id != ws_cid:
                    return None
                return sess
            if ws is not None:
                bound = self._ws_session.get(ws)
                if bound and bound in self._sessions:
                    sess = self._sessions[bound]
                    if ws_cid is None or sess.client_id == ws_cid:
                        return sess
                for sess in self._sessions.values():
                    if sess.owner_ws is ws:
                        return sess
            if prefer_server:
                for sess in self._sessions.values():
                    if sess.capture_mode == "server" and (
                        ws_cid is None or sess.client_id == ws_cid
                    ):
                        return sess
            visible = (
                [s for s in self._sessions.values() if s.client_id == ws_cid]
                if ws_cid is not None
                else list(self._sessions.values())
            )
            if len(visible) == 1:
                return visible[0]
            return None

    def start_session(
        self,
        *,
        mode: Literal["client", "server"],
        source: Literal["mic", "system", "both"],
        device_id: int | None = None,
        audio_app: dict[str, Any] | None = None,
        vad_config: dict[str, Any] | None = None,
        visual_config: dict[str, Any] | None = None,
        client_label: str | None = None,
        session_name: str | None = None,
        client_id: str | None = None,
        ephemeral: bool = False,
        owner_ws: WebSocket | None = None,
    ) -> str:
        with self._lock:
            if owner_ws is not None and any(
                s.owner_ws is owner_ws for s in self._sessions.values()
            ):
                raise RuntimeError(
                    "This browser already has an active capture session. Stop it first."
                )
            limit = self.settings.max_concurrent_live_sessions
            if len(self._sessions) >= limit:
                raise RuntimeError(
                    f"Maximum concurrent live sessions ({limit}) reached. Stop an active session first."
                )
            if mode == "server" and any(
                s.capture_mode == "server" for s in self._sessions.values()
            ):
                raise RuntimeError(
                    "Server Mac capture is already in use by another active session."
                )

            chunker = self._new_chunker(vad_config)
            vmode = self.default_visual_mode
            vtarget = dict(self.default_visual_target)
            vrec = False
            if visual_config:
                if "mode" in visual_config and visual_config["mode"] in ("change", "interval"):
                    vmode = visual_config["mode"]
                if isinstance(visual_config.get("target"), dict):
                    vtarget = self._sanitize_target(visual_config["target"])
                if "recording" in visual_config:
                    vrec = bool(visual_config["recording"])

            resolved_label = (
                (client_label or "Browser") if mode == "client" else socket.gethostname()
            )
            resolved_client_id = sanitize_client_id(client_id)
            if resolved_client_id is None and owner_ws is not None:
                resolved_client_id = self._ws_client_id.get(owner_ws)
            model_id = str(self.engine.status().get("model_id") or self.settings.model_id)
            if ephemeral:
                now = datetime.now()
                session_meta = {
                    "session_id": f"ephemeral_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}",
                    "name": (session_name or "").strip(),
                    "created_at": now.isoformat(timespec="seconds"),
                    "capture_mode": mode,
                    "source_type": source,
                    "model_id": model_id,
                    "client_id": resolved_client_id,
                    "ephemeral": True,
                }
            else:
                session_meta = self.cache.create_session(
                    capture_mode=mode,
                    source_type=source,
                    model_id=model_id,
                    name=session_name or "",
                    client_id=resolved_client_id,
                )
            session = LiveSession(
                self,
                settings=self.settings,
                cache=self.cache,
                engine=self.engine,
                session_meta=session_meta,
                mode=mode,
                source=source,
                client_label=resolved_label,
                owner_ws=owner_ws,
                chunker=chunker,
                visual_recording=vrec,
                visual_mode=vmode,
                visual_target=vtarget,
                ephemeral=ephemeral,
            )
            session.start(device_id=device_id, audio_app=audio_app)

            self._sessions[session.session_id] = session
            if owner_ws is not None:
                self._ws_session[owner_ws] = session.session_id

        threading.Thread(target=self._warmup_model, daemon=True).start()
        self._broadcast_state()
        return session.session_id

    def pause_session(
        self,
        *,
        session_id: str | None = None,
        ws: WebSocket | None = None,
    ) -> None:
        sess = self._resolve_session(session_id=session_id, ws=ws)
        if sess is None:
            return
        sess.pause()
        self._broadcast_state()

    def resume_session(
        self,
        *,
        session_id: str | None = None,
        ws: WebSocket | None = None,
    ) -> None:
        sess = self._resolve_session(session_id=session_id, ws=ws)
        if sess is None:
            return
        sess.resume()
        self._broadcast_state()

    def stop_session(
        self,
        *,
        session_id: str | None = None,
        ws: WebSocket | None = None,
    ) -> None:
        sess = self._resolve_session(session_id=session_id, ws=ws)
        if sess is None:
            return
        sid = sess.session_id
        sess.stop()

        with self._lock:
            self._sessions.pop(sid, None)
            stale_ws = [client for client, bound in self._ws_session.items() if bound == sid]
            for client in stale_ws:
                self._ws_session.pop(client, None)
            any_remaining = bool(self._sessions)

        if not any_remaining and not self.settings.keep_model_loaded:
            self.engine.unload()

        self._broadcast_state()

    def stop_all_sessions(self) -> None:
        for sid in self.active_session_ids:
            self.stop_session(session_id=sid)

    def rename_session(
        self,
        session_id: str,
        name: str,
        *,
        client_id: str | None = None,
    ) -> dict[str, Any]:
        self.cache.verify_session_owner(session_id, client_id)
        updated = self.cache.rename_session(session_id, name)
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is not None:
                sess.meta["name"] = updated["name"]
        if sess is not None:
            self._broadcast_state()
        return updated

    def update_source(
        self,
        source: Literal["mic", "system", "both"],
        *,
        session_id: str | None = None,
        ws: WebSocket | None = None,
    ) -> None:
        sess = self._resolve_session(session_id=session_id, ws=ws)
        if sess is None:
            return
        if sess.capture_mode != "client":
            raise RuntimeError("Dynamic source updates are only supported for client capture sessions.")
        updated = self.cache.update_session_source(sess.session_id, source)
        with sess._lock:
            sess.source_type = source
            sess.meta["source_type"] = updated["source_type"]
        self._broadcast_state()

    def update_vad(
        self,
        vad_config: dict[str, Any],
        *,
        session_id: str | None = None,
        ws: WebSocket | None = None,
    ) -> None:
        sess = self._resolve_session(session_id=session_id, ws=ws)
        if sess is None:
            return
        sess.update_vad(vad_config)
        self._broadcast_state()

    def update_visual(
        self,
        visual_config: dict[str, Any],
        *,
        session_id: str | None = None,
        ws: WebSocket | None = None,
    ) -> None:
        sess = self._resolve_session(session_id=session_id, ws=ws)
        if sess is None:
            with self._lock:
                if "mode" in visual_config and visual_config["mode"] in ("change", "interval"):
                    self.default_visual_mode = visual_config["mode"]
                if isinstance(visual_config.get("target"), dict):
                    self.default_visual_target = self._sanitize_target(visual_config["target"])
            self._broadcast_state()
            return

        should_start, should_stop = sess.update_visual(visual_config)
        if should_stop:
            sess.stop_visual_thread()
        elif should_start:
            sess.ensure_visual_thread()
        self._broadcast_state()

    def grab_server_frame(
        self,
        *,
        session_id: str | None = None,
        ws: WebSocket | None = None,
        trigger: FrameTrigger = "manual",
    ) -> dict[str, Any]:
        sess = self._resolve_session(session_id=session_id, ws=ws, prefer_server=True)
        if sess is None:
            raise RuntimeError("Start a live session before grabbing a screen frame.")
        if sess.capture_mode != "server":
            raise RuntimeError("Server frame grab is only available in Server Mac mode.")
        with sess._lock:
            target = dict(sess.visual_target)
            sid = sess.session_id
        raw_bytes, label = grab_mac_target_jpeg(
            self.settings,
            target_type=target["target_type"],
            target_id=int(target["target_id"]),
        )
        return self.ingest_frame_bytes(
            sid,
            raw_bytes,
            trigger=trigger,
            capture_mode="server",
            target_label=label,
        )

    def ingest_frame_bytes(
        self,
        session_id: str,
        image_bytes: bytes,
        *,
        trigger: FrameTrigger = "manual",
        capture_mode: str = "client",
        target_label: str = "Browser Screen",
        elapsed_ms: int | None = None,
        client_id: str | None = None,
    ) -> dict[str, Any]:
        self.cache.verify_session_owner(session_id, client_id)
        with self._lock:
            sess = self._sessions.get(session_id)

        grab_lock = sess.visual_grab_lock if sess is not None else threading.Lock()
        with grab_lock:
            if sess is not None:
                with sess._lock:
                    is_active = sess.state != "idle"
                    current_count = sess.visual_index
                    prev_sig = sess.last_saved_sig
                    last_saved_t = sess.last_saved_monotonic
                if current_count >= self.settings.visual_max_frames_per_session:
                    return {
                        "saved": False,
                        "skipped": True,
                        "reason": f"Reached max frames limit ({self.settings.visual_max_frames_per_session})",
                    }
                ts_ms = (
                    sess.active_elapsed_ms()
                    if elapsed_ms is None and is_active
                    else max(0, int(elapsed_ms or 0))
                )
            else:
                current_count = len(self.cache.list_session_frames(session_id))
                if current_count >= self.settings.visual_max_frames_per_session:
                    return {
                        "saved": False,
                        "skipped": True,
                        "reason": f"Reached max frames limit ({self.settings.visual_max_frames_per_session})",
                    }
                prev_sig = None
                last_saved_t = 0.0
                ts_ms = max(0, int(elapsed_ms or 0))

            sig = compute_signature(image_bytes)
            diff_score = 1.0
            if trigger != "manual":
                now_mono = time.monotonic()
                if (
                    prev_sig is not None
                    and trigger == "change"
                    and (now_mono - last_saved_t) < self.settings.visual_min_save_gap_sec
                ):
                    return {"saved": False, "skipped": True, "reason": "cooldown"}

                mode_arg: Literal["change", "interval"] = (
                    "interval" if trigger == "interval" else "change"
                )
                changed, diff_score = is_significant_change(
                    prev_sig,
                    sig,
                    change_threshold=self.settings.visual_change_threshold,
                    max_dup_distance=self.settings.visual_dhash_dup_distance,
                    mode=mode_arg,
                )
                if not changed:
                    return {
                        "saved": False,
                        "skipped": True,
                        "reason": "unchanged",
                        "diff_score": diff_score,
                    }

            if sess is not None:
                with sess._lock:
                    if sess.state == "idle":
                        return {"saved": False, "skipped": True, "reason": "session_ended"}
                    sess.visual_index += 1
                    frame_idx = sess.visual_index
            else:
                frame_idx = len(self.cache.list_session_frames(session_id)) + 1

            record, saved_sig = self.cache.save_session_frame(
                session_id,
                image_bytes,
                index=frame_idx,
                timestamp_ms=ts_ms,
                capture_mode=capture_mode,
                trigger=trigger,
                target_label=target_label,
                diff_score=diff_score,
                signature=sig,
            )

            if sess is not None:
                with sess._lock:
                    sess.last_saved_sig = saved_sig
                    sess.last_saved_monotonic = time.monotonic()

            payload = {
                **record.to_dict(),
                "elapsed_clock": format_ms_clock(record.timestamp_ms),
                "url": f"/api/sessions/{session_id}/frames/{record.filename}",
            }
            self._broadcast_session(
                session_id,
                {
                    "type": "frame",
                    "session_id": session_id,
                    "frame": payload,
                },
            )
            return {"saved": True, "skipped": False, "frame": payload}

    @staticmethod
    def _sanitize_target(raw: dict[str, Any]) -> dict[str, Any]:
        ttype = "window" if raw.get("target_type") == "window" else "display"
        try:
            tid = int(raw.get("target_id", 0))
        except (TypeError, ValueError):
            tid = 0
        label = str(raw.get("label") or ("Primary Display" if ttype == "display" else f"Window {tid}"))
        return {"target_type": ttype, "target_id": tid, "label": label}

    def ingest_client_pcm16(self, raw_bytes: bytes, ws: WebSocket) -> None:
        with self._lock:
            sess: LiveSession | None = None
            for candidate in self._sessions.values():
                if candidate.capture_mode == "client" and candidate.owner_ws is ws:
                    sess = candidate
                    break
        if sess is None:
            return
        usable = len(raw_bytes) - (len(raw_bytes) % 2)
        if usable <= 0:
            return
        pcm16 = np.frombuffer(raw_bytes[:usable], dtype="<i2")
        samples = pcm16.astype(np.float32) / 32768.0
        sess.ingest_float32(samples)

    def _new_chunker(self, overrides: dict[str, Any] | None = None) -> SilenceChunker:
        cfg = overrides or {}
        return SilenceChunker(
            sample_rate=self.settings.sample_rate,
            energy_threshold=float(cfg.get("energy_threshold", self.settings.energy_threshold)),
            silence_gap_sec=float(cfg.get("silence_gap_sec", self.settings.silence_gap_sec)),
            min_speech_sec=float(cfg.get("min_speech_sec", self.settings.min_speech_sec)),
            max_chunk_sec=float(cfg.get("max_chunk_sec", self.settings.max_chunk_sec)),
            pre_roll_sec=self.settings.pre_roll_sec,
        )

    def _warmup_model(self) -> None:
        try:
            self.engine.ensure_loaded()
            self._broadcast_all({"type": "model", **self.engine.status()})
        except Exception as exc:
            self._broadcast_all({"type": "error", "message": f"Model load failed: {exc}"})

    def _broadcast_state(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._async_broadcast_state(), loop)

    async def _async_broadcast_state(self) -> None:
        with self._lock:
            targets = list(self._clients)
        for ws in targets:
            try:
                await ws.send_json({"type": "state", **self.status_dict_for_ws(ws)})
            except Exception:
                with self._lock:
                    self._clients.discard(ws)
                    self._ws_session.pop(ws, None)

    def _broadcast_session(self, session_id: str, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._async_broadcast_session(session_id, payload), loop)

    async def _async_broadcast_session(self, session_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            targets = [
                ws
                for ws in self._clients
                if self._ws_session.get(ws) == session_id
            ]
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                with self._lock:
                    self._clients.discard(ws)
                    self._ws_session.pop(ws, None)

    def _broadcast_all(self, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._async_broadcast_all(payload), loop)

    async def _async_broadcast_all(self, payload: dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._clients)
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                with self._lock:
                    self._clients.discard(ws)
                    self._ws_session.pop(ws, None)


def create_app(
    settings: Settings | None = None,
    *,
    engine: WhisperEngine | None = None,
    llm_client: OpenAICompatClient | None = None,
    preload: bool = False,
) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg = settings or get_settings()
    cfg.ensure_cache_dirs()

    cache = CacheManager(cfg)
    whisper_engine = engine or WhisperEngine(cfg)
    coordinator = LiveCoordinator(cfg, cache, whisper_engine)
    srt_manager = SrtJobManager(cfg, whisper_engine)
    resolved_llm_client = llm_client or OpenAICompatClient(cfg)

    def _unload_whisper_if_idle() -> None:
        if not coordinator.active_session_ids and whisper_engine.status().get("loaded"):
            whisper_engine.unload()

    llm_manager = LlmJobManager(
        cfg,
        cache,
        srt_manager,
        client=resolved_llm_client,
        on_before_heavy_llm=_unload_whisper_if_idle,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        coordinator.set_loop(asyncio.get_running_loop())
        if preload:
            threading.Thread(target=whisper_engine.ensure_loaded, daemon=True).start()
        yield
        coordinator.stop_all_sessions()

    app = FastAPI(title="local-transcribe", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=(
            r"^("
            r"https?://(localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+)(:\d+)?"
            r"|tauri://localhost"
            r"|https?://tauri\.localhost"
            r")$"
        ),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = cfg
    app.state.cache = cache
    app.state.engine = whisper_engine
    app.state.coordinator = coordinator
    app.state.srt_manager = srt_manager
    app.state.llm_manager = llm_manager

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            return PlainTextResponse("UI static assets missing.", status_code=404)
        return FileResponse(index_file)

    @app.get("/api/config")
    async def get_client_config():
        cur: Settings = app.state.settings
        return cur.to_client_config()

    def _client_id(request: Request) -> str | None:
        return sanitize_client_id(
            request.headers.get("X-Client-Id") or request.query_params.get("client_id")
        )

    def _require_session_owner(session_id: str, client_id: str | None) -> None:
        try:
            cache.verify_session_owner(session_id, client_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")

    def _require_srt_job(job_id: str, client_id: str | None) -> Any:
        job = srt_manager.get_job(job_id, client_id=client_id)
        if job is None:
            raise HTTPException(status_code=404, detail="SRT job not found")
        return job

    def _require_llm_job(llm_job_id: str, client_id: str | None) -> Any:
        job = llm_manager.get_job(llm_job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="LLM job not found")
        if client_id is not None:
            if job.kind == "notes":
                _require_session_owner(job.target_id, client_id)
            elif job.kind == "translate":
                if srt_manager.get_job(job.target_id, client_id=client_id) is None:
                    raise HTTPException(status_code=404, detail="LLM job not found")
        return job

    def _format_frame(prefix: str, frame: Any) -> dict[str, Any]:
        return {
            **frame.to_dict(),
            "elapsed_clock": format_ms_clock(frame.timestamp_ms),
            "url": f"{prefix}/{frame.filename}",
        }

    @app.get("/api/status")
    async def get_status(request: Request):
        cur: Settings = app.state.settings
        cid = _client_id(request)
        lan_ip = detect_lan_ip()
        scheme = "https" if cur.https else "http"
        lan_url = f"{scheme}://{lan_ip}:{cur.port}" if lan_ip else None
        return {
            "host": socket.gethostname(),
            "platform": sys.platform,
            "ffmpeg_available": shutil.which(cur.ffmpeg_bin) is not None,
            "sc_helper": sc_helper_status(cur),
            "sc_screen_helper": sc_screen_helper_status(cur),
            "model": whisper_engine.status(),
            "live": coordinator.status_dict(client_id=cid),
            "cache": cache.get_cache_stats(client_id=cid),
            "network": {
                "bind_host": cur.host,
                "port": cur.port,
                "https": cur.https,
                "allow_lan": cur.host == "0.0.0.0",
                "lan_ip": lan_ip,
                "lan_url": lan_url,
            },
        }

    @app.get("/api/devices")
    async def get_devices():
        return {
            "input_devices": list_input_devices(),
            "sc_helper": sc_helper_status(cfg),
        }

    @app.get("/api/visual/targets")
    async def get_visual_targets():
        res = await asyncio.to_thread(list_capture_targets, cfg)
        return {
            **res,
            "sc_screen_helper": sc_screen_helper_status(cfg),
        }

    @app.post("/api/live/visual/grab")
    async def grab_live_visual_frame(request: Request, session_id: str | None = Query(default=None)):
        cid = _client_id(request)
        if session_id:
            _require_session_owner(session_id, cid)
        try:
            return await asyncio.to_thread(
                coordinator.grab_server_frame, session_id=session_id, trigger="manual"
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/model/preload")
    async def preload_model():
        await asyncio.to_thread(whisper_engine.ensure_loaded)
        return whisper_engine.status()

    @app.post("/api/model/select")
    async def select_model(req: SelectModelRequest):
        if coordinator.active_session_ids or srt_manager.active_job_id:
            raise HTTPException(
                status_code=409,
                detail="Stop active live sessions and wait for running SRT jobs before switching Whisper models.",
            )
        try:
            if hasattr(whisper_engine, "set_model"):
                status = await asyncio.to_thread(whisper_engine.set_model, req.model_id)
                chosen_id = str(status.get("model_id") or req.model_id).strip()
                if chosen_id:
                    next_cfg = replace(app.state.settings, model_id=chosen_id)
                    app.state.settings = next_cfg
                    coordinator.settings = next_cfg
                    srt_manager.settings = next_cfg
                    save_runtime_model_override(next_cfg.cache_dir, chosen_id)
                return status
            raise HTTPException(status_code=400, detail="Dynamic model switching not supported by engine.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/model/unload")
    async def unload_model():
        if coordinator.active_session_ids or srt_manager.active_job_id:
            raise HTTPException(
                status_code=409,
                detail="Stop all active recordings and wait for running SRT jobs before unloading the model.",
            )
        await asyncio.to_thread(whisper_engine.unload)
        return whisper_engine.status()

    @app.get("/api/sessions")
    async def list_sessions(request: Request):
        return {"sessions": cache.list_sessions(client_id=_client_id(request))}

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str, request: Request):
        _require_session_owner(session_id, _client_id(request))
        try:
            data = cache.get_session(session_id)
            frames = cache.list_session_frames(session_id)
            data["frames"] = [
                _format_frame(f"/api/sessions/{session_id}/frames", f)
                for f in frames
            ]
            return data
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")

    @app.patch("/api/sessions/{session_id}")
    async def rename_session(session_id: str, req: RenameSessionRequest, request: Request):
        cid = _client_id(request)
        try:
            updated = await asyncio.to_thread(
                coordinator.rename_session, session_id, req.name, client_id=cid
            )
            return {"meta": updated}
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")

    @app.get("/api/sessions/{session_id}/frames")
    async def list_session_frames(session_id: str, request: Request):
        _require_session_owner(session_id, _client_id(request))
        try:
            frames = cache.list_session_frames(session_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")
        return {
            "frames": [
                _format_frame(f"/api/sessions/{session_id}/frames", f)
                for f in frames
            ]
        }

    @app.post("/api/sessions/{session_id}/frames")
    async def upload_session_frame(
        session_id: str,
        request: Request,
        file: UploadFile = File(...),
        trigger: FrameTrigger = Form(default="manual"),
        target_label: str = Form(default="Browser Screen"),
        elapsed_ms: int | None = Form(default=None),
    ):
        cid = _client_id(request)
        _require_session_owner(session_id, cid)
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty frame upload")
        if len(raw_bytes) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Frame upload too large")
        try:
            return await asyncio.to_thread(
                coordinator.ingest_frame_bytes,
                session_id,
                raw_bytes,
                trigger=trigger,
                capture_mode="client",
                target_label=target_label,
                elapsed_ms=elapsed_ms,
                client_id=cid,
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/sessions/{session_id}/frames/{filename}")
    async def get_session_frame_image(session_id: str, filename: str, request: Request):
        _require_session_owner(session_id, _client_id(request))
        try:
            path = cache.get_session_frame_path(session_id, filename)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Frame not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.delete("/api/sessions/{session_id}/frames/{filename}")
    async def delete_session_frame(session_id: str, filename: str, request: Request):
        _require_session_owner(session_id, _client_id(request))
        try:
            removed = cache.delete_session_frame(session_id, filename)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")
        if not removed:
            raise HTTPException(status_code=404, detail="Frame not found")
        return {"deleted": True, "filename": Path(filename).name}

    @app.post("/api/sessions/{session_id}/frames/dedupe")
    async def dedupe_session_frames(session_id: str, request: Request):
        _require_session_owner(session_id, _client_id(request))
        try:
            res = await asyncio.to_thread(cache.dedupe_session_frames, session_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")
        frames = cache.list_session_frames(session_id)
        res["frames"] = [
            _format_frame(f"/api/sessions/{session_id}/frames", f)
            for f in frames
        ]
        return res

    @app.get("/api/sessions/{session_id}/export")
    async def export_session(
        session_id: str,
        request: Request,
        fmt: Literal["txt", "md", "srt"] = Query(default="txt"),
        timestamps: bool = Query(default=cfg.include_timestamps_default),
    ):
        _require_session_owner(session_id, _client_id(request))
        try:
            if fmt == "md" and cache.list_session_frames(session_id):
                zip_bytes = await asyncio.to_thread(
                    cache.export_session_zip,
                    session_id,
                    include_timestamps=timestamps,
                )
                zip_name = cache.session_export_filename(
                    session_id, kind="transcript", ext="zip"
                )
                return Response(
                    content=zip_bytes,
                    media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{zip_name}"'},
                )

            content = cache.export_session(
                session_id, fmt=fmt, include_timestamps=timestamps
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")

        filename = cache.session_export_filename(
            session_id, kind="transcript", ext=fmt
        )
        return PlainTextResponse(
            content,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/cache")
    async def get_cache(request: Request):
        return cache.get_cache_stats(client_id=_client_id(request))

    @app.post("/api/cache/clear")
    async def clear_cache(req: ClearCacheRequest, request: Request):
        res = cache.clear_cache(
            req.scope,
            client_id=_client_id(request),
            exclude_session_ids=coordinator.active_session_ids,
            exclude_job_id=srt_manager.active_job_id,
        )
        removed_ids = res.get("removed_job_ids") or []
        if removed_ids:
            srt_manager.purge_jobs(removed_ids)
        return res

    @app.post("/api/srt/upload")
    async def upload_for_srt(
        request: Request,
        file: UploadFile = File(...),
        extract_frames: bool | None = Form(default=None),
        language: str | None = Form(default=None),
    ):
        cid = _client_id(request)
        safe_name = Path(file.filename or "upload.mp4").name
        dest_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}_{safe_name}"
        dest_path = cfg.uploads_dir / dest_name
        cfg.uploads_dir.mkdir(parents=True, exist_ok=True)

        max_bytes = cfg.max_upload_mb * 1024 * 1024
        written = 0
        try:
            with dest_path.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds {cfg.max_upload_mb} MB limit.",
                        )
                    out.write(chunk)
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise

        job = srt_manager.start_job(
            dest_path,
            source_name=safe_name,
            extract_frames=extract_frames,
            language=language,
            client_id=cid,
        )
        return job.to_dict()

    @app.post("/api/srt/local")
    async def local_path_for_srt(req: LocalSrtRequest, request: Request):
        cid = _client_id(request)
        media_path = Path(req.path.strip()).expanduser()
        if not media_path.is_file():
            raise HTTPException(status_code=404, detail=f"File not found on server: {media_path}")
        job = srt_manager.start_job(
            media_path,
            source_name=media_path.name,
            extract_frames=req.extract_frames,
            language=req.language,
            client_id=cid,
        )
        return job.to_dict()

    @app.get("/api/srt/uploads")
    async def list_srt_uploads(request: Request):
        return {"uploads": srt_manager.list_uploads(client_id=_client_id(request))}

    @app.post("/api/srt/uploads/{upload_id}/transcribe")
    async def transcribe_existing_upload(
        upload_id: str,
        request: Request,
        req: RetranscribeRequest | None = None,
    ):
        cid = _client_id(request)
        media_path = srt_manager.resolve_upload_path(upload_id, client_id=cid)
        if media_path is None:
            raise HTTPException(status_code=404, detail="Uploaded media file not found on server.")
        body = req or RetranscribeRequest()
        job = srt_manager.start_job(
            media_path,
            source_name=display_upload_name(media_path.name),
            extract_frames=body.extract_frames,
            language=body.language,
            client_id=cid,
        )
        return job.to_dict()

    @app.post("/api/srt/jobs/{job_id}/retranscribe")
    async def retranscribe_srt_job(
        job_id: str,
        request: Request,
        req: RetranscribeRequest | None = None,
    ):
        cid = _client_id(request)
        existing = _require_srt_job(job_id, cid)
        if not existing.source_media_path:
            raise HTTPException(
                status_code=404,
                detail="Original media file path is not recorded for this job.",
            )
        media_path = Path(existing.source_media_path)
        if not media_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Original media file is no longer available on server.",
            )
        body = req or RetranscribeRequest()
        job = srt_manager.start_job(
            media_path,
            source_name=existing.source_name,
            extract_frames=(
                existing.extract_frames if body.extract_frames is None else body.extract_frames
            ),
            language=body.language,
            client_id=cid,
        )
        return job.to_dict()

    @app.get("/api/srt/jobs/{job_id}/frames")
    async def get_srt_job_frames(job_id: str, request: Request):
        _require_srt_job(job_id, _client_id(request))
        frames = srt_manager.list_job_frames(job_id)
        return {
            "frames": [
                _format_frame(f"/api/srt/jobs/{job_id}/frames", f)
                for f in frames
            ]
        }

    @app.get("/api/srt/jobs/{job_id}/frames/{filename}")
    async def get_srt_job_frame_image(job_id: str, filename: str, request: Request):
        _require_srt_job(job_id, _client_id(request))
        try:
            path = srt_manager.get_job_frame_path(job_id, filename)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Job frame not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/srt/jobs/{job_id}")
    async def get_srt_job(job_id: str, request: Request):
        return _require_srt_job(job_id, _client_id(request)).to_dict()

    @app.get("/api/srt/jobs/{job_id}/download")
    async def download_srt_job(job_id: str, request: Request):
        job = _require_srt_job(job_id, _client_id(request))
        if job.srt_path is None or not job.srt_path.is_file():
            raise HTTPException(status_code=404, detail="SRT output not ready")
        stem = Path(job.source_name).stem or "subtitles"
        return FileResponse(
            job.srt_path,
            media_type="application/x-subrip",
            filename=f"{stem}.srt",
        )

    # --- Phase 2 LLM: Status, Session Notes & SRT Translation ---

    def _enrich_trace_urls(trace_payload: dict[str, Any]) -> dict[str, Any]:
        kind = trace_payload.get("kind")
        target_id = str(trace_payload.get("target_id") or "")
        if kind == "notes" and target_id:
            prefix = f"/api/sessions/{target_id}/frames"
        elif kind == "translate" and target_id:
            prefix = f"/api/srt/jobs/{target_id}/frames"
        else:
            prefix = ""
        if not prefix:
            return trace_payload
        out = dict(trace_payload)
        enriched_steps: list[dict[str, Any]] = []
        for step in trace_payload.get("steps") or []:
            s = dict(step)
            frames_out = []
            for f in s.get("attached_frames") or []:
                f_copy = dict(f)
                fname = f_copy.get("filename")
                if fname and not f_copy.get("url"):
                    f_copy["url"] = f"{prefix}/{fname}"
                frames_out.append(f_copy)
            s["attached_frames"] = frames_out
            if isinstance(s.get("messages"), list):
                msgs_out = []
                for m in s["messages"]:
                    m_copy = dict(m)
                    content = m_copy.get("content")
                    if isinstance(content, list):
                        parts_out = []
                        for p in content:
                            if isinstance(p, dict) and p.get("type") == "image_ref":
                                p_copy = dict(p)
                                fname = p_copy.get("filename")
                                if fname and not p_copy.get("url"):
                                    p_copy["url"] = f"{prefix}/{fname}"
                                parts_out.append(p_copy)
                            else:
                                parts_out.append(p)
                        m_copy["content"] = parts_out
                    msgs_out.append(m_copy)
                s["messages"] = msgs_out
            enriched_steps.append(s)
        out["steps"] = enriched_steps
        return out

    @app.get("/api/llm/status")
    async def get_llm_status():
        cur: Settings = app.state.settings
        health = await asyncio.to_thread(resolved_llm_client.check_health)
        server_props = (
            await asyncio.to_thread(resolved_llm_client.get_server_props)
            if health.get("reachable")
            else None
        )
        active_profile = resolve_profile(cur.llm_profile, cur.cache_dir)
        all_profiles = list_profiles(cur.cache_dir)
        return {
            **health,
            "profile": active_profile.to_dict(),
            "profiles": [p.to_dict() for p in all_profiles],
            "server_props": server_props,
            "vision_base_url": cur.llm_vision_base_url,
            "vision_model": cur.llm_vision_model,
            "has_api_key": bool(cur.llm_api_key.strip()),
            "context_tokens": active_profile.context_tokens,
            "reserved_output_tokens": active_profile.max_output_tokens,
            "enable_vision": cur.llm_enable_vision and active_profile.supports_vision,
            "notes_reasoning_effort": cur.llm_notes_reasoning_effort,
            "translate_reasoning_effort": cur.llm_translate_reasoning_effort,
            "presets": [
                {"id": pid, "label": info["label"], "instruction": info["instruction"]}
                for pid, info in NOTE_PRESETS.items()
            ],
        }

    @app.get("/api/llm/config")
    async def get_llm_config():
        cur: Settings = app.state.settings
        active_profile = resolve_profile(cur.llm_profile, cur.cache_dir)
        all_profiles = list_profiles(cur.cache_dir)
        return {
            "base_url": cur.llm_base_url,
            "model": cur.llm_model,
            "profile": active_profile.id,
            "profiles": [p.to_dict() for p in all_profiles],
            "vision_base_url": cur.llm_vision_base_url,
            "vision_model": cur.llm_vision_model,
            "has_api_key": bool(cur.llm_api_key.strip()),
        }

    @app.post("/api/llm/config")
    async def update_llm_config(req: LlmConfigUpdateRequest):
        if llm_manager.has_active_job():
            raise HTTPException(
                status_code=409,
                detail="Wait for the active LLM job to finish or cancel it before changing LLM settings.",
            )
        base_url = normalize_llm_base_url(req.base_url)
        if not base_url:
            raise HTTPException(status_code=400, detail="LLM Base URL is required.")

        vision_base_url = normalize_llm_base_url(req.vision_base_url)
        cur: Settings = app.state.settings
        next_model = req.model.strip() or "local-model"
        next_profile_id = (
            resolve_profile(req.profile, cur.cache_dir).id
            if req.profile is not None and req.profile.strip()
            else cur.llm_profile
        )
        next_vision_model = req.vision_model.strip()
        if req.clear_api_key:
            next_api_key = ""
        elif req.api_key is not None and req.api_key.strip() != "":
            next_api_key = req.api_key.strip()
        elif req.api_key is not None and req.api_key == "":
            # Empty string without clear_api_key keeps existing key unless clear_api_key is set
            next_api_key = cur.llm_api_key
        else:
            next_api_key = cur.llm_api_key

        next_cfg = replace(
            cur,
            llm_base_url=base_url,
            llm_model=next_model,
            llm_profile=next_profile_id,
            llm_vision_base_url=vision_base_url,
            llm_vision_model=next_vision_model,
            llm_api_key=next_api_key,
        )
        app.state.settings = next_cfg
        coordinator.settings = next_cfg
        srt_manager.settings = next_cfg
        llm_manager.update_settings(next_cfg)

        save_runtime_llm_overrides(
            next_cfg.cache_dir,
            {
                "llm_base_url": next_cfg.llm_base_url,
                "llm_model": next_cfg.llm_model,
                "llm_profile": next_cfg.llm_profile,
                "llm_vision_base_url": next_cfg.llm_vision_base_url,
                "llm_vision_model": next_cfg.llm_vision_model,
                "llm_api_key": next_cfg.llm_api_key,
            },
        )

        health = await asyncio.to_thread(resolved_llm_client.check_health)
        server_props = (
            await asyncio.to_thread(resolved_llm_client.get_server_props)
            if health.get("reachable")
            else None
        )
        active_profile = resolve_profile(next_cfg.llm_profile, next_cfg.cache_dir)
        all_profiles = list_profiles(next_cfg.cache_dir)
        return {
            "config": {
                "base_url": next_cfg.llm_base_url,
                "model": next_cfg.llm_model,
                "profile": active_profile.id,
                "profiles": [p.to_dict() for p in all_profiles],
                "vision_base_url": next_cfg.llm_vision_base_url,
                "vision_model": next_cfg.llm_vision_model,
                "has_api_key": bool(next_cfg.llm_api_key.strip()),
            },
            "health": {
                **health,
                "profile": active_profile.to_dict(),
                "server_props": server_props,
            },
        }

    @app.post("/api/server/lan-config")
    async def update_server_lan_config(req: LanConfigUpdateRequest):
        cur: Settings = app.state.settings
        target_host = "0.0.0.0" if req.allow_lan else "127.0.0.1"
        update_env_host_setting(cur.project_root, target_host)
        lan_ip = detect_lan_ip()
        scheme = "https" if cur.https else "http"
        return {
            "bind_host": cur.host,
            "configured_host": target_host,
            "allow_lan": req.allow_lan,
            "restart_required": cur.host != target_host,
            "lan_ip": lan_ip,
            "lan_url": f"{scheme}://{lan_ip}:{cur.port}" if lan_ip else None,
        }

    @app.get("/api/llm/jobs/{llm_job_id}")
    async def get_llm_job(llm_job_id: str, request: Request):
        job = _require_llm_job(llm_job_id, _client_id(request))
        return job.to_dict()

    @app.get("/api/llm/jobs/{llm_job_id}/trace")
    async def get_llm_job_trace(llm_job_id: str, request: Request):
        _require_llm_job(llm_job_id, _client_id(request))
        trace = llm_manager.get_job_trace(llm_job_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="Trace not found for LLM job")
        return _enrich_trace_urls(trace)

    @app.post("/api/llm/jobs/{llm_job_id}/cancel")
    async def cancel_llm_job(llm_job_id: str, request: Request):
        _require_llm_job(llm_job_id, _client_id(request))
        job = llm_manager.cancel_job(llm_job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="LLM job not found")
        return job.to_dict()

    @app.post("/api/sessions/{session_id}/notes")
    async def start_session_notes(session_id: str, req: NotesGenerateRequest, request: Request):
        _require_session_owner(session_id, _client_id(request))
        try:
            job = llm_manager.start_notes_job(
                session_id,
                preset=req.preset,
                custom_instruction=req.custom_instruction,
                include_visuals=req.include_visuals,
                embed_images=req.embed_images,
                consolidate=req.consolidate,
                reasoning_effort=req.reasoning_effort,
                cooldown_every_n=req.cooldown_every_n,
                cooldown_sec=req.cooldown_sec,
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return job.to_dict()

    @app.get("/api/sessions/{session_id}/notes")
    async def list_session_notes(session_id: str, request: Request):
        _require_session_owner(session_id, _client_id(request))
        try:
            return {"notes": cache.list_session_notes(session_id)}
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")

    @app.get("/api/sessions/{session_id}/notes/{note_id}/trace")
    async def get_session_note_trace(session_id: str, note_id: str, request: Request):
        _require_session_owner(session_id, _client_id(request))
        try:
            trace = cache.get_session_note_trace(session_id, note_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Trace not found for note")
        return _enrich_trace_urls(trace)

    @app.get("/api/sessions/{session_id}/notes/{note_id}/export")
    async def export_session_note(
        session_id: str,
        note_id: str,
        request: Request,
        fmt: Literal["auto", "md", "zip", "html"] = Query(default="auto"),
    ):
        _require_session_owner(session_id, _client_id(request))
        try:
            if fmt == "html":
                html_doc = await asyncio.to_thread(
                    cache.export_session_note_html, session_id, note_id
                )
                html_name = cache.session_export_filename(
                    session_id, kind="notes", ext="html"
                )
                return Response(
                    content=html_doc,
                    media_type="text/html; charset=utf-8",
                    headers={
                        "Content-Disposition": f'attachment; filename="{html_name}"'
                    },
                )
            note = cache.get_session_note(session_id, note_id)
            if fmt == "zip" or (fmt == "auto" and note.get("referenced_frames")):
                zip_bytes = await asyncio.to_thread(
                    cache.export_session_note_zip, session_id, note_id
                )
                zip_name = cache.session_export_filename(
                    session_id, kind="notes", ext="zip"
                )
                return Response(
                    content=zip_bytes,
                    media_type="application/zip",
                    headers={
                        "Content-Disposition": f'attachment; filename="{zip_name}"'
                    },
                )
            md_name = cache.session_export_filename(
                session_id, kind="notes", ext="md"
            )
            return PlainTextResponse(
                str(note.get("markdown", "")),
                headers={
                    "Content-Disposition": f'attachment; filename="{md_name}"'
                },
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Note not found")

    @app.get("/api/srt/jobs")
    async def list_srt_jobs(request: Request):
        return {"jobs": srt_manager.list_jobs(client_id=_client_id(request))}

    @app.post("/api/srt/jobs/{job_id}/translate")
    async def start_srt_translation(job_id: str, req: SrtTranslateRequest, request: Request):
        _require_srt_job(job_id, _client_id(request))
        try:
            job = llm_manager.start_translate_job(
                job_id,
                target_language=req.target_language,
                include_visuals=req.include_visuals,
                bilingual=req.bilingual,
                glossary=req.glossary,
                background_context=req.background_context,
                strategy=req.strategy,
                batch_size=req.batch_size,
                reasoning_effort=req.reasoning_effort,
                cooldown_every_n=req.cooldown_every_n,
                cooldown_sec=req.cooldown_sec,
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Completed SRT job not found")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return job.to_dict()

    @app.get("/api/srt/jobs/{job_id}/translations")
    async def list_srt_translations(job_id: str, request: Request):
        _require_srt_job(job_id, _client_id(request))
        return {"translations": cache.list_srt_translations(job_id)}

    @app.get("/api/srt/jobs/{job_id}/translations/{trans_id}/trace")
    async def get_srt_translation_trace(job_id: str, trans_id: str, request: Request):
        _require_srt_job(job_id, _client_id(request))
        try:
            trace = cache.get_srt_translation_trace(job_id, trans_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Trace not found for translation")
        return _enrich_trace_urls(trace)

    @app.get("/api/srt/jobs/{job_id}/translations/{trans_id}/download")
    async def download_srt_translation(job_id: str, trans_id: str, request: Request):
        job = _require_srt_job(job_id, _client_id(request))
        try:
            path, meta = cache.get_srt_translation_path(job_id, trans_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Translation not found")
        stem = Path(job.source_name).stem if job else job_id
        raw_slug = "".join(
            ch.lower() if ch.isalnum() else "_"
            for ch in str(meta.get("target_language", "translated"))
        )
        lang_slug = "_".join(part for part in raw_slug.split("_") if part) or "translated"
        return FileResponse(
            path,
            media_type="application/x-subrip",
            filename=f"{stem}.{lang_slug}.srt",
        )

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await coordinator.register_client(ws)
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    coordinator.ingest_client_pcm16(msg["bytes"], ws)
                    continue
                raw_text = msg.get("text")
                if not raw_text:
                    continue
                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "message": "Invalid JSON message"})
                    continue

                action = data.get("action")
                try:
                    if action == "start":
                        mode = data.get("mode", "client")
                        source = data.get("source", "mic")
                        if mode not in ("client", "server"):
                            raise ValueError("Invalid capture mode")
                        if source not in ("mic", "system", "both"):
                            raise ValueError("Invalid audio source")
                        device_id = data.get("device_id")
                        if device_id is not None and device_id != "":
                            device_id = int(device_id)
                        else:
                            device_id = None
                        audio_app = data.get("audio_app")
                        if not isinstance(audio_app, dict):
                            audio_app = None
                        await asyncio.to_thread(
                            coordinator.start_session,
                            mode=mode,
                            source=source,
                            device_id=device_id,
                            audio_app=audio_app,
                            vad_config=data.get("vad"),
                            visual_config=data.get("visual"),
                            client_label=data.get("client_label"),
                            session_name=data.get("name"),
                            client_id=data.get("client_id"),
                            ephemeral=bool(data.get("ephemeral", False)),
                            owner_ws=ws,
                        )
                    elif action == "subscribe":
                        new_state = coordinator.subscribe_client(
                            ws, session_id=data.get("session_id")
                        )
                        await ws.send_json({"type": "state", **new_state})
                    elif action == "pause":
                        await asyncio.to_thread(
                            coordinator.pause_session,
                            session_id=data.get("session_id"),
                            ws=ws,
                        )
                    elif action == "resume":
                        await asyncio.to_thread(
                            coordinator.resume_session,
                            session_id=data.get("session_id"),
                            ws=ws,
                        )
                    elif action == "stop":
                        await asyncio.to_thread(
                            coordinator.stop_session,
                            session_id=data.get("session_id"),
                            ws=ws,
                        )
                    elif action == "update_config":
                        coordinator.update_vad(
                            data.get("vad") or {},
                            session_id=data.get("session_id"),
                            ws=ws,
                        )
                    elif action == "update_source":
                        source = data.get("source")
                        if source not in ("mic", "system", "both"):
                            raise ValueError("Invalid audio source")
                        await asyncio.to_thread(
                            coordinator.update_source,
                            source,
                            session_id=data.get("session_id"),
                            ws=ws,
                        )
                    elif action == "visual_config":
                        await asyncio.to_thread(
                            coordinator.update_visual,
                            data.get("visual") or {},
                            session_id=data.get("session_id"),
                            ws=ws,
                        )
                    elif action == "visual_grab":
                        await asyncio.to_thread(
                            coordinator.grab_server_frame,
                            session_id=data.get("session_id"),
                            ws=ws,
                            trigger="manual",
                        )
                    elif action == "ping":
                        await ws.send_json({"type": "pong"})
                except Exception as exc:
                    await ws.send_json({"type": "error", "message": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            await coordinator.unregister_client(ws)

    return app
