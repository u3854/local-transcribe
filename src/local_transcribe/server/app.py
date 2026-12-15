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
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from local_transcribe.audio.chunker import AudioChunk, SilenceChunker
from local_transcribe.audio.server_capture import (
    ServerAudioCapture,
    list_input_devices,
    sc_helper_status,
)
from local_transcribe.config import Settings, get_settings
from local_transcribe.storage.cache import (
    CacheManager,
    ClearScope,
    TranscriptSegment,
    format_ms_clock,
)
from local_transcribe.stt.srt import SrtJobManager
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


class LocalSrtRequest(BaseModel):
    path: str
    extract_frames: bool | None = None


class VisualTarget(BaseModel):
    target_type: Literal["window", "display"] = "display"
    target_id: int = 0
    label: str = "Primary Display"


class LiveCoordinator:
    """Coordinates one active live transcription session across WebSocket clients."""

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

        self.state: Literal["idle", "recording", "paused"] = "idle"
        self.capture_mode: Literal["client", "server"] | None = None
        self.source_type: Literal["mic", "system", "both"] | None = None
        self.client_label: str | None = None
        self.active_session: dict[str, Any] | None = None
        self._owner_ws: WebSocket | None = None
        self._segment_index = 0

        self._chunker = self._new_chunker()
        self._server_capture: ServerAudioCapture | None = None
        self._chunk_queue: queue.Queue[AudioChunk | None] | None = None
        self._worker_thread: threading.Thread | None = None
        self._meter_stop = threading.Event()
        self._meter_thread: threading.Thread | None = None

        # Visual cues state
        self.visual_recording: bool = False
        self.visual_mode: Literal["change", "interval"] = settings.visual_mode_default
        self.visual_target: dict[str, Any] = {
            "target_type": "display",
            "target_id": 0,
            "label": "Primary Display",
        }
        self._visual_index: int = 0
        self._last_saved_sig: FrameSignature | None = None
        self._last_saved_monotonic: float = 0.0
        self._session_started_monotonic: float = 0.0
        self._visual_stop = threading.Event()
        self._visual_thread: threading.Thread | None = None
        self._visual_grab_lock = threading.Lock()

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def active_session_id(self) -> str | None:
        if self.state == "idle" or not self.active_session:
            return None
        return self.active_session["session_id"]

    def status_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "capture_mode": self.capture_mode,
            "source_type": self.source_type,
            "client_label": self.client_label,
            "session": self.active_session,
            "vad": {
                "energy_threshold": self._chunker.energy_threshold,
                "silence_gap_sec": self._chunker.silence_gap_sec,
                "min_speech_sec": self._chunker.min_speech_sec,
                "max_chunk_sec": self._chunker.max_chunk_sec,
            },
            "visual": {
                "recording": self.visual_recording,
                "mode": self.visual_mode,
                "target": self.visual_target,
                "frame_count": self._visual_index,
            },
        }

    async def register_client(self, ws: WebSocket) -> None:
        await ws.accept()
        with self._lock:
            self._clients.add(ws)
        await ws.send_json({"type": "state", **self.status_dict()})

    async def unregister_client(self, ws: WebSocket) -> None:
        should_stop = False
        with self._lock:
            self._clients.discard(ws)
            if self._owner_ws is ws and self.capture_mode == "client" and self.state != "idle":
                should_stop = True
        if should_stop:
            await asyncio.to_thread(self.stop_session)

    def start_session(
        self,
        *,
        mode: Literal["client", "server"],
        source: Literal["mic", "system", "both"],
        device_id: int | None = None,
        vad_config: dict[str, Any] | None = None,
        visual_config: dict[str, Any] | None = None,
        client_label: str | None = None,
        owner_ws: WebSocket | None = None,
    ) -> None:
        with self._lock:
            if self.state != "idle":
                raise RuntimeError("A transcription session is already active. Stop it first.")

            self._chunker = self._new_chunker(vad_config)
            self._segment_index = 0
            self._visual_index = 0
            self._last_saved_sig = None
            self._last_saved_monotonic = 0.0
            self._session_started_monotonic = time.monotonic()

            if visual_config:
                if "mode" in visual_config and visual_config["mode"] in ("change", "interval"):
                    self.visual_mode = visual_config["mode"]
                if isinstance(visual_config.get("target"), dict):
                    self.visual_target = self._sanitize_target(visual_config["target"])
                if "recording" in visual_config:
                    self.visual_recording = bool(visual_config["recording"])

            self.capture_mode = mode
            self.source_type = source
            self.client_label = client_label if mode == "client" else socket.gethostname()
            self._owner_ws = owner_ws if mode == "client" else None
            self.active_session = self.cache.create_session(
                capture_mode=mode,
                source_type=source,
            )

            self._chunk_queue = queue.Queue()
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker_thread.start()

            self._meter_stop.clear()
            self._meter_thread = threading.Thread(target=self._meter_loop, daemon=True)
            self._meter_thread.start()

            if mode == "server":
                capture = ServerAudioCapture(
                    self.settings,
                    source=source,
                    device_id=device_id,
                    on_samples=self._ingest_float32,
                    on_error=self._on_capture_error,
                )
                try:
                    capture.start()
                except Exception:
                    self._cleanup_failed_start()
                    raise
                self._server_capture = capture

            self.state = "recording"
            should_start_visual = mode == "server" and self.visual_recording

        if should_start_visual:
            self._ensure_visual_thread()

        # Preload Whisper in background so first utterance transcribes immediately
        threading.Thread(target=self._warmup_model, daemon=True).start()
        self._broadcast({"type": "state", **self.status_dict()})

    def pause_session(self) -> None:
        with self._lock:
            if self.state != "recording":
                return
            self.state = "paused"
            flushed = self._chunker.set_paused(True)
            for chunk in flushed:
                if self._chunk_queue is not None:
                    self._chunk_queue.put(chunk)
        self._broadcast({"type": "state", **self.status_dict()})

    def resume_session(self) -> None:
        with self._lock:
            if self.state != "paused":
                return
            self.state = "recording"
            self._chunker.set_paused(False)
        self._broadcast({"type": "state", **self.status_dict()})

    def stop_session(self) -> None:
        with self._lock:
            if self.state == "idle":
                return
            capture = self._server_capture
            self._server_capture = None
            chunk_queue = self._chunk_queue
            worker = self._worker_thread
            visual_thread = self._visual_thread
            self._meter_stop.set()
            self._visual_stop.set()

        if capture is not None:
            capture.stop()

        if visual_thread is not None:
            visual_thread.join(timeout=3.0)

        with self._lock:
            flushed = self._chunker.flush()
            if chunk_queue is not None:
                for chunk in flushed:
                    chunk_queue.put(chunk)
                chunk_queue.put(None)

        if worker is not None:
            worker.join(timeout=20.0)

        if self._meter_thread is not None:
            self._meter_thread.join(timeout=1.0)

        with self._lock:
            self.state = "idle"
            self.capture_mode = None
            self.source_type = None
            self.client_label = None
            self._owner_ws = None
            self._chunk_queue = None
            self._worker_thread = None
            self._meter_thread = None
            self._visual_thread = None
            self.visual_recording = False

        if not self.settings.keep_model_loaded:
            self.engine.unload()

        self._broadcast({"type": "state", **self.status_dict()})

    def update_vad(self, vad_config: dict[str, Any]) -> None:
        with self._lock:
            self._chunker.update_params(
                energy_threshold=vad_config.get("energy_threshold"),
                silence_gap_sec=vad_config.get("silence_gap_sec"),
                min_speech_sec=vad_config.get("min_speech_sec"),
                max_chunk_sec=vad_config.get("max_chunk_sec"),
            )
        self._broadcast({"type": "state", **self.status_dict()})

    def update_visual(self, visual_config: dict[str, Any]) -> None:
        should_start = False
        should_stop = False
        with self._lock:
            if "mode" in visual_config and visual_config["mode"] in ("change", "interval"):
                self.visual_mode = visual_config["mode"]
            if isinstance(visual_config.get("target"), dict):
                self.visual_target = self._sanitize_target(visual_config["target"])
            if "recording" in visual_config:
                next_rec = bool(visual_config["recording"])
                if next_rec != self.visual_recording:
                    self.visual_recording = next_rec
                    if self.capture_mode == "server" and self.state != "idle":
                        should_start = next_rec
                        should_stop = not next_rec

        if should_stop:
            self._stop_visual_thread()
        elif should_start:
            self._ensure_visual_thread()
        self._broadcast({"type": "state", **self.status_dict()})

    def grab_server_frame(self, *, trigger: FrameTrigger = "manual") -> dict[str, Any]:
        with self._lock:
            if self.state == "idle" or not self.active_session:
                raise RuntimeError("Start a live session before grabbing a screen frame.")
            if self.capture_mode != "server":
                raise RuntimeError("Server frame grab is only available in Server Mac mode.")
            session_id = self.active_session["session_id"]
            target = dict(self.visual_target)

        raw_bytes, label = grab_mac_target_jpeg(
            self.settings,
            target_type=target["target_type"],
            target_id=int(target["target_id"]),
        )
        return self.ingest_frame_bytes(
            session_id,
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
    ) -> dict[str, Any]:
        with self._visual_grab_lock:
            with self._lock:
                active_id = self.active_session_id
                is_active = active_id == session_id
                current_count = self._visual_index if is_active else len(
                    self.cache.list_session_frames(session_id)
                )
                if current_count >= self.settings.visual_max_frames_per_session:
                    return {
                        "saved": False,
                        "skipped": True,
                        "reason": f"Reached max frames limit ({self.settings.visual_max_frames_per_session})",
                    }
                prev_sig = self._last_saved_sig if is_active else None
                last_saved_t = self._last_saved_monotonic if is_active else 0.0
                if elapsed_ms is None:
                    ts_ms = (
                        int((time.monotonic() - self._session_started_monotonic) * 1000)
                        if is_active and self._session_started_monotonic > 0
                        else 0
                    )
                else:
                    ts_ms = max(0, int(elapsed_ms))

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

            with self._lock:
                if is_active:
                    if self.active_session_id != session_id:
                        return {"saved": False, "skipped": True, "reason": "session_ended"}
                    self._visual_index += 1
                    frame_idx = self._visual_index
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

            with self._lock:
                if self.active_session_id == session_id:
                    self._last_saved_sig = saved_sig
                    self._last_saved_monotonic = time.monotonic()

            payload = {
                **record.to_dict(),
                "elapsed_clock": format_ms_clock(record.timestamp_ms),
                "url": f"/api/sessions/{session_id}/frames/{record.filename}",
            }
            self._broadcast(
                {
                    "type": "frame",
                    "session_id": session_id,
                    "frame": payload,
                }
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

    def _ensure_visual_thread(self) -> None:
        with self._lock:
            if self._visual_thread is not None and self._visual_thread.is_alive():
                return
            self._visual_stop.clear()
            thread = threading.Thread(target=self._visual_loop, daemon=True)
            self._visual_thread = thread
            thread.start()

    def _stop_visual_thread(self) -> None:
        with self._lock:
            thread = self._visual_thread
            self._visual_stop.set()
        if thread is not None:
            thread.join(timeout=3.0)
        with self._lock:
            self._visual_thread = None

    def _visual_loop(self) -> None:
        # Capture an immediate baseline frame when started, then poll on interval
        first_tick = True
        while not self._visual_stop.is_set():
            with self._lock:
                state = self.state
                mode = self.capture_mode
                rec = self.visual_recording
                vmode = self.visual_mode
                session_id = self.active_session_id
                target = dict(self.visual_target)

            if state == "idle" or mode != "server" or not rec or not session_id:
                break

            if state == "recording":
                try:
                    raw_bytes, label = grab_mac_target_jpeg(
                        self.settings,
                        target_type=target["target_type"],
                        target_id=int(target["target_id"]),
                    )
                    self.ingest_frame_bytes(
                        session_id,
                        raw_bytes,
                        trigger=vmode,
                        capture_mode="server",
                        target_label=label,
                    )
                except Exception as exc:
                    self._broadcast({"type": "error", "message": f"Visual capture error: {exc}"})
                    if "no longer visible" in str(exc).lower():
                        with self._lock:
                            self.visual_recording = False
                        self._broadcast({"type": "state", **self.status_dict()})
                        break

            wait_sec = (
                self.settings.visual_fixed_interval_sec
                if vmode == "interval"
                else self.settings.visual_poll_interval_sec
            )
            if first_tick:
                first_tick = False
            if self._visual_stop.wait(max(0.5, wait_sec)):
                break

    def ingest_client_pcm16(self, raw_bytes: bytes, ws: WebSocket) -> None:
        with self._lock:
            if (
                self.state != "recording"
                or self.capture_mode != "client"
                or self._owner_ws is not ws
            ):
                return
        usable = len(raw_bytes) - (len(raw_bytes) % 2)
        if usable <= 0:
            return
        pcm16 = np.frombuffer(raw_bytes[:usable], dtype="<i2")
        samples = pcm16.astype(np.float32) / 32768.0
        self._ingest_float32(samples)

    def _ingest_float32(self, samples: np.ndarray) -> None:
        with self._lock:
            if self.state != "recording" or self._chunk_queue is None:
                return
            chunks = self._chunker.push_samples(samples)
            q = self._chunk_queue
        for chunk in chunks:
            q.put(chunk)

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

    def _cleanup_failed_start(self) -> None:
        self._meter_stop.set()
        if self._chunk_queue is not None:
            self._chunk_queue.put(None)
        self.state = "idle"
        self.capture_mode = None
        self.source_type = None
        self.client_label = None
        self._owner_ws = None
        self.active_session = None

    def _warmup_model(self) -> None:
        try:
            self.engine.ensure_loaded()
            self._broadcast({"type": "model", **self.engine.status()})
        except Exception as exc:
            self._broadcast({"type": "error", "message": f"Model load failed: {exc}"})

    def _worker_loop(self) -> None:
        q = self._chunk_queue
        if q is None:
            return
        while True:
            chunk = q.get()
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
                    session_id = self.active_session_id
                    source_label = f"{self.capture_mode}:{self.source_type}"
                    self._segment_index += 1
                    idx = self._segment_index

                seg = TranscriptSegment(
                    index=idx,
                    start_ms=chunk.start_ms,
                    end_ms=chunk.end_ms,
                    wall_time=datetime.now().strftime("%H:%M:%S"),
                    source=source_label,
                    text=text,
                )
                if session_id:
                    self.cache.append_segment(session_id, seg)

                self._broadcast(
                    {
                        "type": "segment",
                        "session_id": session_id,
                        "segment": {
                            **seg.to_dict(),
                            "elapsed_clock": format_ms_clock(seg.start_ms),
                            "inference_ms": result.inference_ms,
                        },
                    }
                )
            except Exception as exc:
                self._broadcast({"type": "error", "message": f"Transcription error: {exc}"})

    def _meter_loop(self) -> None:
        while not self._meter_stop.wait(0.08):
            if self.state != "recording":
                continue
            meter = self._chunker.latest_meter
            self._broadcast(
                {
                    "type": "meter",
                    "rms": round(meter.rms, 5),
                    "is_speech": meter.is_speech,
                }
            )

    def _on_capture_error(self, message: str) -> None:
        self._broadcast({"type": "error", "message": message})

    def _broadcast(self, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._async_broadcast(payload), loop)

    async def _async_broadcast(self, payload: dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._clients)
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                with self._lock:
                    self._clients.discard(ws)


def create_app(
    settings: Settings | None = None,
    *,
    engine: WhisperEngine | None = None,
    preload: bool = False,
) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg = settings or get_settings()
    cfg.ensure_cache_dirs()

    cache = CacheManager(cfg)
    whisper_engine = engine or WhisperEngine(cfg)
    coordinator = LiveCoordinator(cfg, cache, whisper_engine)
    srt_manager = SrtJobManager(cfg, whisper_engine)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        coordinator.set_loop(asyncio.get_running_loop())
        if preload:
            threading.Thread(target=whisper_engine.ensure_loaded, daemon=True).start()
        yield
        coordinator.stop_session()

    app = FastAPI(title="local-transcribe", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.cache = cache
    app.state.engine = whisper_engine
    app.state.coordinator = coordinator
    app.state.srt_manager = srt_manager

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
        return cfg.to_client_config()

    def _format_frame(prefix: str, frame: Any) -> dict[str, Any]:
        return {
            **frame.to_dict(),
            "elapsed_clock": format_ms_clock(frame.timestamp_ms),
            "url": f"{prefix}/{frame.filename}",
        }

    @app.get("/api/status")
    async def get_status():
        return {
            "host": socket.gethostname(),
            "platform": sys.platform,
            "ffmpeg_available": shutil.which(cfg.ffmpeg_bin) is not None,
            "sc_helper": sc_helper_status(cfg),
            "sc_screen_helper": sc_screen_helper_status(cfg),
            "model": whisper_engine.status(),
            "live": coordinator.status_dict(),
            "cache": cache.get_cache_stats(),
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
    async def grab_live_visual_frame():
        try:
            return await asyncio.to_thread(coordinator.grab_server_frame, trigger="manual")
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/model/preload")
    async def preload_model():
        await asyncio.to_thread(whisper_engine.ensure_loaded)
        return whisper_engine.status()

    @app.post("/api/model/unload")
    async def unload_model():
        if coordinator.state != "idle":
            raise HTTPException(
                status_code=409,
                detail="Stop the active recording before unloading the model.",
            )
        await asyncio.to_thread(whisper_engine.unload)
        return whisper_engine.status()

    @app.get("/api/sessions")
    async def list_sessions():
        return {"sessions": cache.list_sessions()}

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str):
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

    @app.get("/api/sessions/{session_id}/frames")
    async def list_session_frames(session_id: str):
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
        file: UploadFile = File(...),
        trigger: FrameTrigger = Form(default="manual"),
        target_label: str = Form(default="Browser Screen"),
        elapsed_ms: int | None = Form(default=None),
    ):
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
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/sessions/{session_id}/frames/{filename}")
    async def get_session_frame_image(session_id: str, filename: str):
        try:
            path = cache.get_session_frame_path(session_id, filename)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Frame not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.delete("/api/sessions/{session_id}/frames/{filename}")
    async def delete_session_frame(session_id: str, filename: str):
        try:
            removed = cache.delete_session_frame(session_id, filename)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")
        if not removed:
            raise HTTPException(status_code=404, detail="Frame not found")
        return {"deleted": True, "filename": Path(filename).name}

    @app.post("/api/sessions/{session_id}/frames/dedupe")
    async def dedupe_session_frames(session_id: str):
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
        fmt: Literal["txt", "md", "srt"] = Query(default="txt"),
        timestamps: bool = Query(default=cfg.include_timestamps_default),
    ):
        try:
            if fmt == "md" and cache.list_session_frames(session_id):
                zip_bytes = await asyncio.to_thread(
                    cache.export_session_zip,
                    session_id,
                    include_timestamps=timestamps,
                )
                zip_name = f"transcript_{session_id}.zip"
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

        filename = f"transcript_{session_id}.{fmt}"
        return PlainTextResponse(
            content,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/cache")
    async def get_cache():
        return cache.get_cache_stats()

    @app.post("/api/cache/clear")
    async def clear_cache(req: ClearCacheRequest):
        return cache.clear_cache(
            req.scope,
            exclude_session_id=coordinator.active_session_id,
            exclude_job_id=srt_manager.active_job_id,
        )

    @app.post("/api/srt/upload")
    async def upload_for_srt(
        file: UploadFile = File(...),
        extract_frames: bool | None = Form(default=None),
    ):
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
        )
        return job.to_dict()

    @app.post("/api/srt/local")
    async def local_path_for_srt(req: LocalSrtRequest):
        media_path = Path(req.path.strip()).expanduser()
        if not media_path.is_file():
            raise HTTPException(status_code=404, detail=f"File not found on server: {media_path}")
        job = srt_manager.start_job(
            media_path,
            source_name=media_path.name,
            extract_frames=req.extract_frames,
        )
        return job.to_dict()

    @app.get("/api/srt/jobs/{job_id}/frames")
    async def get_srt_job_frames(job_id: str):
        job = srt_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="SRT job not found")
        frames = srt_manager.list_job_frames(job_id)
        return {
            "frames": [
                _format_frame(f"/api/srt/jobs/{job_id}/frames", f)
                for f in frames
            ]
        }

    @app.get("/api/srt/jobs/{job_id}/frames/{filename}")
    async def get_srt_job_frame_image(job_id: str, filename: str):
        try:
            path = srt_manager.get_job_frame_path(job_id, filename)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Job frame not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/srt/jobs/{job_id}")
    async def get_srt_job(job_id: str):
        job = srt_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="SRT job not found")
        return job.to_dict()

    @app.get("/api/srt/jobs/{job_id}/download")
    async def download_srt_job(job_id: str):
        job = srt_manager.get_job(job_id)
        if job is None or job.srt_path is None or not job.srt_path.is_file():
            raise HTTPException(status_code=404, detail="SRT output not ready")
        stem = Path(job.source_name).stem or "subtitles"
        return FileResponse(
            job.srt_path,
            media_type="application/x-subrip",
            filename=f"{stem}.srt",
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
                        await asyncio.to_thread(
                            coordinator.start_session,
                            mode=mode,
                            source=source,
                            device_id=device_id,
                            vad_config=data.get("vad"),
                            visual_config=data.get("visual"),
                            client_label=data.get("client_label"),
                            owner_ws=ws,
                        )
                    elif action == "pause":
                        await asyncio.to_thread(coordinator.pause_session)
                    elif action == "resume":
                        await asyncio.to_thread(coordinator.resume_session)
                    elif action == "stop":
                        await asyncio.to_thread(coordinator.stop_session)
                    elif action == "update_config":
                        coordinator.update_vad(data.get("vad") or {})
                    elif action == "visual_config":
                        await asyncio.to_thread(coordinator.update_visual, data.get("visual") or {})
                    elif action == "visual_grab":
                        await asyncio.to_thread(coordinator.grab_server_frame, trigger="manual")
                    elif action == "ping":
                        await ws.send_json({"type": "pong"})
                except Exception as exc:
                    await ws.send_json({"type": "error", "message": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            await coordinator.unregister_client(ws)

    return app
