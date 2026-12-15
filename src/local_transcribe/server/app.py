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
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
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

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class ClearCacheRequest(BaseModel):
    scope: ClearScope = "uploads_and_jobs"


class LocalSrtRequest(BaseModel):
    path: str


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
        client_label: str | None = None,
        owner_ws: WebSocket | None = None,
    ) -> None:
        with self._lock:
            if self.state != "idle":
                raise RuntimeError("A transcription session is already active. Stop it first.")

            self._chunker = self._new_chunker(vad_config)
            self._segment_index = 0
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
            self._meter_stop.set()

        if capture is not None:
            capture.stop()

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

    @app.get("/api/status")
    async def get_status():
        return {
            "host": socket.gethostname(),
            "platform": sys.platform,
            "ffmpeg_available": shutil.which(cfg.ffmpeg_bin) is not None,
            "sc_helper": sc_helper_status(cfg),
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
            return cache.get_session(session_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Session not found")

    @app.get("/api/sessions/{session_id}/export")
    async def export_session(
        session_id: str,
        fmt: Literal["txt", "md", "srt"] = Query(default="txt"),
        timestamps: bool = Query(default=cfg.include_timestamps_default),
    ):
        try:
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
    async def upload_for_srt(file: UploadFile = File(...)):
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

        job = srt_manager.start_job(dest_path, source_name=safe_name)
        return job.to_dict()

    @app.post("/api/srt/local")
    async def local_path_for_srt(req: LocalSrtRequest):
        media_path = Path(req.path.strip()).expanduser()
        if not media_path.is_file():
            raise HTTPException(status_code=404, detail=f"File not found on server: {media_path}")
        job = srt_manager.start_job(media_path, source_name=media_path.name)
        return job.to_dict()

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
                    elif action == "ping":
                        await ws.send_json({"type": "pong"})
                except Exception as exc:
                    await ws.send_json({"type": "error", "message": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            await coordinator.unregister_client(ws)

    return app
