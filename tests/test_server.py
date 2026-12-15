"""Tests for FastAPI endpoints and WebSocket live transcription."""

import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from local_transcribe.config import load_settings
from local_transcribe.server.app import create_app


class DummyWhisperEngine:
    def __init__(self) -> None:
        self.loaded = False
        self.calls = 0

    def status(self) -> dict:
        return {
            "model_id": "mlx-community/whisper-small-mlx",
            "loaded": self.loaded,
            "loading": False,
            "last_error": None,
            "hf_home": "~/.cache/huggingface",
        }

    def ensure_loaded(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def transcribe_array(self, audio, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            text="Client audio transcribed",
            segments=[{"start": 0.0, "end": 1.0, "text": "Client audio transcribed"}],
            language="en",
            inference_ms=12,
        )


def test_rest_and_ws_client_capture(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)
    engine = DummyWhisperEngine()
    app = create_app(settings, engine=engine)

    with TestClient(app) as client:
        # Config & status endpoints
        cfg = client.get("/api/config").json()
        assert cfg["include_timestamps_default"] is False
        assert cfg["shortcuts"]["start_stop"] == "Alt+S"

        status = client.get("/api/status").json()
        assert status["live"]["state"] == "idle"

        # Serve index HTML
        home = client.get("/")
        assert home.status_code == 200
        assert "local-transcribe" in home.text

        # WebSocket client PCM capture -> VAD -> DummyWhisperEngine -> cached segment
        with client.websocket_connect("/ws/live") as ws:
            initial = ws.receive_json()
            assert initial["type"] == "state"
            assert initial["state"] == "idle"

            ws.send_json(
                {
                    "action": "start",
                    "mode": "client",
                    "source": "mic",
                    "vad": {"silence_gap_sec": 0.4, "min_speech_sec": 0.2},
                }
            )
            started = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "state" and msg["state"] == "recording":
                    started = msg
                    break
            assert started is not None
            assert started["capture_mode"] == "client"
            session_id = started["session"]["session_id"]

            # Send 0.6s tone + 0.6s silence as Int16 PCM
            t = np.linspace(0, 0.6, int(0.6 * 16000), endpoint=False, dtype=np.float32)
            tone = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype("<i2")
            silence = np.zeros(int(0.6 * 16000), dtype="<i2")
            ws.send_bytes(tone.tobytes())
            ws.send_bytes(silence.tobytes())

            segment_msg = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "segment":
                    segment_msg = msg
                    break
            assert segment_msg is not None
            assert segment_msg["segment"]["text"] == "Client audio transcribed"

            ws.send_json({"action": "stop"})
            while True:
                msg = ws.receive_json()
                if msg["type"] == "state" and msg["state"] == "idle":
                    break

        # Verify default export excludes timestamps, and timestamps=true includes them
        plain = client.get(f"/api/sessions/{session_id}/export").text
        assert plain == "Client audio transcribed\n"

        ts_text = client.get(
            f"/api/sessions/{session_id}/export?timestamps=true"
        ).text
        assert "] Client audio transcribed" in ts_text

        # Cache stats & clear
        clear_res = client.post("/api/cache/clear", json={"scope": "all"}).json()
        assert clear_res["removed_items"] >= 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_srt_upload_and_local_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)
    engine = DummyWhisperEngine()
    app = create_app(settings, engine=engine)

    media = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:d=1.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.5",
            "-shortest",
            str(media),
        ],
        check=True,
        capture_output=True,
    )

    with TestClient(app) as client:
        with media.open("rb") as fh:
            resp = client.post(
                "/api/srt/upload",
                files={"file": ("clip.mp4", fh, "video/mp4")},
            )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        deadline = time.monotonic() + 5.0
        job_data = None
        while time.monotonic() < deadline:
            r = client.get(f"/api/srt/jobs/{job_id}").json()
            if r["status"] in ("done", "error"):
                job_data = r
                break
            time.sleep(0.05)

        assert job_data is not None
        assert job_data["status"] == "done"
        assert "Client audio transcribed" in job_data["srt_text"]

        dl = client.get(f"/api/srt/jobs/{job_id}/download")
        assert dl.status_code == 200
        assert "00:00:00,000 -->" in dl.text

        local_resp = client.post("/api/srt/local", json={"path": str(media)})
        assert local_resp.status_code == 200
        assert local_resp.json()["source_name"] == "clip.mp4"

        # Wait briefly so background job finishes before tmp_path cleanup
        local_id = local_resp.json()["job_id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            r = client.get(f"/api/srt/jobs/{local_id}").json()
            if r["status"] in ("done", "error"):
                break
            time.sleep(0.05)
