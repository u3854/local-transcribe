"""Tests for FastAPI endpoints and WebSocket live transcription."""

from io import BytesIO
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from local_transcribe.config import load_settings
from local_transcribe.server.app import create_app


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (160, 90), color=color)
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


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
    monkeypatch.setenv("LOCAL_TRANSCRIBE_VISUAL_MIN_SAVE_GAP_SEC", "0.0")
    settings = load_settings(project_root=tmp_path)
    engine = DummyWhisperEngine()
    app = create_app(settings, engine=engine)

    with TestClient(app) as client:
        # Config & status endpoints
        cfg = client.get("/api/config").json()
        assert cfg["include_timestamps_default"] is False
        assert cfg["shortcuts"]["start_stop"] == "Alt+S"
        assert cfg["shortcuts"]["grab_frame"] == "Alt+G"
        assert cfg["shortcuts"]["toggle_visual"] == "Alt+V"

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

            # Upload visual frames: manual, then identical auto-change (skipped), then changed frame (saved)
            frame_a = _jpeg_bytes((15, 25, 45))
            frame_b = _jpeg_bytes((230, 230, 240))

            r_manual = client.post(
                f"/api/sessions/{session_id}/frames",
                files={"file": ("grab.jpg", frame_a, "image/jpeg")},
                data={"trigger": "manual", "target_label": "Zoom"},
            )
            assert r_manual.status_code == 200
            assert r_manual.json()["saved"] is True

            r_dup = client.post(
                f"/api/sessions/{session_id}/frames",
                files={"file": ("auto1.jpg", frame_a, "image/jpeg")},
                data={"trigger": "change", "target_label": "Zoom"},
            )
            assert r_dup.status_code == 200
            assert r_dup.json()["skipped"] is True
            assert r_dup.json()["reason"] == "unchanged"

            r_changed = client.post(
                f"/api/sessions/{session_id}/frames",
                files={"file": ("auto2.jpg", frame_b, "image/jpeg")},
                data={"trigger": "change", "target_label": "Zoom"},
            )
            assert r_changed.status_code == 200
            assert r_changed.json()["saved"] is True

            listed = client.get(f"/api/sessions/{session_id}/frames").json()["frames"]
            assert len(listed) == 2

            img_resp = client.get(listed[0]["url"])
            assert img_resp.status_code == 200
            assert img_resp.headers["content-type"].startswith("image/jpeg")

            del_resp = client.delete(f"/api/sessions/{session_id}/frames/{listed[1]['filename']}")
            assert del_resp.status_code == 200
            assert len(client.get(f"/api/sessions/{session_id}/frames").json()["frames"]) == 1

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

        # .md export automatically creates a .zip bundle when visual cues exist
        md_zip_resp = client.get(f"/api/sessions/{session_id}/export?fmt=md")
        assert md_zip_resp.status_code == 200
        assert md_zip_resp.headers["content-type"] == "application/zip"
        assert ".zip" in md_zip_resp.headers["content-disposition"]
        with zipfile.ZipFile(BytesIO(md_zip_resp.content), "r") as zf:
            names = set(zf.namelist())
            assert "transcript.md" in names
            assert f"frames/{listed[0]['filename']}" in names

        # Removing the remaining frame reverts ?fmt=md to plain Markdown
        assert client.delete(f"/api/sessions/{session_id}/frames/{listed[0]['filename']}").status_code == 200
        md_plain_resp = client.get(f"/api/sessions/{session_id}/export?fmt=md")
        assert md_plain_resp.status_code == 200
        assert md_plain_resp.headers["content-type"].startswith("text/plain")
        assert ".md" in md_plain_resp.headers["content-disposition"]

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


def test_server_manual_visual_grab_endpoint(tmp_path: Path, monkeypatch) -> None:
    class FakeServerAudioCapture:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    monkeypatch.setattr("local_transcribe.server.app.ServerAudioCapture", FakeServerAudioCapture)
    monkeypatch.setattr(
        "local_transcribe.server.app.grab_mac_target_jpeg",
        lambda settings, target_type="display", target_id=0: (
            _jpeg_bytes((40, 120, 200)),
            "Zoom — Weekly Sync",
        ),
    )
    settings = load_settings(project_root=tmp_path)
    app = create_app(settings, engine=DummyWhisperEngine())

    with TestClient(app) as client:
        # Grab before session active returns 400
        bad = client.post("/api/live/visual/grab")
        assert bad.status_code == 400

        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()
            ws.send_json(
                {
                    "action": "start",
                    "mode": "server",
                    "source": "mic",
                    "visual": {"recording": False, "mode": "change"},
                }
            )
            deadline = time.monotonic() + 2.0
            started = False
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "state" and msg["state"] == "recording":
                    started = True
                    break

            assert started is True
            grab = client.post("/api/live/visual/grab")
            assert grab.status_code == 200
            assert grab.json()["frame"]["target_label"] == "Zoom — Weekly Sync"
            assert grab.json()["frame"]["trigger"] == "manual"

            ws.send_json({"action": "stop"})
            while True:
                msg = ws.receive_json()
                if msg["type"] == "state" and msg["state"] == "idle":
                    break

        assert job_data is not None
        assert job_data["status"] == "done"
        assert "Client audio transcribed" in job_data["srt_text"]
        assert job_data["frame_count"] >= 1

        job_frames = client.get(f"/api/srt/jobs/{job_id}/frames").json()["frames"]
        assert len(job_frames) >= 1
        assert client.get(job_frames[0]["url"]).status_code == 200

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


def test_server_manual_visual_grab_endpoint(tmp_path: Path, monkeypatch) -> None:
    class FakeServerAudioCapture:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    monkeypatch.setattr("local_transcribe.server.app.ServerAudioCapture", FakeServerAudioCapture)
    monkeypatch.setattr(
        "local_transcribe.server.app.grab_mac_target_jpeg",
        lambda settings, target_type="display", target_id=0: (
            _jpeg_bytes((40, 120, 200)),
            "Zoom — Weekly Sync",
        ),
    )
    settings = load_settings(project_root=tmp_path)
    app = create_app(settings, engine=DummyWhisperEngine())

    with TestClient(app) as client:
        # Grab before session active returns 400
        bad = client.post("/api/live/visual/grab")
        assert bad.status_code == 400

        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()
            ws.send_json(
                {
                    "action": "start",
                    "mode": "server",
                    "source": "mic",
                    "visual": {"recording": False, "mode": "change"},
                }
            )
            deadline = time.monotonic() + 2.0
            started = False
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "state" and msg["state"] == "recording":
                    started = True
                    break

            assert started is True
            grab = client.post("/api/live/visual/grab")
            assert grab.status_code == 200
            assert grab.json()["frame"]["target_label"] == "Zoom — Weekly Sync"
            assert grab.json()["frame"]["trigger"] == "manual"

            ws.send_json({"action": "stop"})
            while True:
                msg = ws.receive_json()
                if msg["type"] == "state" and msg["state"] == "idle":
                    break


def _wait_ws_type(ws, wanted_type: str, predicate=None, timeout: float = 3.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        msg = ws.receive_json()
        if msg.get("type") == wanted_type and (predicate is None or predicate(msg)):
            return msg
    raise AssertionError(f"Timed out waiting for WS message type={wanted_type}")


def test_concurrent_clients_isolated_and_capped(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    monkeypatch.setenv("LOCAL_TRANSCRIBE_MAX_LIVE_SESSIONS", "2")
    settings = load_settings(project_root=tmp_path)
    engine = DummyWhisperEngine()
    app = create_app(settings, engine=engine)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/live") as ws1:
            init1 = ws1.receive_json()
            assert init1["max_sessions"] == 2
            ws1.send_json(
                {
                    "action": "start",
                    "mode": "client",
                    "source": "mic",
                    "client_label": "Windows-Edge",
                    "vad": {"silence_gap_sec": 0.4, "min_speech_sec": 0.2},
                }
            )
            s1_state = _wait_ws_type(ws1, "state", lambda m: m["state"] == "recording")
            sid1 = s1_state["session"]["session_id"]

            with client.websocket_connect("/ws/live") as ws2:
                init2 = ws2.receive_json()
                assert init2["state"] == "idle"
                assert init2["active_count"] == 1

                ws2.send_json(
                    {
                        "action": "start",
                        "mode": "client",
                        "source": "system",
                        "client_label": "Mac-Browser",
                    }
                )
                s2_state = _wait_ws_type(ws2, "state", lambda m: m["state"] == "recording")
                sid2 = s2_state["session"]["session_id"]
                assert sid2 != sid1
                assert s2_state["active_count"] == 2

                # Third concurrent client exceeds max_concurrent_live_sessions=2
                with client.websocket_connect("/ws/live") as ws3:
                    ws3.receive_json()
                    ws3.send_json({"action": "start", "mode": "client", "source": "mic"})
                    err3 = _wait_ws_type(ws3, "error")
                    assert "Maximum concurrent live sessions (2)" in err3["message"]

                # Audio on ws1 transcribes ONLY into sid1
                t = np.linspace(0, 0.5, int(0.5 * 16000), endpoint=False, dtype=np.float32)
                tone = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype("<i2")
                silence = np.zeros(int(0.5 * 16000), dtype="<i2")
                ws1.send_bytes(tone.tobytes())
                ws1.send_bytes(silence.tobytes())

                seg1 = _wait_ws_type(ws1, "segment")
                assert seg1["session_id"] == sid1
                assert len(client.get(f"/api/sessions/{sid2}").json()["segments"]) == 0

                # Clearing sessions cache must protect BOTH active concurrent sessions
                client.post("/api/cache/clear", json={"scope": "sessions"})
                listed_ids = {
                    s["session_id"] for s in client.get("/api/sessions").json()["sessions"]
                }
                assert {sid1, sid2}.issubset(listed_ids)

                # Stopping ws1 leaves ws2 recording
                ws1.send_json({"action": "stop"})
                _wait_ws_type(ws1, "state", lambda m: m["state"] == "idle")
                ws2_after = _wait_ws_type(ws2, "state", lambda m: m["active_count"] == 1)
                assert ws2_after["state"] == "recording"

                ws2.send_json({"action": "stop"})
                _wait_ws_type(ws2, "state", lambda m: m["state"] == "idle")


def test_second_server_capture_rejected(tmp_path: Path, monkeypatch) -> None:
    class FakeServerAudioCapture:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    monkeypatch.setattr("local_transcribe.server.app.ServerAudioCapture", FakeServerAudioCapture)
    settings = load_settings(project_root=tmp_path)
    app = create_app(settings, engine=DummyWhisperEngine())

    with TestClient(app) as client:
        with client.websocket_connect("/ws/live") as ws1:
            ws1.receive_json()
            ws1.send_json({"action": "start", "mode": "server", "source": "mic"})
            _wait_ws_type(ws1, "state", lambda m: m["state"] == "recording")

            with client.websocket_connect("/ws/live") as ws2:
                init2 = ws2.receive_json()
                assert init2["server_capture_busy"] is True
                ws2.send_json({"action": "start", "mode": "server", "source": "mic"})
                err2 = _wait_ws_type(ws2, "error")
                assert "Server Mac capture is already in use" in err2["message"]

            ws1.send_json({"action": "stop"})
            _wait_ws_type(ws1, "state", lambda m: m["state"] == "idle")


def test_server_system_audio_app_filter_forwarding(tmp_path: Path, monkeypatch) -> None:
    from local_transcribe.audio.server_capture import ServerAudioCapture

    cap_all = ServerAudioCapture(
        load_settings(project_root=tmp_path),
        source="system",
        device_id=None,
        on_samples=lambda _a: None,
        on_error=lambda _e: None,
    )
    assert cap_all._build_sc_command(Path("/tmp/sc_audio_capture")) == ["/tmp/sc_audio_capture"]

    cap_app = ServerAudioCapture(
        load_settings(project_root=tmp_path),
        source="both",
        device_id=None,
        on_samples=lambda _a: None,
        on_error=lambda _e: None,
        audio_app_bundle_id="us.zoom.xos",
        audio_app_pid=4321,
        audio_app_name="zoom.us",
    )
    assert cap_app._build_sc_command(Path("/tmp/sc_audio_capture")) == [
        "/tmp/sc_audio_capture",
        "--bundle-id",
        "us.zoom.xos",
        "--pid",
        "4321",
        "--app-name",
        "zoom.us",
    ]

    captured_kwargs: dict[str, object] = {}

    class FakeServerAudioCapture:
        def __init__(self, *args, **kwargs) -> None:
            captured_kwargs.update(kwargs)

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    monkeypatch.setattr("local_transcribe.server.app.ServerAudioCapture", FakeServerAudioCapture)
    monkeypatch.setattr(
        "local_transcribe.server.app.list_capture_targets",
        lambda _s: {
            "supported": True,
            "targets": [],
            "apps": [
                {
                    "process_id": 4321,
                    "app_name": "zoom.us",
                    "bundle_id": "us.zoom.xos",
                    "is_meeting_app": True,
                }
            ],
            "error": None,
        },
    )
    settings = load_settings(project_root=tmp_path)
    app = create_app(settings, engine=DummyWhisperEngine())

    with TestClient(app) as client:
        vt = client.get("/api/visual/targets")
        assert vt.status_code == 200
        assert vt.json()["apps"][0]["bundle_id"] == "us.zoom.xos"

        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()
            ws.send_json(
                {
                    "action": "start",
                    "mode": "server",
                    "source": "both",
                    "audio_app": {
                        "bundle_id": "us.zoom.xos",
                        "process_id": 4321,
                        "app_name": "zoom.us",
                    },
                }
            )
            _wait_ws_type(ws, "state", lambda m: m["state"] == "recording")
            assert captured_kwargs.get("audio_app_bundle_id") == "us.zoom.xos"
            assert captured_kwargs.get("audio_app_pid") == 4321
            assert captured_kwargs.get("audio_app_name") == "zoom.us"

            ws.send_json({"action": "stop"})
            _wait_ws_type(ws, "state", lambda m: m["state"] == "idle")


def test_lan_and_runtime_llm_config_endpoints(tmp_path: Path, monkeypatch) -> None:
    import httpx
    from local_transcribe.llm.client import OpenAICompatClient
    from local_transcribe.llm.jobs import LlmJob

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)

    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return httpx.Response(200, json={"data": [{"id": "gemma-4-lan"}]})

    mock_client = OpenAICompatClient(settings, transport=httpx.MockTransport(handler))
    app = create_app(settings, engine=DummyWhisperEngine(), llm_client=mock_client)

    with TestClient(app) as client:
        # Windows Tauri WebView2 origin + LAN origin CORS
        for origin in ("http://tauri.localhost", "http://192.168.1.42:8765"):
            r = client.get("/api/status", headers={"Origin": origin})
            assert r.status_code == 200
            assert r.headers.get("access-control-allow-origin") == origin

        status_data = client.get("/api/status").json()
        assert status_data["network"]["bind_host"] == "127.0.0.1"
        assert status_data["network"]["allow_lan"] is False

        # Initial LLM config
        cfg0 = client.get("/api/llm/config").json()
        assert cfg0["base_url"] == "http://127.0.0.1:9931/v1"
        assert cfg0["has_api_key"] is False

        # Update LLM config to LAN IP without restart
        upd = client.post(
            "/api/llm/config",
            json={
                "base_url": "192.168.1.55:9931/v1/",
                "model": "gemma-4-lan",
                "vision_base_url": "http://192.168.1.55:9932/v1",
                "vision_model": "gemma-vision",
                "api_key": "lan-key-123",
            },
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["config"]["base_url"] == "http://192.168.1.55:9931/v1"
        assert body["config"]["model"] == "gemma-4-lan"
        assert body["config"]["has_api_key"] is True
        assert body["health"]["reachable"] is True
        assert any(u == "http://192.168.1.55:9931/v1/models" for u in captured_urls)
        assert mock_client.endpoint_config() == (
            "http://192.168.1.55:9931/v1",
            "gemma-4-lan",
            "lan-key-123",
        )

        # Clear API key while preserving URL
        cleared = client.post(
            "/api/llm/config",
            json={
                "base_url": "http://192.168.1.55:9931/v1",
                "model": "gemma-4-lan",
                "clear_api_key": True,
            },
        )
        assert cleared.status_code == 200
        assert cleared.json()["config"]["has_api_key"] is False

        # Active LLM job blocks endpoint change with 409
        app.state.llm_manager._jobs["active_job"] = LlmJob(
            job_id="active_job",
            kind="notes",
            target_id="sess_1",
            status="running",
        )
        blocked = client.post(
            "/api/llm/config",
            json={"base_url": "http://127.0.0.1:9931/v1", "model": "local-model"},
        )
        assert blocked.status_code == 409
        app.state.llm_manager._jobs.pop("active_job", None)

        # LAN host toggle writes .env and reports restart_required
        lan_resp = client.post("/api/server/lan-config", json={"allow_lan": True})
        assert lan_resp.status_code == 200
        lan_body = lan_resp.json()
        assert lan_body["configured_host"] == "0.0.0.0"
        assert lan_body["restart_required"] is True
        assert "LOCAL_TRANSCRIBE_HOST=0.0.0.0" in (tmp_path / ".env").read_text(encoding="utf-8")


def test_whisper_model_presets_and_runtime_switching(tmp_path: Path, monkeypatch) -> None:
    from local_transcribe.stt.whisper_engine import WhisperEngine

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    settings = load_settings(project_root=tmp_path)
    engine = WhisperEngine(settings)
    engine._model = object()  # simulate loaded weights without Metal device
    unloaded = {"called": False}

    def fake_unload() -> None:
        unloaded["called"] = True
        engine._model = None

    monkeypatch.setattr(engine, "unload", fake_unload)
    app = create_app(settings, engine=engine)

    with TestClient(app) as client:
        cfg = client.get("/api/config").json()
        ids = [m["id"] for m in cfg["stt_models"]]
        assert "mlx-community/whisper-small-mlx" in ids
        assert "mlx-community/whisper-large-v3-turbo-asr-8bit" in ids

        bad = client.post("/api/model/select", json={"model_id": "   "})
        assert bad.status_code == 400

        res = client.post(
            "/api/model/select",
            json={"model_id": "mlx-community/whisper-large-v3-turbo-asr-8bit"},
        )
        assert res.status_code == 200
        body = res.json()
        assert unloaded["called"] is True
        assert body["model_id"] == "mlx-community/whisper-large-v3-turbo-asr-8bit"
        assert body["loaded"] is False
        assert engine.model_id == "mlx-community/whisper-large-v3-turbo-asr-8bit"

        # Switching is blocked while a live session is active
        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()
            ws.send_json({"action": "start", "mode": "client", "source": "mic"})
            rec = _wait_ws_type(ws, "state", lambda m: m["state"] == "recording")
            assert rec["session"]["model_id"] == "mlx-community/whisper-large-v3-turbo-asr-8bit"
            conflict = client.post(
                "/api/model/select",
                json={"model_id": "mlx-community/whisper-small-mlx"},
            )
            assert conflict.status_code == 409
            ws.send_json({"action": "stop"})
            _wait_ws_type(ws, "state", lambda m: m["state"] == "idle")


def test_lan_and_runtime_llm_config_endpoints(tmp_path: Path, monkeypatch) -> None:
    import httpx
    from local_transcribe.llm.client import OpenAICompatClient
    from local_transcribe.llm.jobs import LlmJob

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)

    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return httpx.Response(200, json={"data": [{"id": "gemma-4-lan"}]})

    mock_client = OpenAICompatClient(settings, transport=httpx.MockTransport(handler))
    app = create_app(settings, engine=DummyWhisperEngine(), llm_client=mock_client)

    with TestClient(app) as client:
        # Windows Tauri WebView2 origin + LAN origin CORS
        for origin in ("http://tauri.localhost", "http://192.168.1.42:8765"):
            r = client.get("/api/status", headers={"Origin": origin})
            assert r.status_code == 200
            assert r.headers.get("access-control-allow-origin") == origin

        status_data = client.get("/api/status").json()
        assert status_data["network"]["bind_host"] == "127.0.0.1"
        assert status_data["network"]["allow_lan"] is False

        # Initial LLM config
        cfg0 = client.get("/api/llm/config").json()
        assert cfg0["base_url"] == "http://127.0.0.1:9931/v1"
        assert cfg0["has_api_key"] is False

        # Update LLM config to LAN IP without restart
        upd = client.post(
            "/api/llm/config",
            json={
                "base_url": "192.168.1.55:9931/v1/",
                "model": "gemma-4-lan",
                "vision_base_url": "http://192.168.1.55:9932/v1",
                "vision_model": "gemma-vision",
                "api_key": "lan-key-123",
            },
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["config"]["base_url"] == "http://192.168.1.55:9931/v1"
        assert body["config"]["model"] == "gemma-4-lan"
        assert body["config"]["has_api_key"] is True
        assert body["health"]["reachable"] is True
        assert any(u == "http://192.168.1.55:9931/v1/models" for u in captured_urls)
        assert mock_client.endpoint_config() == (
            "http://192.168.1.55:9931/v1",
            "gemma-4-lan",
            "lan-key-123",
        )

        # Clear API key while preserving URL
        cleared = client.post(
            "/api/llm/config",
            json={
                "base_url": "http://192.168.1.55:9931/v1",
                "model": "gemma-4-lan",
                "clear_api_key": True,
            },
        )
        assert cleared.status_code == 200
        assert cleared.json()["config"]["has_api_key"] is False

        # Active LLM job blocks endpoint change with 409
        app.state.llm_manager._jobs["active_job"] = LlmJob(
            job_id="active_job",
            kind="notes",
            target_id="sess_1",
            status="running",
        )
        blocked = client.post(
            "/api/llm/config",
            json={"base_url": "http://127.0.0.1:9931/v1", "model": "local-model"},
        )
        assert blocked.status_code == 409
        app.state.llm_manager._jobs.pop("active_job", None)

        # LAN host toggle writes .env and reports restart_required
        lan_resp = client.post("/api/server/lan-config", json={"allow_lan": True})
        assert lan_resp.status_code == 200
        lan_body = lan_resp.json()
        assert lan_body["configured_host"] == "0.0.0.0"
        assert lan_body["restart_required"] is True
        assert "LOCAL_TRANSCRIBE_HOST=0.0.0.0" in (tmp_path / ".env").read_text(encoding="utf-8")


def test_session_naming_rename_and_export_filenames(tmp_path: Path, monkeypatch) -> None:
    import zipfile
    from io import BytesIO
    from PIL import Image

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)
    engine = DummyWhisperEngine()
    app = create_app(settings, engine=engine)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()
            ws.send_json(
                {
                    "action": "start",
                    "mode": "client",
                    "source": "mic",
                    "name": "morning-meeting",
                }
            )
            rec = _wait_ws_type(ws, "state", lambda m: m["state"] == "recording")
            sid = rec["session"]["session_id"]
            dt_stamp = sid[:15]
            assert rec["session"]["name"] == "morning-meeting"
            assert any(s.get("name") == "morning-meeting" for s in rec["active_sessions"])

            # Attach a frame + save a note while live
            buf = BytesIO()
            Image.new("RGB", (160, 90), color=(30, 80, 160)).save(buf, format="JPEG")
            frame_rec, _sig = app.state.cache.save_session_frame(
                sid,
                buf.getvalue(),
                index=1,
                timestamp_ms=2000,
                capture_mode="client",
                trigger="manual",
                target_label="Tab",
            )

            # Stop session before renaming/exporting post-stop
            ws.send_json({"action": "stop"})
            _wait_ws_type(ws, "state", lambda m: m["state"] == "idle")


def test_lan_and_runtime_llm_config_endpoints(tmp_path: Path, monkeypatch) -> None:
    import httpx
    from local_transcribe.llm.client import OpenAICompatClient
    from local_transcribe.llm.jobs import LlmJob

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)

    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return httpx.Response(200, json={"data": [{"id": "gemma-4-lan"}]})

    mock_client = OpenAICompatClient(settings, transport=httpx.MockTransport(handler))
    app = create_app(settings, engine=DummyWhisperEngine(), llm_client=mock_client)

    with TestClient(app) as client:
        # Windows Tauri WebView2 origin + LAN origin CORS
        for origin in ("http://tauri.localhost", "http://192.168.1.42:8765"):
            r = client.get("/api/status", headers={"Origin": origin})
            assert r.status_code == 200
            assert r.headers.get("access-control-allow-origin") == origin

        status_data = client.get("/api/status").json()
        assert status_data["network"]["bind_host"] == "127.0.0.1"
        assert status_data["network"]["allow_lan"] is False

        # Initial LLM config
        cfg0 = client.get("/api/llm/config").json()
        assert cfg0["base_url"] == "http://127.0.0.1:9931/v1"
        assert cfg0["has_api_key"] is False

        # Update LLM config to LAN IP without restart
        upd = client.post(
            "/api/llm/config",
            json={
                "base_url": "192.168.1.55:9931/v1/",
                "model": "gemma-4-lan",
                "vision_base_url": "http://192.168.1.55:9932/v1",
                "vision_model": "gemma-vision",
                "api_key": "lan-key-123",
            },
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["config"]["base_url"] == "http://192.168.1.55:9931/v1"
        assert body["config"]["model"] == "gemma-4-lan"
        assert body["config"]["has_api_key"] is True
        assert body["health"]["reachable"] is True
        assert any(u == "http://192.168.1.55:9931/v1/models" for u in captured_urls)
        assert mock_client.endpoint_config() == (
            "http://192.168.1.55:9931/v1",
            "gemma-4-lan",
            "lan-key-123",
        )

        # Clear API key while preserving URL
        cleared = client.post(
            "/api/llm/config",
            json={
                "base_url": "http://192.168.1.55:9931/v1",
                "model": "gemma-4-lan",
                "clear_api_key": True,
            },
        )
        assert cleared.status_code == 200
        assert cleared.json()["config"]["has_api_key"] is False

        # Active LLM job blocks endpoint change with 409
        app.state.llm_manager._jobs["active_job"] = LlmJob(
            job_id="active_job",
            kind="notes",
            target_id="sess_1",
            status="running",
        )
        blocked = client.post(
            "/api/llm/config",
            json={"base_url": "http://127.0.0.1:9931/v1", "model": "local-model"},
        )
        assert blocked.status_code == 409
        app.state.llm_manager._jobs.pop("active_job", None)

        # LAN host toggle writes .env and reports restart_required
        lan_resp = client.post("/api/server/lan-config", json={"allow_lan": True})
        assert lan_resp.status_code == 200
        lan_body = lan_resp.json()
        assert lan_body["configured_host"] == "0.0.0.0"
        assert lan_body["restart_required"] is True
        assert "LOCAL_TRANSCRIBE_HOST=0.0.0.0" in (tmp_path / ".env").read_text(encoding="utf-8")

        txt_resp = client.get(f"/api/sessions/{sid}/export?fmt=txt")
        assert txt_resp.status_code == 200
        assert f'filename="morning-meeting_{dt_stamp}.txt"' in txt_resp.headers["content-disposition"]

        zip_resp = client.get(f"/api/sessions/{sid}/export?fmt=md")
        assert zip_resp.status_code == 200
        assert f'filename="morning-meeting_{dt_stamp}.zip"' in zip_resp.headers["content-disposition"]
        with zipfile.ZipFile(BytesIO(zip_resp.content), "r") as zf:
            assert f"morning-meeting_{dt_stamp}.md" in zf.namelist()

        # Rename session and verify exports + notes HTML/ZIP reflect new sanitized prefix
        ren = client.patch(f"/api/sessions/{sid}", json={"name": "  Standup Sync!!  "})
        assert ren.status_code == 200
        assert ren.json()["meta"]["name"] == "Standup Sync!!"

        sessions = client.get("/api/sessions").json()["sessions"]
        assert sessions[0]["name"] == "Standup Sync!!"

        srt_resp = client.get(f"/api/sessions/{sid}/export?fmt=srt")
        assert srt_resp.status_code == 200
        assert f'filename="Standup-Sync_{dt_stamp}.srt"' in srt_resp.headers["content-disposition"]

        note = app.state.cache.save_session_note(
            sid,
            preset="summary",
            custom_instruction="",
            markdown=f"# Notes\n![Visual Cue](frames/{frame_rec.filename})",
            referenced_frames=[frame_rec.filename],
            include_visuals=True,
            embed_images=True,
            consolidated=False,
            chunk_count=1,
            model_id="gemma",
        )
        html_exp = client.get(
            f"/api/sessions/{sid}/notes/{note['note_id']}/export?fmt=html"
        )
        assert html_exp.status_code == 200
        assert f'filename="Standup-Sync_notes_{dt_stamp}.html"' in html_exp.headers["content-disposition"]
        assert "<title>Standup Sync!!</title>" in html_exp.text

        note_zip = client.get(f"/api/sessions/{sid}/notes/{note['note_id']}/export")
        assert note_zip.status_code == 200
        assert f'filename="Standup-Sync_notes_{dt_stamp}.zip"' in note_zip.headers["content-disposition"]
        with zipfile.ZipFile(BytesIO(note_zip.content), "r") as zf:
            assert f"Standup-Sync_notes_{dt_stamp}.md" in zf.namelist()


def test_cors_and_ws_update_source(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)
    app = create_app(settings, engine=DummyWhisperEngine())

    with TestClient(app) as client:
        cors_resp = client.get(
            "/api/status",
            headers={"Origin": "tauri://localhost"},
        )
        assert cors_resp.status_code == 200
        assert cors_resp.headers.get("access-control-allow-origin") == "tauri://localhost"

        with client.websocket_connect("/ws/live") as ws:
            _wait_ws_type(ws, "state")
            ws.send_json({"action": "start", "mode": "client", "source": "system"})
            started = _wait_ws_type(ws, "state", lambda m: m["state"] == "recording")
            assert started["source_type"] == "system"

            ws.send_json({"action": "update_source", "source": "both"})
            updated = _wait_ws_type(ws, "state", lambda m: m.get("source_type") == "both")
            assert updated["session"]["source_type"] == "both"

            ws.send_json({"action": "stop"})
            _wait_ws_type(ws, "state", lambda m: m["state"] == "idle")


def test_lan_and_runtime_llm_config_endpoints(tmp_path: Path, monkeypatch) -> None:
    import httpx
    from local_transcribe.llm.client import OpenAICompatClient
    from local_transcribe.llm.jobs import LlmJob

    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)

    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return httpx.Response(200, json={"data": [{"id": "gemma-4-lan"}]})

    mock_client = OpenAICompatClient(settings, transport=httpx.MockTransport(handler))
    app = create_app(settings, engine=DummyWhisperEngine(), llm_client=mock_client)

    with TestClient(app) as client:
        # Windows Tauri WebView2 origin + LAN origin CORS
        for origin in ("http://tauri.localhost", "http://192.168.1.42:8765"):
            r = client.get("/api/status", headers={"Origin": origin})
            assert r.status_code == 200
            assert r.headers.get("access-control-allow-origin") == origin

        status_data = client.get("/api/status").json()
        assert status_data["network"]["bind_host"] == "127.0.0.1"
        assert status_data["network"]["allow_lan"] is False

        # Initial LLM config
        cfg0 = client.get("/api/llm/config").json()
        assert cfg0["base_url"] == "http://127.0.0.1:9931/v1"
        assert cfg0["has_api_key"] is False

        # Update LLM config to LAN IP without restart
        upd = client.post(
            "/api/llm/config",
            json={
                "base_url": "192.168.1.55:9931/v1/",
                "model": "gemma-4-lan",
                "vision_base_url": "http://192.168.1.55:9932/v1",
                "vision_model": "gemma-vision",
                "api_key": "lan-key-123",
            },
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["config"]["base_url"] == "http://192.168.1.55:9931/v1"
        assert body["config"]["model"] == "gemma-4-lan"
        assert body["config"]["has_api_key"] is True
        assert body["health"]["reachable"] is True
        assert any(u == "http://192.168.1.55:9931/v1/models" for u in captured_urls)
        assert mock_client.endpoint_config() == (
            "http://192.168.1.55:9931/v1",
            "gemma-4-lan",
            "lan-key-123",
        )

        # Clear API key while preserving URL
        cleared = client.post(
            "/api/llm/config",
            json={
                "base_url": "http://192.168.1.55:9931/v1",
                "model": "gemma-4-lan",
                "clear_api_key": True,
            },
        )
        assert cleared.status_code == 200
        assert cleared.json()["config"]["has_api_key"] is False

        # Active LLM job blocks endpoint change with 409
        app.state.llm_manager._jobs["active_job"] = LlmJob(
            job_id="active_job",
            kind="notes",
            target_id="sess_1",
            status="running",
        )
        blocked = client.post(
            "/api/llm/config",
            json={"base_url": "http://127.0.0.1:9931/v1", "model": "local-model"},
        )
        assert blocked.status_code == 409
        app.state.llm_manager._jobs.pop("active_job", None)

        # LAN host toggle writes .env and reports restart_required
        lan_resp = client.post("/api/server/lan-config", json={"allow_lan": True})
        assert lan_resp.status_code == 200
        lan_body = lan_resp.json()
        assert lan_body["configured_host"] == "0.0.0.0"
        assert lan_body["restart_required"] is True
        assert "LOCAL_TRANSCRIBE_HOST=0.0.0.0" in (tmp_path / ".env").read_text(encoding="utf-8")


def test_ws_ephemeral_dictation_does_not_persist_session(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)
    engine = DummyWhisperEngine()
    app = create_app(settings, engine=engine)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/live") as ws:
            initial = ws.receive_json()
            assert initial["type"] == "state"
            ws.send_json(
                {
                    "action": "start",
                    "mode": "client",
                    "source": "mic",
                    "name": "Dictation",
                    "ephemeral": True,
                    "vad": {"silence_gap_sec": 0.25, "min_speech_sec": 0.1},
                }
            )
            started_sid = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "state" and msg["state"] == "recording":
                    started_sid = msg["session"]["session_id"]
                    break
            assert started_sid is not None and started_sid.startswith("ephemeral_")

            # Send 0.5s of loud sine wave then stop so server flushes and transcribes
            t = np.arange(8000, dtype=np.float32) / 16000.0
            pcm = (0.35 * np.sin(2 * np.pi * 440 * t) * 32767.0).astype("<i2").tobytes()
            ws.send_bytes(pcm)
            ws.send_json({"action": "stop"})

            got_seg = False
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "segment":
                    assert msg["segment"]["text"] == "Client audio transcribed"
                    got_seg = True
                if msg["type"] == "state" and msg["state"] == "idle":
                    break
            assert got_seg

        # Zero session folders persisted and empty /api/sessions list
        sessions_resp = client.get("/api/sessions").json()
        assert sessions_resp["sessions"] == []
        assert list((tmp_path / ".cache" / "sessions").iterdir()) == []
