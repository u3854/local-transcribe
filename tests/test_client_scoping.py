"""Tests for per-client cache scoping, WS isolation, and manual clear-cache CLI."""

from __future__ import annotations

import argparse
import io
import time
import wave
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from local_transcribe.cli import _cmd_clear_cache
from local_transcribe.config import load_settings
from local_transcribe.server.app import create_app
from local_transcribe.storage.cache import CacheManager, TranscriptSegment


class DummyEngine:
    def __init__(self) -> None:
        self.loaded = False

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
        return SimpleNamespace(
            text="Scoped transcript line",
            segments=[{"start": 0.0, "end": 0.8, "text": "Scoped transcript line"}],
            language="en",
            inference_ms=5,
        )


def _tiny_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def test_cache_manager_per_client_isolation_and_global_clear(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)
    cache = CacheManager(settings)

    # Preserve-worthy server assets
    settings.certs_dir.mkdir(parents=True, exist_ok=True)
    cert = settings.certs_dir / "cert.pem"
    cert.write_text("CERT", encoding="utf-8")
    runtime_cfg = settings.cache_dir / "runtime_settings.json"
    runtime_cfg.write_text("{}", encoding="utf-8")

    # Legacy untagged session + two client-scoped sessions
    s_legacy = cache.create_session(capture_mode="client", source_type="mic", name="Legacy")
    s_alice = cache.create_session(
        capture_mode="client", source_type="mic", name="Alice Call", client_id="alice-1"
    )
    s_bob = cache.create_session(
        capture_mode="client", source_type="mic", name="Bob Call", client_id="bob-2"
    )

    assert [s["session_id"] for s in cache.list_sessions(client_id="alice-1")] == [
        s_alice["session_id"]
    ]
    assert [s["session_id"] for s in cache.list_sessions(client_id="bob-2")] == [
        s_bob["session_id"]
    ]
    assert len(cache.list_sessions()) == 3

    # Clear Alice only -> Bob and Legacy stay intact
    cleared_alice = cache.clear_cache("sessions", client_id="alice-1")
    assert cleared_alice["removed_items"] == 1
    assert cache.list_sessions(client_id="alice-1") == []
    assert [s["session_id"] for s in cache.list_sessions(client_id="bob-2")] == [
        s_bob["session_id"]
    ]
    assert len(cache.list_sessions()) == 2
    assert s_legacy["session_id"] in [s["session_id"] for s in cache.list_sessions()]

    # Global clear -> removes all remaining sessions, preserves certs and runtime_settings.json
    cleared_all = cache.clear_cache("all")
    assert cleared_all["removed_items"] == 2
    assert cache.list_sessions() == []
    assert cert.is_file()
    assert runtime_cfg.is_file()


def test_rest_and_ws_cross_client_isolation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)
    app = create_app(settings, engine=DummyEngine())

    alice_hdr = {"X-Client-Id": "alice-desktop"}
    bob_hdr = {"X-Client-Id": "bob-browser"}

    with TestClient(app) as client:
        # Alice starts a live session via WS; Bob's WS must remain idle & empty
        with client.websocket_connect("/ws/live?client_id=alice-desktop") as ws_alice:
            init_a = ws_alice.receive_json()
            assert init_a["state"] == "idle"
            ws_alice.send_json(
                {"action": "start", "mode": "client", "source": "mic", "name": "Alice Live"}
            )
            alice_sid = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = ws_alice.receive_json()
                if msg["type"] == "state" and msg["state"] == "recording":
                    alice_sid = msg["session"]["session_id"]
                    break
            assert alice_sid is not None

            with client.websocket_connect("/ws/live?client_id=bob-browser") as ws_bob:
                init_b = ws_bob.receive_json()
                assert init_b["state"] == "idle"
                assert init_b["active_count"] == 0
                assert init_b["active_sessions"] == []

            # Stop Alice's live session
            ws_alice.send_json({"action": "stop"})
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = ws_alice.receive_json()
                if msg["type"] == "state" and msg["state"] == "idle":
                    break

        # Append a segment for Bob via CacheManager to simulate Bob's own session
        bob_meta = app.state.cache.create_session(
            capture_mode="client", source_type="mic", name="Bob Session", client_id="bob-browser"
        )
        bob_sid = bob_meta["session_id"]
        app.state.cache.append_segment(
            bob_sid,
            TranscriptSegment(
                index=1, start_ms=0, end_ms=500, wall_time="10:00:00", source="client:mic", text="Hi"
            ),
        )

        # REST list isolation
        alice_sessions = client.get("/api/sessions", headers=alice_hdr).json()["sessions"]
        bob_sessions = client.get("/api/sessions", headers=bob_hdr).json()["sessions"]
        assert [s["session_id"] for s in alice_sessions] == [alice_sid]
        assert [s["session_id"] for s in bob_sessions] == [bob_sid]

        # Cross-client direct access returns 404
        assert client.get(f"/api/sessions/{alice_sid}", headers=bob_hdr).status_code == 404
        assert (
            client.patch(
                f"/api/sessions/{alice_sid}", json={"name": "Hijack"}, headers=bob_hdr
            ).status_code
            == 404
        )
        assert client.get(f"/api/sessions/{bob_sid}", headers=alice_hdr).status_code == 404

        # SRT uploads isolated per client, including upload file cleanup
        up_alice = client.post(
            "/api/srt/upload",
            files={"file": ("alice.wav", _tiny_wav_bytes(), "audio/wav")},
            headers=alice_hdr,
        )
        assert up_alice.status_code == 200
        alice_job_id = up_alice.json()["job_id"]

        up_bob = client.post(
            "/api/srt/upload",
            files={"file": ("bob.wav", _tiny_wav_bytes(), "audio/wav")},
            headers=bob_hdr,
        )
        assert up_bob.status_code == 200
        bob_job_id = up_bob.json()["job_id"]

        # Wait briefly for tiny wav jobs to finish
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            ja = client.get(f"/api/srt/jobs/{alice_job_id}", headers=alice_hdr).json()
            jb = client.get(f"/api/srt/jobs/{bob_job_id}", headers=bob_hdr).json()
            if ja["status"] == "done" and jb["status"] == "done":
                break
            time.sleep(0.05)

        assert [
            j["job_id"] for j in client.get("/api/srt/jobs", headers=alice_hdr).json()["jobs"]
        ] == [alice_job_id]
        assert [
            j["job_id"] for j in client.get("/api/srt/jobs", headers=bob_hdr).json()["jobs"]
        ] == [bob_job_id]
        assert client.get(f"/api/srt/jobs/{alice_job_id}", headers=bob_hdr).status_code == 404

        # Bob clears all his cache -> Alice's session, job, and uploaded wav remain untouched
        clear_bob = client.post(
            "/api/cache/clear", json={"scope": "all"}, headers=bob_hdr
        )
        assert clear_bob.status_code == 200
        assert client.get("/api/sessions", headers=bob_hdr).json()["sessions"] == []
        assert client.get("/api/srt/jobs", headers=bob_hdr).json()["jobs"] == []
        assert [
            s["session_id"] for s in client.get("/api/sessions", headers=alice_hdr).json()["sessions"]
        ] == [alice_sid]
        assert [
            j["job_id"] for j in client.get("/api/srt/jobs", headers=alice_hdr).json()["jobs"]
        ] == [alice_job_id]
        upload_files = list(settings.uploads_dir.iterdir())
        assert len(upload_files) == 1
        assert upload_files[0].name.endswith("alice.wav")


def test_cli_clear_cache_dry_run_and_yes(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)
    cache = CacheManager(settings)
    settings.certs_dir.mkdir(parents=True, exist_ok=True)
    cert = settings.certs_dir / "cert.pem"
    cert.write_text("KEEP", encoding="utf-8")

    cache.create_session(capture_mode="client", source_type="mic", client_id="alice")
    cache.create_session(capture_mode="client", source_type="mic", client_id="bob")
    (settings.uploads_dir / "video.mp4").write_bytes(b"abcd")

    # Dry run keeps everything
    _cmd_clear_cache(
        argparse.Namespace(scope="all", client_id=None, dry_run=True, yes=False),
        settings,
    )
    out = capsys.readouterr().out
    assert "[dry-run] Would remove 3 item(s)" in out
    assert len(cache.list_sessions()) == 2

    # Actual clear with --yes removes all sessions & uploads, keeps certs
    _cmd_clear_cache(
        argparse.Namespace(scope="all", client_id=None, dry_run=False, yes=True),
        settings,
    )
    out2 = capsys.readouterr().out
    assert "Cleared 3 item(s)" in out2
    assert cache.list_sessions() == []
    assert list(settings.uploads_dir.iterdir()) == []
    assert cert.is_file()
