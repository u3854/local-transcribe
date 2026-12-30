"""Tests for Whisper model persistence and SRT upload listing / re-transcription."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from local_transcribe.config import load_settings, save_runtime_llm_overrides
from local_transcribe.server.app import create_app
from local_transcribe.stt.srt import display_upload_name


class _SwitchableWhisper:
    def __init__(self, initial_model: str = "mlx-community/whisper-small-mlx") -> None:
        self.model_id = initial_model
        self.loaded = False

    def status(self) -> dict:
        return {
            "model_id": self.model_id,
            "loaded": self.loaded,
            "loading": False,
            "last_error": None,
            "hf_home": "~/.cache/huggingface",
        }

    def set_model(self, model_id: str) -> dict:
        self.model_id = model_id
        self.loaded = False
        return self.status()

    def ensure_loaded(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def transcribe_array(self, audio, **kwargs):
        return SimpleNamespace(
            text="sample line",
            segments=[{"start": 0.0, "end": 1.0, "text": "sample line"}],
        )


def test_whisper_model_selection_persists_without_clobbering_llm(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LOCAL_TRANSCRIBE_MODEL", raising=False)
    cfg = load_settings(tmp_path)
    save_runtime_llm_overrides(cfg.cache_dir, {"llm_profile": "hy-mt3-context"})
    engine = _SwitchableWhisper(cfg.model_id)
    app = create_app(cfg, engine=engine)

    large_id = "mlx-community/whisper-large-v3-turbo-asr-8bit"
    with TestClient(app) as client:
        res = client.post("/api/model/select", json={"model_id": large_id})
        assert res.status_code == 200
        assert res.json()["model_id"] == large_id
        assert client.get("/api/config").json()["model_id"] == large_id

    reloaded = load_settings(tmp_path)
    assert reloaded.model_id == large_id
    assert reloaded.llm_profile == "hy-mt3-context"


def test_display_upload_name_strips_internal_prefix() -> None:
    assert display_upload_name("20261230_130641_a1b2c3_demo_video.mp4") == "demo_video.mp4"
    assert display_upload_name("plain_name.mp4") == "plain_name.mp4"


def test_list_uploads_retranscribe_and_client_scoping(tmp_path: Path, monkeypatch) -> None:
    cfg = load_settings(tmp_path)
    engine = _SwitchableWhisper(cfg.model_id)
    app = create_app(cfg, engine=engine)

    # Stub ffmpeg audio extraction & wav read so jobs complete deterministically without ffmpeg
    from local_transcribe.stt import srt as srt_mod

    monkeypatch.setattr(srt_mod, "extract_audio_wav", lambda *a, **kw: 1.5)
    monkeypatch.setattr(srt_mod, "has_video_stream", lambda *a, **kw: True)
    monkeypatch.setattr(srt_mod, "transcribe_wav_to_srt", lambda *a, **kw: "1\n00:00:00,000 --> 00:00:01,000\nHi\n")

    def _wait_done(client: TestClient, job_id: str, headers: dict[str, str]) -> dict:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            data = client.get(f"/api/srt/jobs/{job_id}", headers=headers).json()
            if data["status"] in ("done", "error"):
                return data
            time.sleep(0.05)
        raise AssertionError(f"Job {job_id} did not complete in time")

    with TestClient(app) as client:
        h_a = {"X-Client-Id": "client_alpha"}
        h_b = {"X-Client-Id": "client_beta"}

        up = client.post(
            "/api/srt/upload",
            headers=h_a,
            files={"file": ("lecture.mp4", b"fake-video-bytes", "video/mp4")},
            data={"language": "en"},
        )
        assert up.status_code == 200
        job_a = _wait_done(client, up.json()["job_id"], h_a)
        assert job_a["status"] == "done"
        assert job_a["can_retranscribe"] is True

        # Client A sees the upload; Client B does not
        uploads_a = client.get("/api/srt/uploads", headers=h_a).json()["uploads"]
        assert len(uploads_a) == 1
        assert uploads_a[0]["filename"] == "lecture.mp4"
        assert uploads_a[0]["size_bytes"] == len(b"fake-video-bytes")
        upload_id = uploads_a[0]["upload_id"]

        assert client.get("/api/srt/uploads", headers=h_b).json()["uploads"] == []
        assert (
            client.post(f"/api/srt/uploads/{upload_id}/transcribe", headers=h_b, json={}).status_code
            == 404
        )
        assert (
            client.post(f"/api/srt/jobs/{job_a['job_id']}/retranscribe", headers=h_b, json={}).status_code
            == 404
        )

        # Client A can transcribe from the existing upload AND re-transcribe from the job
        re_up = client.post(
            f"/api/srt/uploads/{upload_id}/transcribe",
            headers=h_a,
            json={"language": "es"},
        )
        assert re_up.status_code == 200
        job_re_up = _wait_done(client, re_up.json()["job_id"], h_a)
        assert job_re_up["status"] == "done"
        assert job_re_up["job_id"] != job_a["job_id"]

        re_job = client.post(
            f"/api/srt/jobs/{job_a['job_id']}/retranscribe",
            headers=h_a,
            json={},
        )
        assert re_job.status_code == 200
        assert _wait_done(client, re_job.json()["job_id"], h_a)["status"] == "done"

        # If underlying upload is removed, retranscribe returns 404 cleanly
        (cfg.uploads_dir / upload_id).unlink()
        missing = client.post(
            f"/api/srt/jobs/{job_a['job_id']}/retranscribe",
            headers=h_a,
            json={},
        )
        assert missing.status_code == 404
