"""Tests for LLM model profiles, Hy-MT3 strategies, client shaping, and API guards."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from local_transcribe.config import load_settings
from local_transcribe.llm.client import LlmTraceRecorder, OpenAICompatClient
from local_transcribe.llm.profiles import (
    format_glossary_lines,
    list_profiles,
    resolve_profile,
)
from local_transcribe.llm.translate import run_srt_translation_pipeline
from local_transcribe.server.app import create_app
from local_transcribe.storage.cache import TranscriptSegment


class _DummyWhisper:
    def __init__(self) -> None:
        self.loaded = False

    def status(self) -> dict:
        return {
            "model_id": "dummy",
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
        return SimpleNamespace(text="hello", segments=[{"start": 0.0, "end": 1.0, "text": "hello"}])


def test_format_glossary_lines_parses_pairs():
    raw = "TurboSlice = TurboSlice\nKV cache -> caché KV\nMana Surge: Oleada Arcana\nUse informal tone"
    assert format_glossary_lines(raw) == [
        "TurboSlice translates to TurboSlice",
        "KV cache translates to caché KV",
        "Mana Surge translates to Oleada Arcana",
        "Use informal tone",
    ]


def test_custom_profiles_override_and_extend(tmp_path: Path):
    cache_dir = tmp_path / ".cache"
    cache_dir.mkdir()
    (cache_dir / "llm_profiles.json").write_text(
        json.dumps(
            {
                "profiles": [
                    {
                        "id": "my-custom-mt",
                        "label": "My Custom MT",
                        "temperature": 0.25,
                        "top_p": 0.8,
                        "top_k": 10,
                        "supports_vision": False,
                        "supports_notes": False,
                        "translate_strategy": "pipe_batch",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ids = [p.id for p in list_profiles(cache_dir)]
    assert "gemma4" in ids and "hy-mt3-context" in ids and "hy-mt3-scene" in ids
    assert "my-custom-mt" in ids
    prof = resolve_profile("my-custom-mt", cache_dir)
    assert prof.temperature == pytest.approx(0.25)
    assert prof.translate_strategy == "pipe_batch"
    assert prof.supports_vision is False
    # Unknown ID falls back safely to gemma4
    assert resolve_profile("nonexistent-model", cache_dir).id == "gemma4"


def test_client_applies_hymt3_profile_and_omits_gemma_keys(tmp_path: Path):
    cfg = replace(
        load_settings(tmp_path),
        llm_base_url="http://127.0.0.1:9931/v1",
        llm_profile="hy-mt3-context",
    )
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "default_generation_settings": {"n_ctx": 4096},
                    "modalities": {"vision": False, "audio": False},
                },
            )
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Hola"}, "finish_reason": "stop"}]},
        )

    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    props = client.get_server_props()
    assert props == {"n_ctx": 4096, "modalities": {"vision": False, "audio": False}}

    out = client.chat_completion(
        [{"role": "user", "content": "Translate hi"}],
        reasoning_effort="none",
        response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
    )
    assert out == "Hola"
    payload = seen_payloads[0]
    assert payload["temperature"] == pytest.approx(0.7)
    assert payload["top_p"] == pytest.approx(0.6)
    assert payload["top_k"] == 20
    assert payload["repeat_penalty"] == pytest.approx(1.05)
    assert "reasoning_effort" not in payload
    assert "chat_template_kwargs" not in payload
    assert "response_format" not in payload


def test_translate_xml_batch_with_context_rolling_and_fallback(tmp_path: Path):
    cfg = replace(load_settings(tmp_path), llm_profile="hy-mt3-context")
    seen_messages: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        seen_messages.append(msgs)
        content = msgs[0]["content"]
        # First batch returns cue 1 only (intentionally missing cue 2 to test per-cue fallback)
        if "<s1>" in content:
            reply = "<s1>Uno traducido</s1>"
        elif "[Source Text]\nTwo" in content:
            reply = "Dos traducido"
        else:
            reply = "<s3>Tres traducido</s3>"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]},
        )

    srt = (
        "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
        "2\n00:00:02,500 --> 00:00:03,500\nTwo\n\n"
        "3\n00:00:04,000 --> 00:00:05,000\nThree\n"
    )
    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    trace = LlmTraceRecorder(kind="translate", target_id="job_1", profile_id="hy-mt3-context", strategy="xml_batch")
    res = run_srt_translation_pipeline(
        client,
        cfg,
        srt,
        target_language="Spanish",
        batch_size=2,
        glossary="TurboSlice = TurboSlice",
        background_context="Casual software livestream.",
        trace_recorder=trace,
    )

    assert res.profile_id == "hy-mt3-context"
    assert res.strategy == "xml_batch"
    assert res.fallback_cues == 1
    assert res.used_frame_count == 0
    assert "Uno traducido" in res.srt_text
    assert "Dos traducido" in res.srt_text
    assert "Tres traducido" in res.srt_text
    # All calls are user-only (no system prompt)
    assert all(len(m) == 1 and m[0]["role"] == "user" for m in seen_messages)
    # First batch carries background + glossary
    assert "[Background Information]" in seen_messages[0][0]["content"]
    assert "Casual software livestream." in seen_messages[0][0]["content"]
    assert "TurboSlice translates to TurboSlice" in seen_messages[0][0]["content"]
    # Second batch carries rolling previous lines
    assert "Previous lines for context only" in seen_messages[2][0]["content"]
    assert "- One" in seen_messages[2][0]["content"]
    assert trace.to_dict()["profile_id"] == "hy-mt3-context"


def test_translate_pipe_batch_and_direct_mt_per_cue(tmp_path: Path):
    cfg = replace(load_settings(tmp_path), llm_profile="direct-mt")
    seen_contents: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        txt = body["messages"][0]["content"]
        seen_contents.append(txt)
        if "|||" in txt:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "1 ||| Hola\n2 ||| Adiós"}}]},
            )
        if "Hello" in txt:
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hola"}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Adiós"}}]})

    srt = (
        "1\n00:00:01,000 --> 00:00:02,000\nHello\n\n"
        "2\n00:00:02,500 --> 00:00:03,500\nBye\n"
    )
    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))

    # direct-mt defaults to per_cue with NO background or glossary
    res_direct = run_srt_translation_pipeline(
        client,
        cfg,
        srt,
        target_language="Spanish",
        glossary="Hello = Saludos",
        background_context="Ignored background",
    )
    assert res_direct.strategy == "per_cue"
    assert res_direct.batch_count == 2
    assert all("[Background Information]" not in c for c in seen_contents)
    assert all("Reference the following translations" not in c for c in seen_contents)

    # Strategy override works explicitly
    res_pipe = run_srt_translation_pipeline(
        client,
        cfg,
        srt,
        target_language="Spanish",
        strategy="pipe_batch",
    )
    assert res_pipe.strategy == "pipe_batch"
    assert "Hola" in res_pipe.srt_text and "Adiós" in res_pipe.srt_text


def test_translate_hymt3_scene_uses_text_call_a_and_xml_call_b(tmp_path: Path):
    cfg = replace(load_settings(tmp_path), llm_profile="hy-mt3-scene")
    calls: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        calls.append(msgs)
        if msgs[0]["role"] == "system":
            # Call A summarization
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Engineers testing database rollbacks."}}]},
            )
        # Call B xml_batch
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "<s1>Ejecuta el commit.</s1>"}}]},
        )

    srt = "1\n00:00:01,000 --> 00:00:02,000\nRun the commit.\n"
    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    res = run_srt_translation_pipeline(
        client,
        cfg,
        srt,
        target_language="Spanish",
        include_visuals=True,
    )
    assert len(calls) == 2
    assert res.scene_briefs == ["Engineers testing database rollbacks."]
    assert calls[1][0]["role"] == "user"
    assert "Engineers testing database rollbacks." in calls[1][0]["content"]
    assert "Ejecuta el commit." in res.srt_text


def test_api_profiles_persist_and_guard_notes(tmp_path: Path):
    cfg = load_settings(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "hy-mt3-7b"}]})
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "default_generation_settings": {"n_ctx": 4096},
                    "modalities": {"vision": False},
                },
            )
        return httpx.Response(404)

    llm_client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    app = create_app(cfg, engine=_DummyWhisper(), llm_client=llm_client)

    with TestClient(app) as client:
        # Update active profile to hy-mt3-context
        resp = client.post(
            "/api/llm/config",
            json={
                "base_url": "http://127.0.0.1:9931/v1",
                "model": "hy-mt3-7b",
                "profile": "hy-mt3-context",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["config"]["profile"] == "hy-mt3-context"
        assert body["health"]["server_props"]["n_ctx"] == 4096

        # /api/llm/status reflects active profile & hides vision
        st = client.get("/api/llm/status").json()
        assert st["profile"]["id"] == "hy-mt3-context"
        assert st["enable_vision"] is False
        assert st["context_tokens"] == 4096

        # Notes endpoint rejects MT-only profile cleanly with HTTP 400
        meta = app.state.cache.create_session(capture_mode="client", source_type="mic")
        sid = meta["session_id"]
        app.state.cache.append_segment(
            sid,
            TranscriptSegment(
                index=1,
                start_ms=0,
                end_ms=1000,
                wall_time="10:00:00",
                source="mic",
                text="Hello world.",
            ),
        )
        note_resp = client.post(f"/api/sessions/{sid}/notes", json={"preset": "summary"})
        assert note_resp.status_code == 400
        assert "does not support Notes" in note_resp.json()["detail"]

    # Reloaded settings preserve selected profile from runtime_settings.json
    reloaded = load_settings(tmp_path)
    assert reloaded.llm_profile == "hy-mt3-context"
