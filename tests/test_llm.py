"""Tests for Phase 2 LLM pipelines (chunker, OpenAI client, notes, SRT translation, APIs)."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import zipfile
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from local_transcribe.config import load_settings
from local_transcribe.llm.chunker import build_note_chunks
from local_transcribe.llm.client import (
    LlmClientError,
    LlmTraceRecorder,
    OpenAICompatClient,
    strip_reasoning_tags,
)
from local_transcribe.llm.notes import resolve_visual_markers, run_notes_pipeline
from local_transcribe.llm.translate import (
    SrtTranslationCancelled,
    parse_srt,
    run_srt_translation_pipeline,
    select_batch_frames,
)
from local_transcribe.server.app import create_app
from local_transcribe.storage.cache import CacheManager, TranscriptSegment
from local_transcribe.visual.frames import VisualFrame


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (320, 180), color=color)
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class _DummyWhisper:
    def __init__(self, text: str = "Translated video audio line.") -> None:
        self.loaded = True
        self.text = text
        self.last_kwargs: dict = {}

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
        self.last_kwargs = dict(kwargs)
        return SimpleNamespace(
            text=self.text,
            segments=[{"start": 0.1, "end": 1.6, "text": self.text}],
        )


def test_chunker_chronological_and_frame_budget():
    segments = [
        TranscriptSegment(index=1, start_ms=1000, end_ms=3000, wall_time="10:00:01", source="mic", text="Alpha " * 250),
        TranscriptSegment(index=2, start_ms=5000, end_ms=8000, wall_time="10:00:05", source="mic", text="Beta " * 250),
        TranscriptSegment(index=3, start_ms=12000, end_ms=15000, wall_time="10:00:12", source="mic", text="Gamma " * 250),
    ]
    frames = [
        VisualFrame(
            index=i + 1,
            frame_id=f"f{i+1}",
            filename=f"frame_{i+1}.jpg",
            timestamp_ms=1500 + i * 300,
            wall_time="10:00:02",
            capture_mode="server",
            trigger="manual" if i == 4 else "change",
            target_label="Display",
            width=1280,
            height=720,
            dhash="0000000000000000",
            diff_score=0.2,
            size_bytes=1024,
        )
        for i in range(6)
    ]

    chunks = build_note_chunks(
        segments,
        frames,
        context_tokens=2200,
        reserved_output_tokens=256,
        prompt_overhead_tokens=300,
        carryover_budget_tokens=150,
        tokens_per_image=300,
        max_images_per_chunk=2,
        include_visuals=True,
    )
    assert len(chunks) >= 2
    first_chunk_aliases = [fa.frame.frame_id for fa in chunks[0].frame_aliases]
    assert len(first_chunk_aliases) <= 2
    # Manual frame in first window must be prioritized
    assert "f5" in first_chunk_aliases
    # Chronological invariant inside chunks
    for ch in chunks:
        times = [ev.timestamp_ms for ev in ch.events]
        assert times == sorted(times)

    # Multi-frame reservation: 5 manual frames spread across a long session must ALL be preserved across chunks
    long_segs = [
        TranscriptSegment(
            index=i + 1,
            start_ms=i * 60000,
            end_ms=i * 60000 + 4000,
            wall_time="10:00:00",
            source="mic",
            text="Word " * 120,
        )
        for i in range(40)
    ]
    five_manual = [
        VisualFrame(
            index=i + 1,
            frame_id=f"m{i+1}",
            filename=f"manual_{i+1}.jpg",
            timestamp_ms=(i + 1) * 350000,
            wall_time="10:05:00",
            capture_mode="server",
            trigger="manual",
            target_label="Teams",
            width=1280,
            height=720,
            dhash="0000000000000000",
            diff_score=1.0,
            size_bytes=1000,
        )
        for i in range(5)
    ]
    long_chunks = build_note_chunks(
        long_segs,
        five_manual,
        context_tokens=16384,
        reserved_output_tokens=2048,
        tokens_per_image=900,
        max_images_per_chunk=5,
        include_visuals=True,
    )
    attached_ids = {fa.frame.frame_id for ch in long_chunks for fa in ch.frame_aliases}
    assert attached_ids == {"m1", "m2", "m3", "m4", "m5"}

    # Both [[V1]] and single-bracket [V2] resolve deterministically when present in alias map
    resolved, refs = resolve_visual_markers(
        (
            "* **Process:**\n"
            "    1. Step one [[V1]]\n"
            "    2. Step two [V2]\n"
            "* **Summary (Referencing [[V1]]):**\n"
            "Fake [V99]"
        ),
        {"V1": five_manual[0], "V2": five_manual[1]},
        embed_images=True,
    )
    # Image under indented `    1. Step one` preserves 7-space continuation indent (`4 + len("1. ")`) so `2.` is not a code block
    assert "       ![Visual Cue at 00:05:50](frames/manual_1.jpg)" in resolved
    assert "       ![Visual Cue at 00:11:40](frames/manual_2.jpg)" in resolved
    # Repeat mention of [[V1]] inside parens becomes inline clock ref without splitting parens or duplicating image
    assert "**Summary (Referencing Visual Cue at 00:05:50):**" in resolved
    assert resolved.count("manual_1.jpg") == 1
    assert "[V99]" not in resolved
    assert refs == ["manual_1.jpg", "manual_2.jpg"]


def test_openai_client_gemma_fallback_and_thinking_strip(tmp_path: Path):
    cfg = load_settings(tmp_path)
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gemma-4-27b-q4"}]})
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if "chat_template_kwargs" in payload:
            return httpx.Response(400, json={"error": "unknown field chat_template_kwargs"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "<think>internal scratchpad</think>\nClean grounded answer."
                        }
                    }
                ]
            },
        )

    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    health = client.check_health()
    assert health["reachable"] is True
    assert health["available_models"] == ["gemma-4-27b-q4"]

    out = client.chat_completion(
        [{"role": "user", "content": "hello"}],
        reasoning_effort="0",
        disable_thinking=True,
    )
    assert out == "Clean grounded answer."
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["temperature"] == pytest.approx(1.0)
    assert seen_payloads[0]["top_p"] == pytest.approx(0.95)
    assert seen_payloads[0]["top_k"] == 64
    assert seen_payloads[0]["repeat_penalty"] == pytest.approx(1.1)
    assert seen_payloads[0]["reasoning_effort"] == "none"
    assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in seen_payloads[1]
    assert strip_reasoning_tags("<thought>abc</thought>Final") == "Final"


def test_serial_notes_visual_markers_embed_toggle_and_zip_export(tmp_path: Path):
    cfg = replace(
        load_settings(tmp_path),
        llm_context_tokens=2400,
        llm_reserved_output_tokens=256,
        llm_tokens_per_image=300,
        llm_auto_unload_whisper=False,
        llm_cooldown_sec=0.0,
    )

    cache = CacheManager(cfg)
    meta = cache.create_session(capture_mode="client", source_type="mic")
    sid = meta["session_id"]

    for i in range(1, 5):
        cache.append_segment(
            sid,
            TranscriptSegment(
                index=i,
                start_ms=i * 1000,
                end_ms=i * 1000 + 800,
                wall_time=f"10:00:0{i}",
                source="mic",
                text=("Cloudflare architecture node pool discussion. " * 14) + f"Part {i}.",
            ),
        )
    frame, _sig = cache.save_session_frame(
        sid,
        _jpeg_bytes((20, 120, 220)),
        index=1,
        timestamp_ms=1500,
        capture_mode="client",
        trigger="manual",
        target_label="Zoom",
        diff_score=0.5,
    )

    recorded_calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        recorded_calls.append(payload)
        sys_prompt = payload["messages"][0]["content"]
        if "rolling summary" in sys_prompt.lower():
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "CARRYOVER_TOKEN: Cloudflare architecture."}}]},
            )
        if "visual cues solely as factual context" in sys_prompt.lower():
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Grounded text only [[V1]]"}}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "### Hub Architecture\n- Uses Cloudflare pools.\n[[V1]]\n[[V99]]\n![fake](frames/bogus.jpg)"
                        }
                    }
                ]
            },
        )

    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    segments = cache.read_segments(sid)
    frames = cache.list_session_frames(sid)
    frames_dir = cfg.sessions_dir / sid / "frames"

    res_embed = run_notes_pipeline(
        client,
        cfg,
        segments,
        frames,
        frames_dir=frames_dir,
        preset="custom",
        custom_instruction="Summarize architecture notes",
        include_visuals=True,
        embed_images=True,
        consolidate=False,
    )
    assert res_embed.chunk_count >= 2
    assert f"![Visual Cue at 00:00:01](frames/{frame.filename})" in res_embed.markdown
    assert "[[V99]]" not in res_embed.markdown
    assert "bogus.jpg" not in res_embed.markdown
    assert res_embed.referenced_frames == [frame.filename]
    # Verify serial carryover context reached later chunk and prompts omit timestamps
    user_contents = [json.dumps(c["messages"][1]["content"]) for c in recorded_calls]
    assert "[Visual Cue [[V1]]]" in user_contents[0]
    assert "[00:00:" not in user_contents[0]
    assert "Time range" not in user_contents[0]
    assert any("CARRYOVER_TOKEN" in uc for uc in user_contents[2:])

    saved = cache.save_session_note(
        sid,
        preset="custom",
        custom_instruction="Summarize",
        markdown=res_embed.markdown,
        referenced_frames=res_embed.referenced_frames,
        include_visuals=True,
        embed_images=True,
        consolidated=False,
        chunk_count=res_embed.chunk_count,
        model_id="gemma",
    )
    zip_bytes = cache.export_session_note_zip(sid, saved["note_id"])
    with zipfile.ZipFile(BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert f"notes_{sid}.md" in names
        assert f"frames/{frame.filename}" in names

    # Now test include_visuals=True + embed_images=False: images are sent as input, links stripped
    recorded_calls.clear()
    res_no_embed = run_notes_pipeline(
        client,
        cfg,
        segments,
        frames,
        frames_dir=frames_dir,
        include_visuals=True,
        embed_images=False,
    )
    assert res_no_embed.referenced_frames == []
    assert "frames/" not in res_no_embed.markdown
    assert any(
        isinstance(c["messages"][1]["content"], list)
        and any(p.get("type") == "image_url" for p in c["messages"][1]["content"])
        for c in recorded_calls
    )


def test_consolidate_tree_reduce_fits_budget(tmp_path: Path):
    cfg = replace(
        load_settings(tmp_path),
        llm_context_tokens=2048,
        llm_reserved_output_tokens=256,
        llm_tokens_per_image=200,
        llm_cooldown_sec=0.0,
    )

    cache = CacheManager(cfg)
    meta = cache.create_session(capture_mode="client", source_type="mic")
    sid = meta["session_id"]
    for i in range(1, 7):
        cache.append_segment(
            sid,
            TranscriptSegment(
                index=i,
                start_ms=i * 1000,
                end_ms=i * 1000 + 500,
                wall_time=f"10:00:0{i}",
                source="mic",
                text=("Very detailed lecture topic explanation. " * 25) + f"#{i}",
            ),
        )

    merge_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        sys_txt = payload["messages"][0]["content"]
        if "rolling summary" in sys_txt.lower():
            return httpx.Response(200, json={"choices": [{"message": {"content": "Short carryover."}}]})
        if "condense these section notes" in sys_txt.lower():
            merge_calls.append("intermediate")
            return httpx.Response(200, json={"choices": [{"message": {"content": "Condensed group summary."}}]})
        if "combine these chronological section notes" in sys_txt.lower():
            merge_calls.append("final")
            return httpx.Response(200, json={"choices": [{"message": {"content": "# Final Consolidated\n- Point A"}}]})
        # Make each section note intentionally large so stitched notes require tree-reduce
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": ("Detailed section point. " * 90)}}]},
        )

    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    res = run_notes_pipeline(
        client,
        cfg,
        cache.read_segments(sid),
        [],
        frames_dir=None,
        include_visuals=False,
        embed_images=False,
        consolidate=True,
    )
    assert res.consolidated is True
    assert "intermediate" in merge_calls
    assert "final" in merge_calls
    assert "Final Consolidated" in res.markdown


def test_srt_translation_scene_brief_retry_and_no_drift(tmp_path: Path):
    cfg = replace(
        load_settings(tmp_path),
        llm_srt_batch_size=10,
        llm_srt_frames_per_batch=2,
        llm_image_max_width=320,
        llm_cooldown_sec=0.0,
    )

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frames: list[VisualFrame] = []
    for i in range(4):
        fname = f"frame_{i+1:04d}.jpg"
        (frames_dir / fname).write_bytes(_jpeg_bytes((i * 50, 80, 140)))
        frames.append(
            VisualFrame(
                index=i + 1,
                frame_id=f"f{i+1}",
                filename=fname,
                timestamp_ms=1000 + i * 3500,
                wall_time="10:00:00",
                capture_mode="video",
                trigger="scene",
                target_label="video",
                width=320,
                height=180,
                dhash="0",
                diff_score=0.5,
                size_bytes=500,
            )
        )

    # Equidistant selector sanity check
    picked = select_batch_frames(frames, 0, 12000, max_frames=2)
    assert len(picked) == 2

    srt_blocks = []
    for idx in range(1, 13):
        srt_blocks.append(
            f"{idx}\n00:00:{idx:02d},000 --> 00:00:{idx:02d},700\nEnglish cue number {idx}\n"
        )
    source_srt = "\n".join(srt_blocks)

    translate_prompts: list[str] = []
    retry_done = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal retry_done
        payload = json.loads(request.content.decode("utf-8"))
        sys_txt = payload["messages"][0]["content"]
        if "summarize the scene" in sys_txt.lower():
            # Identify batch number from text
            user_txt = (
                payload["messages"][1]["content"]
                if isinstance(payload["messages"][1]["content"], str)
                else payload["messages"][1]["content"][0]["text"]
            )
            tag = "BRIEF_ONE" if "[1 |" in user_txt else "BRIEF_TWO"
            return httpx.Response(200, json={"choices": [{"message": {"content": f"{tag} context"}}]})

        user_txt = payload["messages"][1]["content"]
        translate_prompts.append(user_txt)
        parsed_cues = json.loads(user_txt.split("Cues to translate (preserve exact indices):\n", 1)[1])
        expected_ids = [c["index"] for c in parsed_cues]

        # Simulate malformed/missing cue on first attempt of Batch 1, then recover on retry
        if expected_ids[0] == 1 and not retry_done:
            retry_done = True
            bad_items = [{"index": idx, "text": f"ES {idx}"} for idx in expected_ids[:-1]]
            return httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps({"translations": bad_items})}}]}
            )

        good_items = [{"index": idx, "text": f"ES cue {idx}"} for idx in expected_ids]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps({"translations": good_items})}}]}
        )

    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    res = run_srt_translation_pipeline(
        client,
        cfg,
        source_srt,
        target_language="Spanish",
        frames=frames,
        frames_dir=frames_dir,
        include_visuals=True,
    )

    assert retry_done is True
    assert res.cue_count == 12
    assert res.batch_count == 2
    assert res.fallback_cues == 0
    assert res.used_frame_count >= 2
    # Batch 2 translate prompt receives ONLY S_2 ("BRIEF_TWO"), NOT S_1 ("BRIEF_ONE")
    assert "BRIEF_TWO context" in translate_prompts[-1]
    assert "BRIEF_ONE context" not in translate_prompts[-1]

    out_cues = parse_srt(res.srt_text)
    assert [c.index for c in out_cues] == list(range(1, 13))
    assert out_cues[0].start_ms == 1000
    assert out_cues[9].text == "ES cue 10"
    assert out_cues[11].text == "ES cue 12"


def test_api_phase2_endpoints_lazy_frames_and_whisper_unload(tmp_path: Path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")

    cfg = replace(
        load_settings(tmp_path),
        llm_auto_unload_whisper=True,
        llm_cooldown_sec=0.0,
    )
    dummy_whisper = _DummyWhisper()

    # Build a synthetic video switching colors mid-clip so lazy extraction finds keyframes
    clip_a = tmp_path / "a.mp4"
    clip_b = tmp_path / "b.mp4"
    media = tmp_path / "slides.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=320x180:d=1.2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1.2",
            "-shortest", str(clip_a),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=320x180:d=1.2",
            "-f", "lavfi", "-i", "sine=frequency=550:duration=1.2",
            "-shortest", str(clip_b),
        ],
        check=True,
        capture_output=True,
    )
    concat_file = tmp_path / "list.txt"
    concat_file.write_text(f"file '{clip_a}'\nfile '{clip_b}'\n", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(media),
        ],
        check=True,
        capture_output=True,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gemma-4-test"}]})
        payload = json.loads(request.content.decode("utf-8"))
        sys_txt = payload["messages"][0]["content"]
        if "summarize the scene" in sys_txt.lower():
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Slide scene brief."}}],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 22, "total_tokens": 202},
                    "timings": {"predicted_per_second": 42.5, "prompt_ms": 110.0, "predicted_ms": 510.0},
                },
            )
        if "precise subtitle translator" in sys_txt.lower():
            user_txt = payload["messages"][1]["content"]
            cues = json.loads(user_txt.split("Cues to translate (preserve exact indices):\n", 1)[1])
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": json.dumps({"translations": [{"index": c["index"], "text": f"FR {c['index']}"} for c in cues]})}}
                    ],
                    "usage": {"prompt_tokens": 240, "completion_tokens": 45, "total_tokens": 285},
                    "timings": {"predicted_per_second": 38.0, "prompt_ms": 95.0, "predicted_ms": 1180.0},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "# Session Summary\n- Confirmed API [[V1]]"}}],
                "usage": {"prompt_tokens": 310, "completion_tokens": 30, "total_tokens": 340},
                "timings": {"predicted_per_second": 35.0},
            },
        )

    mock_client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    app = create_app(cfg, engine=dummy_whisper, llm_client=mock_client)

    with TestClient(app) as client:
        # 1. Status endpoint
        st = client.get("/api/llm/status")
        assert st.status_code == 200
        assert st.json()["reachable"] is True

        # 2. Seed a session with 1 segment + 1 frame, test Notes generation + Whisper auto-unload + zip export
        cache = app.state.cache
        sess = cache.create_session(capture_mode="client", source_type="mic")
        sid = sess["session_id"]
        cache.append_segment(
            sid,
            TranscriptSegment(
                index=1, start_ms=1000, end_ms=2000, wall_time="10:00:01", source="mic", text="Hello team"
            ),
        )
        cache.save_session_frame(
            sid,
            _jpeg_bytes((40, 180, 90)),
            index=1,
            timestamp_ms=1200,
            capture_mode="client",
            trigger="manual",
            target_label="Screen",
            diff_score=0.4,
        )

        notes_start = client.post(
            f"/api/sessions/{sid}/notes",
            json={"preset": "summary", "include_visuals": True, "embed_images": True},
        )
        assert notes_start.status_code == 200
        llm_job_id = notes_start.json()["job_id"]

        final_job = None
        for _ in range(40):
            poll = client.get(f"/api/llm/jobs/{llm_job_id}").json()
            if poll["status"] in ("done", "error"):
                final_job = poll
                break
            time.sleep(0.05)

        assert final_job is not None and final_job["status"] == "done", final_job
        assert dummy_whisper.loaded is False  # Whisper unloaded cleanly since 0 live sessions active

        exp = client.get(f"/api/sessions/{sid}/notes/{final_job['result_id']}/export")
        assert exp.status_code == 200
        assert exp.headers["content-type"] == "application/zip"

        # Notes trace endpoint + summary verification
        assert final_job["has_trace"] is True
        assert final_job["result"]["has_trace"] is True
        assert final_job["result"]["trace_summary"]["prompt_tokens"] == 310
        notes_list = client.get(f"/api/sessions/{sid}/notes").json()["notes"]
        assert len(notes_list) == 1  # Traces stored cleanly outside *.json list glob

        nt_trace = client.get(f"/api/sessions/{sid}/notes/{final_job['result_id']}/trace")
        assert nt_trace.status_code == 200
        nt_data = nt_trace.json()
        assert len(nt_data["steps"]) == 1
        step0 = nt_data["steps"][0]
        assert step0["prompt_tokens"] == 310
        assert step0["completion_tokens"] == 30
        assert step0["attached_frames"] and step0["attached_frames"][0]["url"].startswith(
            f"/api/sessions/{sid}/frames/"
        )
        # Ensure heavy base64 data URLs are NOT serialized inside trace messages
        serialized = json.dumps(nt_data)
        assert "data:image/" not in serialized

        # 3. Generate SRT without upfront frames, confirm language + condition_on_previous_text=False + lazy frames
        srt_start = client.post("/api/srt/local", json={"path": str(media), "language": "en"})
        assert srt_start.status_code == 200
        srt_job_id = srt_start.json()["job_id"]

        srt_done = None
        for _ in range(60):
            poll = client.get(f"/api/srt/jobs/{srt_job_id}").json()
            if poll["status"] in ("done", "error"):
                srt_done = poll
                break
            time.sleep(0.05)

        assert srt_done is not None and srt_done["status"] == "done"
        assert srt_done["frame_count"] == 0  # Lazy: not extracted during basic SRT!
        assert dummy_whisper.last_kwargs.get("language") == "en"
        assert dummy_whisper.last_kwargs.get("condition_on_previous_text") is False

        tr_start = client.post(
            f"/api/srt/jobs/{srt_job_id}/translate",
            json={"target_language": "French", "include_visuals": True},
        )
        assert tr_start.status_code == 200
        tr_job_id = tr_start.json()["job_id"]

        tr_done = None
        for _ in range(60):
            poll = client.get(f"/api/llm/jobs/{tr_job_id}").json()
            if poll["status"] in ("done", "error"):
                tr_done = poll
                break
            time.sleep(0.05)

        assert tr_done is not None and tr_done["status"] == "done"
        assert tr_done["result"]["used_frame_count"] >= 1  # Lazy extraction ran automatically!
        dl = client.get(
            f"/api/srt/jobs/{srt_job_id}/translations/{tr_done['result_id']}/download"
        )
        assert dl.status_code == 200
        assert "FR 1" in dl.text

        # SRT Translation trace endpoint + summary + list isolation
        assert tr_done["has_trace"] is True
        assert tr_done["result"]["has_trace"] is True
        tr_list = client.get(f"/api/srt/jobs/{srt_job_id}/translations").json()["translations"]
        assert len(tr_list) == 1

        tr_trace = client.get(
            f"/api/srt/jobs/{srt_job_id}/translations/{tr_done['result_id']}/trace"
        )
        assert tr_trace.status_code == 200
        tr_data = tr_trace.json()
        assert len(tr_data["steps"]) == 2
        assert tr_data["summary"]["prompt_tokens"] == 180 + 240
        assert tr_data["summary"]["completion_tokens"] == 22 + 45
        assert tr_data["steps"][0]["attached_frames"][0]["url"].startswith(
            f"/api/srt/jobs/{srt_job_id}/frames/"
        )
        assert "data:image/" not in json.dumps(tr_data)

        # In-memory job trace endpoint also stays accessible
        job_trace = client.get(f"/api/llm/jobs/{tr_job_id}/trace")
        assert job_trace.status_code == 200
        assert job_trace.json()["summary"]["call_count"] == 2


def test_srt_translation_thermal_cooldown_and_cancel(tmp_path: Path):
    cfg = replace(load_settings(tmp_path), llm_srt_batch_size=2)
    srt_text = "\n".join(
        f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},600\nLine {i}\n"
        for i in range(1, 5)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        sys_txt = payload["messages"][0]["content"]
        if "summarize the scene" in sys_txt.lower():
            return httpx.Response(200, json={"choices": [{"message": {"content": "Scene brief."}}]})
        user_txt = payload["messages"][1]["content"]
        cues = json.loads(user_txt.split("Cues to translate (preserve exact indices):\n", 1)[1])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"translations": [{"index": c["index"], "text": f"ES {c['index']}"} for c in cues]}
                            )
                        }
                    }
                ]
            },
        )

    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    seen_msgs: list[str] = []
    res = run_srt_translation_pipeline(
        client,
        cfg,
        srt_text,
        target_language="Spanish",
        include_visuals=False,
        cooldown_every_n=1,
        cooldown_sec=0.05,
        on_progress=lambda _f, _d, _t, msg: seen_msgs.append(msg),
    )
    assert res.cue_count == 4
    assert any("Thermal cooldown" in m for m in seen_msgs)

    # Cancel during a long thermal cooldown exits quickly instead of blocking 10s
    cancel_ev = threading.Event()

    def _on_prog(_f, _d, _t, msg: str) -> None:
        if "Thermal cooldown" in msg:
            cancel_ev.set()

    t0 = time.monotonic()
    with pytest.raises(SrtTranslationCancelled):
        run_srt_translation_pipeline(
            client,
            cfg,
            srt_text,
            target_language="Spanish",
            include_visuals=False,
            cooldown_every_n=1,
            cooldown_sec=10.0,
            cancel_event=cancel_ev,
            on_progress=_on_prog,
        )
    assert (time.monotonic() - t0) < 2.0


def test_llm_trace_recorder_captures_sanitized_prompts_timings_and_errors(tmp_path: Path):
    cfg = load_settings(tmp_path)
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "model": "gemma-4-q4",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "<thought>internal</thought>\nClean Answer"},
                        }
                    ],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 12, "total_tokens": 512},
                    "timings": {"prompt_ms": 120.5, "predicted_ms": 340.2, "predicted_per_second": 35.3},
                },
            )
        return httpx.Response(503, text="Backend overloaded")

    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    recorder = LlmTraceRecorder(kind="notes", target_id="sess_demo", model_id="gemma-4-q4")

    out = client.chat_completion(
        [
            {"role": "system", "content": "Be concise."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect slide:"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
                ],
            },
        ],
        trace=recorder,
        trace_stage="chunk_1_notes",
        trace_label="Chunk 1/1 Notes",
        trace_meta={"frames": [{"alias": "V1", "filename": "f1.jpg", "clock": "00:00:05"}]},
    )
    assert out == "Clean Answer"

    with pytest.raises(LlmClientError):
        client.chat_completion(
            [{"role": "user", "content": "Trigger 503"}],
            trace=recorder,
            trace_stage="chunk_2_notes",
            trace_label="Chunk 2 Notes",
        )

    recorder.add_cooldown(1.5, reason="Thermal pause")
    data = recorder.to_dict()
    assert data["summary"]["call_count"] == 2
    assert data["summary"]["error_count"] == 1
    assert data["summary"]["prompt_tokens"] == 500
    assert data["summary"]["completion_tokens"] == 12
    assert data["summary"]["cooldown_ms"] == 1500.0
    assert data["summary"]["avg_tokens_per_sec"] == 35.3

    step1, step2 = data["steps"]
    assert step1["status"] == "ok"
    assert step1["raw_output"] == "<thought>internal</thought>\nClean Answer"
    assert step1["output"] == "Clean Answer"
    assert step1["attached_frames"][0]["filename"] == "f1.jpg"
    assert step1["temperature"] == pytest.approx(1.0)
    assert step1["top_p"] == pytest.approx(0.95)
    assert step1["top_k"] == 64
    assert step1["repeat_penalty"] == pytest.approx(1.1)
    assert "data:image/" not in json.dumps(step1)
    assert step2["status"] == "error"
    assert "503" in (step2["error"] or "")


def test_gemma_sampler_strict_endpoint_fallback(tmp_path: Path):
    cfg = load_settings(tmp_path)
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen.append(payload)
        if "repeat_penalty" in payload or "top_k" in payload:
            return httpx.Response(422, json={"error": "unsupported sampler param"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    out = client.chat_completion([{"role": "user", "content": "hi"}], disable_thinking=False)
    assert out == "OK"
    assert len(seen) == 3
    assert "repeat_penalty" in seen[0] and "top_k" in seen[0]
    assert "repeat_penalty" not in seen[1] and "top_k" in seen[1]
    assert "repeat_penalty" not in seen[2] and "top_k" not in seen[2]
    assert seen[2]["temperature"] == pytest.approx(1.0)
    assert seen[2]["top_p"] == pytest.approx(0.95)


def test_notes_single_file_html_export_with_base64_images(tmp_path: Path):
    import base64

    cfg = replace(load_settings(tmp_path), llm_auto_unload_whisper=False)
    cache = CacheManager(cfg)
    meta = cache.create_session(capture_mode="client", source_type="mic")
    sid = meta["session_id"]

    jpg_bytes = _jpeg_bytes((40, 120, 210))
    frame, _sig = cache.save_session_frame(
        sid,
        jpg_bytes,
        index=1,
        timestamp_ms=42000,
        capture_mode="client",
        trigger="manual",
        target_label="Meeting Tab",
        diff_score=0.5,
    )
    saved_img_bytes = cache.get_session_frame_path(sid, frame.filename).read_bytes()

    md = (
        "# Architecture <script>alert(1)</script> Notes\n\n"
        "* **Pipeline:**\n"
        "    1. Capture ability ($A$), delta ($\\pm$ variation), and math $\\text{M}_{t+1}$ with *italic* `code_val` (costs $50 to $80)\n"
        f"       ![Visual Cue at 00:00:42](frames/{frame.filename})\n"
        "    2. Compute ratio $\\frac{a}{b}$ and review ![Visual Cue at 00:01:00](frames/does_not_exist.jpg)\n\n"
        "$$\n"
        "\\sum_{i=1}^n x_i\n"
        "$$\n\n"
        "| Metric | Value |\n"
        "| :--- | ---: |\n"
        "| Threshold | **0.75** |\n"
    )
    saved = cache.save_session_note(
        sid,
        preset="summary",
        custom_instruction="SECRET_MANUAL_INSTRUCTION_DO_NOT_SHOW",
        markdown=md,
        referenced_frames=[frame.filename],
        include_visuals=True,
        embed_images=True,
        consolidated=False,
        chunk_count=1,
        model_id="gemma-4-26b",
    )

    html_doc = cache.export_session_note_html(sid, saved["note_id"])
    b64_expected = base64.b64encode(saved_img_bytes).decode("ascii")
    assert f"data:image/jpeg;base64,{b64_expected}" in html_doc
    assert "1 Visual Cue" in html_doc
    assert "SECRET_MANUAL_INSTRUCTION_DO_NOT_SHOW" not in html_doc
    assert "theme-toggle-btn" in html_doc and "icon-sun" in html_doc and "icon-moon" in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "<script>alert(1)</script>" not in html_doc
    assert '<span class="math-inline"><var>A</var></span>' in html_doc
    assert '<span class="math-inline">±</span> variation' in html_doc
    assert '<span class="math-text">M</span><sub><var>t</var>+1</sub>' in html_doc
    assert 'class="math-frac"' in html_doc
    assert 'class="math-block"' in html_doc and "∑<sub><var>i</var>=1</sub><sup><var>n</var></sup>" in html_doc
    assert "costs $50 to $80" in html_doc
    assert "<em>t+1" not in html_doc
    assert "<em>italic</em>" in html_doc
    assert "<code>code_val</code>" in html_doc
    assert "<ol>" in html_doc and "<ul>" in html_doc
    assert "<table>" in html_doc and '<td style="text-align:right"><strong>0.75</strong></td>' in html_doc
    assert "[Missing visual cue: does_not_exist.jpg]" in html_doc

    # API endpoint verification (?fmt=html vs default auto zip)
    app = create_app(cfg, engine=_DummyWhisper())
    with TestClient(app) as client:
        html_resp = client.get(
            f"/api/sessions/{sid}/notes/{saved['note_id']}/export?fmt=html"
        )
        assert html_resp.status_code == 200
        assert "text/html" in html_resp.headers["content-type"]
        assert f"notes_{sid}.html" in html_resp.headers["content-disposition"]
        assert f"data:image/jpeg;base64,{b64_expected}" in html_resp.text

        zip_resp = client.get(f"/api/sessions/{sid}/notes/{saved['note_id']}/export")
        assert zip_resp.status_code == 200
        assert zip_resp.headers["content-type"] == "application/zip"
