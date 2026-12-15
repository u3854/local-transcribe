"""Tests for unified CacheManager, session persistence, and exports."""

from io import BytesIO
from pathlib import Path
import zipfile

from PIL import Image

from local_transcribe.config import load_settings
from local_transcribe.storage.cache import CacheManager, TranscriptSegment


def test_session_export_timestamps_and_cache_clear(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_TRANSCRIBE_CACHE_DIR", str(tmp_path / ".cache"))
    settings = load_settings(project_root=tmp_path)
    cache = CacheManager(settings)

    s1 = cache.create_session(capture_mode="client", source_type="mic")
    s2 = cache.create_session(capture_mode="server", source_type="both")
    sid1 = s1["session_id"]
    sid2 = s2["session_id"]

    cache.append_segment(
        sid1,
        TranscriptSegment(
            index=1,
            start_ms=0,
            end_ms=1400,
            wall_time="13:00:00",
            source="client:mic",
            text="Hello world.",
        ),
    )
    cache.append_segment(
        sid1,
        TranscriptSegment(
            index=2,
            start_ms=2000,
            end_ms=3500,
            wall_time="13:00:02",
            source="client:mic",
            text="Testing export.",
        ),
    )

    plain = cache.export_session(sid1, fmt="txt", include_timestamps=False)
    assert plain == "Hello world.\nTesting export.\n"

    with_ts = cache.export_session(sid1, fmt="txt", include_timestamps=True)
    assert "[13:00:00] Hello world." in with_ts
    assert "[13:00:02] Testing export." in with_ts

    srt = cache.export_session(sid1, fmt="srt")
    assert "00:00:00,000 --> 00:00:01,400" in srt
    assert "00:00:02,000 --> 00:00:03,500" in srt

    # Markdown without frames returns plain markdown
    md_plain = cache.export_session(sid1, fmt="md")
    assert md_plain.startswith("# Transcript")
    assert "![" not in md_plain

    # Add a visual frame at 1000 ms (between segment 1 @ 0ms and segment 2 @ 2000ms)
    img = Image.new("RGB", (120, 80), color=(30, 90, 180))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    frame_rec, _ = cache.save_session_frame(
        sid1,
        buf.getvalue(),
        index=1,
        timestamp_ms=1000,
        capture_mode="server",
        trigger="manual",
        target_label="Zoom",
    )

    md_with_frame = cache.export_session(sid1, fmt="md")
    pos_s1 = md_with_frame.index("Hello world.")
    pos_img = md_with_frame.index(f"(frames/{frame_rec.filename})")
    pos_s2 = md_with_frame.index("Testing export.")
    assert pos_s1 < pos_img < pos_s2

    zip_bytes = cache.export_session_zip(sid1, include_timestamps=False)
    with zipfile.ZipFile(BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "transcript.md" in names
        assert "frames/frames.jsonl" in names
        assert f"frames/{frame_rec.filename}" in names
        assert f"frames/{frame_rec.filename}" in zf.read("transcript.md").decode("utf-8")

    # Add dummy upload & job files
    (settings.uploads_dir / "sample.mp4").write_bytes(b"123456")
    job_dir = settings.jobs_dir / "job1"
    job_dir.mkdir(parents=True)
    (job_dir / "output.srt").write_text("dummy", encoding="utf-8")

    stats = cache.get_cache_stats()
    assert stats["buckets"]["uploads"]["items"] == 1
    assert stats["buckets"]["jobs"]["items"] == 1
    assert stats["buckets"]["sessions"]["items"] == 2

    # Clear uploads_and_jobs only
    res = cache.clear_cache("uploads_and_jobs")
    assert res["removed_items"] == 2
    assert len(cache.list_sessions()) == 2

    # Clear all while protecting active sid2
    res_all = cache.clear_cache("all", exclude_session_id=sid2)
    assert res_all["removed_items"] == 1
    remaining = cache.list_sessions()
    assert [s["session_id"] for s in remaining] == [sid2]
