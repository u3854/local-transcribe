"""Unit tests for visual frame signatures, change detection, and deduplication."""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

from local_transcribe.visual.frames import (
    compute_signature,
    deduplicate_frames_in_dir,
    delete_frame_file,
    is_significant_change,
    normalize_jpeg,
    read_frame_records,
    save_frame_bytes,
)


def _make_slide_bytes(bg: tuple[int, int, int], box_color: tuple[int, int, int] | None = None, jitter: int = 0) -> bytes:
    img = Image.new("RGB", (320, 180), color=(bg[0] + jitter, bg[1], bg[2]))
    if box_color is not None:
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 30, 260, 140], fill=box_color)
        draw.rectangle([60, 50, 160, 90], fill=(255, 255, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_change_detection_and_interval_dedupe() -> None:
    slide1 = _make_slide_bytes((20, 30, 40), (80, 120, 200))
    slide1_jitter = _make_slide_bytes((20, 30, 40), (80, 120, 200), jitter=3)
    slide2 = _make_slide_bytes((220, 220, 230), (20, 140, 80))

    sig1 = compute_signature(slide1)
    sig1_j = compute_signature(slide1_jitter)
    sig2 = compute_signature(slide2)

    changed_same, diff_same = is_significant_change(sig1, sig1_j, mode="change")
    assert changed_same is False
    assert diff_same < 0.05

    changed_next, diff_next = is_significant_change(sig1, sig2, mode="change")
    assert changed_next is True
    assert diff_next > 0.2

    interval_dup, _ = is_significant_change(sig1, sig1_j, mode="interval")
    assert interval_dup is False

    interval_new, _ = is_significant_change(sig1, sig2, mode="interval")
    assert interval_new is True


def test_normalize_save_delete_and_dedupe(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    wide_img = Image.new("RGB", (2000, 1000), color=(50, 100, 150))
    buf = BytesIO()
    wide_img.save(buf, format="PNG")
    jpeg_bytes, w, h = normalize_jpeg(buf.getvalue(), max_width=1000, quality=80)
    assert w == 1000
    assert h == 500
    assert jpeg_bytes[:2] == b"\xff\xd8"

    s1 = _make_slide_bytes((15, 20, 30), (10, 150, 220))
    s2 = _make_slide_bytes((230, 230, 230), (200, 50, 50))

    r1, _ = save_frame_bytes(frames_dir, s1, index=1, timestamp_ms=500, capture_mode="server", trigger="interval", target_label="Zoom")
    # Identical auto frame saved via interval
    r2, _ = save_frame_bytes(frames_dir, s1, index=2, timestamp_ms=1500, capture_mode="server", trigger="interval", target_label="Zoom")
    # Identical manual frame must be preserved by dedupe
    r3, _ = save_frame_bytes(frames_dir, s1, index=3, timestamp_ms=2500, capture_mode="server", trigger="manual", target_label="Zoom")
    # Distinct slide frame
    r4, _ = save_frame_bytes(frames_dir, s2, index=4, timestamp_ms=4000, capture_mode="server", trigger="change", target_label="Zoom")

    assert len(read_frame_records(frames_dir)) == 4

    dedupe_res = deduplicate_frames_in_dir(frames_dir, keep_manual=True)
    assert dedupe_res["before"] == 4
    assert dedupe_res["removed"] == 1
    assert dedupe_res["after"] == 3
    remaining_names = [f["filename"] for f in dedupe_res["frames"]]
    assert r1.filename in remaining_names
    assert r2.filename not in remaining_names
    assert r3.filename in remaining_names
    assert r4.filename in remaining_names

    assert delete_frame_file(frames_dir, r3.filename) is True
    assert len(read_frame_records(frames_dir)) == 2
