"""Visual frame normalization, perceptual change detection, and deduplication."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps

FrameTrigger = Literal["manual", "change", "interval", "scene"]


@dataclass
class VisualFrame:
    """Metadata for a captured keyframe stored in `./.cache/`."""

    index: int
    frame_id: str
    filename: str
    timestamp_ms: int
    wall_time: str
    capture_mode: str
    trigger: FrameTrigger
    target_label: str
    width: int
    height: int
    dhash: str
    diff_score: float
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FrameSignature:
    """Compact perceptual representation for fast change & duplicate detection."""

    dhash: str
    grid: np.ndarray  # (36, 64) uint8 grayscale


def compute_signature(image_bytes: bytes) -> FrameSignature:
    """Compute a 64-bit dHash and 64x36 grayscale grid from encoded image bytes."""
    with Image.open(BytesIO(image_bytes)) as raw:
        gray = ImageOps.exif_transpose(raw).convert("L")
        grid_img = gray.resize((64, 36), Image.Resampling.BILINEAR)
        grid = np.asarray(grid_img, dtype=np.uint8)

        dhash_img = gray.resize((9, 8), Image.Resampling.BILINEAR)
        arr = np.asarray(dhash_img, dtype=np.int16)

    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return FrameSignature(dhash=f"{bits:016x}", grid=grid)


def dhash_distance(hash_a: str, hash_b: str) -> int:
    """Hamming distance between two 16-hex-char 64-bit dHashes."""
    if not hash_a or not hash_b:
        return 64
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def compare_signatures(
    prev: FrameSignature,
    curr: FrameSignature,
    *,
    pixel_noise_floor: int = 14,
) -> tuple[float, int]:
    """Return `(cell_diff_ratio, dhash_hamming_distance)` between two frames."""
    abs_diff = np.abs(curr.grid.astype(np.int16) - prev.grid.astype(np.int16))
    diff_ratio = float(np.mean(abs_diff > pixel_noise_floor))
    hamming = dhash_distance(prev.dhash, curr.dhash)
    return round(diff_ratio, 4), hamming


def is_significant_change(
    prev: FrameSignature | None,
    curr: FrameSignature,
    *,
    change_threshold: float = 0.05,
    max_dup_distance: int = 4,
    mode: Literal["change", "interval"] = "change",
) -> tuple[bool, float]:
    """Decide whether `curr` should be persisted relative to `prev`."""
    if prev is None:
        return True, 1.0

    diff_ratio, hamming = compare_signatures(prev, curr)
    if mode == "interval":
        # Interval mode still rejects near-identical consecutive frames
        is_dup = hamming <= max_dup_distance and diff_ratio < max(0.015, change_threshold * 0.5)
        return (not is_dup), diff_ratio

    changed = diff_ratio >= change_threshold or hamming > (max_dup_distance * 2)
    return changed, diff_ratio


def normalize_jpeg(
    image_bytes: bytes,
    *,
    max_width: int = 1280,
    quality: int = 82,
) -> tuple[bytes, int, int]:
    """Decode an image, cap width cleanly, and return baseline JPEG bytes + dimensions."""
    with Image.open(BytesIO(image_bytes)) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        if max_width > 0 and img.width > max_width:
            new_height = max(1, round(img.height * (max_width / img.width)))
            img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)

        width, height = img.size
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), width, height


def read_frame_records(frames_dir: Path) -> list[VisualFrame]:
    """Read `frames.jsonl` inside a session or job frames directory."""
    jsonl_path = frames_dir / "frames.jsonl"
    if not jsonl_path.is_file():
        return []
    records: list[VisualFrame] = []
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        data = json.loads(raw)
        records.append(VisualFrame(**data))
    return records


def write_frame_records(frames_dir: Path, records: list[VisualFrame]) -> None:
    """Atomically rewrite `frames.jsonl` with updated records."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = frames_dir / "frames.jsonl"
    content = "".join(
        json.dumps(r.to_dict(), ensure_ascii=False) + "\n" for r in records
    )
    jsonl_path.write_text(content, encoding="utf-8")


def append_frame_record(frames_dir: Path, record: VisualFrame) -> None:
    """Append a single VisualFrame record to `frames.jsonl`."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = frames_dir / "frames.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def save_frame_bytes(
    frames_dir: Path,
    image_bytes: bytes,
    *,
    index: int,
    timestamp_ms: int,
    capture_mode: str,
    trigger: FrameTrigger,
    target_label: str,
    max_width: int = 1280,
    jpeg_quality: int = 82,
    diff_score: float = 1.0,
    signature: FrameSignature | None = None,
) -> tuple[VisualFrame, FrameSignature]:
    """Normalize, write JPEG + JSONL metadata, and return `(VisualFrame, FrameSignature)`."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    jpeg_bytes, width, height = normalize_jpeg(
        image_bytes,
        max_width=max_width,
        quality=jpeg_quality,
    )
    sig = signature or compute_signature(jpeg_bytes)

    frame_id = f"f_{index:04d}_{uuid.uuid4().hex[:6]}"
    filename = f"frame_{index:04d}_{max(0, int(timestamp_ms))}ms.jpg"
    out_path = frames_dir / filename
    out_path.write_bytes(jpeg_bytes)

    record = VisualFrame(
        index=index,
        frame_id=frame_id,
        filename=filename,
        timestamp_ms=max(0, int(timestamp_ms)),
        wall_time=datetime.now().strftime("%H:%M:%S"),
        capture_mode=capture_mode,
        trigger=trigger,
        target_label=target_label,
        width=width,
        height=height,
        dhash=sig.dhash,
        diff_score=round(float(diff_score), 4),
        size_bytes=len(jpeg_bytes),
    )
    append_frame_record(frames_dir, record)
    return record, sig


def delete_frame_file(frames_dir: Path, filename: str) -> bool:
    """Remove a frame image and drop its metadata entry from `frames.jsonl`."""
    safe_name = Path(filename).name
    records = read_frame_records(frames_dir)
    kept = [r for r in records if r.filename != safe_name]
    removed = len(kept) != len(records)
    file_path = frames_dir / safe_name
    if file_path.is_file():
        file_path.unlink(missing_ok=True)
        removed = True
    if removed:
        write_frame_records(frames_dir, kept)
    return removed


def deduplicate_frames_in_dir(
    frames_dir: Path,
    *,
    change_threshold: float = 0.05,
    max_dup_distance: int = 4,
    keep_manual: bool = True,
) -> dict[str, Any]:
    """Remove near-duplicate consecutive frames in `frames_dir`, preserving manual grabs."""
    records = read_frame_records(frames_dir)
    if not records:
        return {"before": 0, "after": 0, "removed": 0, "removed_bytes": 0, "frames": []}

    kept: list[VisualFrame] = []
    prev_sig: FrameSignature | None = None
    removed_count = 0
    removed_bytes = 0
    dup_diff_cap = max(0.015, change_threshold * 0.5)

    for rec in records:
        fpath = frames_dir / Path(rec.filename).name
        if not fpath.is_file():
            removed_count += 1
            continue

        sig = compute_signature(fpath.read_bytes())
        is_manual = rec.trigger == "manual"
        if prev_sig is None or (keep_manual and is_manual):
            kept.append(rec)
            prev_sig = sig
            continue

        diff_ratio, hamming = compare_signatures(prev_sig, sig)
        if hamming <= max_dup_distance and diff_ratio < dup_diff_cap:
            removed_count += 1
            removed_bytes += fpath.stat().st_size
            fpath.unlink(missing_ok=True)
        else:
            kept.append(rec)
            prev_sig = sig

    if removed_count > 0:
        write_frame_records(frames_dir, kept)

    return {
        "before": len(records),
        "after": len(kept),
        "removed": removed_count,
        "removed_bytes": removed_bytes,
        "frames": [r.to_dict() for r in kept],
    }
