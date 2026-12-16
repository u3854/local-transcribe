"""Chronological timeline assembly and token-budgeted chunking for text + visual cues."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from local_transcribe.storage.cache import TranscriptSegment, format_ms_clock
from local_transcribe.visual.frames import VisualFrame

EventKind = Literal["segment", "frame"]


@dataclass(frozen=True)
class ChronoEvent:
    """Single item in a chronological timeline of transcript utterances and captured frames."""

    kind: EventKind
    timestamp_ms: int
    order: int
    segment: TranscriptSegment | None = None
    frame: VisualFrame | None = None


@dataclass
class FrameAlias:
    """Short alias (e.g., `V1`) mapped deterministically back to a stored frame file."""

    alias: str
    frame: VisualFrame

    @property
    def clock(self) -> str:
        return format_ms_clock(self.frame.timestamp_ms)


@dataclass
class NoteChunk:
    """Single LLM input chunk containing interleaved text segments and budgeted frames."""

    chunk_index: int
    start_ms: int
    end_ms: int
    events: list[ChronoEvent] = field(default_factory=list)
    frame_aliases: list[FrameAlias] = field(default_factory=list)
    estimated_text_tokens: int = 0
    estimated_image_tokens: int = 0

    @property
    def estimated_total_tokens(self) -> int:
        return self.estimated_text_tokens + self.estimated_image_tokens

    def alias_for_frame_id(self, frame_id: str) -> str | None:
        for fa in self.frame_aliases:
            if fa.frame.frame_id == frame_id:
                return fa.alias
        return None


def estimate_tokens(text: str) -> int:
    """Conservative ~3.0 chars/token estimator suitable for mixed speech, timestamps, and CJK."""
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)


def format_segment_line(seg: TranscriptSegment) -> str:
    """Render one transcript segment with elapsed clock prefix."""
    return f"[{format_ms_clock(seg.start_ms)}] {seg.text.strip()}"


def merge_chronological_timeline(
    segments: list[TranscriptSegment],
    frames: list[VisualFrame],
) -> list[ChronoEvent]:
    """Merge segments and visual frames into strict chronological order."""
    events: list[ChronoEvent] = []
    for idx, seg in enumerate(segments):
        events.append(
            ChronoEvent(
                kind="segment",
                timestamp_ms=max(0, int(seg.start_ms)),
                order=idx,
                segment=seg,
            )
        )
    base_order = len(segments)
    for idx, frame in enumerate(frames):
        events.append(
            ChronoEvent(
                kind="frame",
                timestamp_ms=max(0, int(frame.timestamp_ms)),
                order=base_order + idx,
                frame=frame,
            )
        )
    events.sort(key=lambda e: (e.timestamp_ms, 0 if e.kind == "segment" else 1, e.order))
    return events


def _select_representative_frames(
    candidates: list[VisualFrame],
    max_keep: int,
) -> list[VisualFrame]:
    """Pick up to `max_keep` chronological frames, prioritizing manual grabs then equidistant spacing."""
    if max_keep <= 0 or not candidates:
        return []
    if len(candidates) <= max_keep:
        return list(candidates)

    manual_indices = [i for i, f in enumerate(candidates) if f.trigger == "manual"]
    if len(manual_indices) >= max_keep:
        if len(manual_indices) == max_keep:
            chosen_indices = set(manual_indices)
        else:
            step = len(manual_indices) / float(max_keep)
            chosen_indices = {
                manual_indices[min(len(manual_indices) - 1, int(k * step + step * 0.5))]
                for k in range(max_keep)
            }
    else:
        chosen_indices = set(manual_indices)

    remaining_slots = max_keep - len(chosen_indices)
    if remaining_slots > 0:
        other_indices = [i for i in range(len(candidates)) if i not in chosen_indices]
        if len(other_indices) <= remaining_slots:
            chosen_indices.update(other_indices)
        else:
            step = len(other_indices) / float(remaining_slots)
            for k in range(remaining_slots):
                pick_pos = min(len(other_indices) - 1, int(k * step + step * 0.5))
                chosen_indices.add(other_indices[pick_pos])

    return [candidates[i] for i in sorted(chosen_indices)]


def _split_oversized_segment(
    seg: TranscriptSegment,
    max_text_tokens: int,
) -> list[TranscriptSegment]:
    """Split a single huge segment so one chunk never overflows the token budget."""
    words = seg.text.split()
    if not words:
        return [seg]
    parts: list[TranscriptSegment] = []
    current_words: list[str] = []
    prefix_tokens = 8  # "[HH:MM:SS] " overhead
    for word in words:
        candidate = " ".join([*current_words, word])
        if current_words and estimate_tokens(candidate) + prefix_tokens > max_text_tokens:
            parts.append(
                TranscriptSegment(
                    index=seg.index,
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    wall_time=seg.wall_time,
                    source=seg.source,
                    text=" ".join(current_words),
                )
            )
            current_words = [word]
        else:
            current_words.append(word)
    if current_words:
        parts.append(
            TranscriptSegment(
                index=seg.index,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                wall_time=seg.wall_time,
                source=seg.source,
                text=" ".join(current_words),
            )
        )
    return parts


def build_note_chunks(
    segments: list[TranscriptSegment],
    frames: list[VisualFrame],
    *,
    context_tokens: int = 16384,
    reserved_output_tokens: int = 2048,
    prompt_overhead_tokens: int = 900,
    carryover_budget_tokens: int = 350,
    tokens_per_image: int = 900,
    max_images_per_chunk: int = 5,
    include_visuals: bool = True,
) -> list[NoteChunk]:
    """Partition chronological segments and frames into context-safe LLM chunks.

    Dense clusters of screenshots never fragment coherent text into tiny stubs: any excess
    frames inside a text chunk's time span are sub-sampled equidistantly (manual grabs first)
    so total estimated input + output tokens remain within `context_tokens`.
    """
    if not segments and (not include_visuals or not frames):
        return []

    budget_total = max(
        1024,
        context_tokens - reserved_output_tokens - prompt_overhead_tokens - carryover_budget_tokens,
    )
    active_frames = frames if (include_visuals and max_images_per_chunk > 0) else []
    max_text_only = max(512, budget_total - (tokens_per_image if active_frames else 0))

    normalized_segments: list[TranscriptSegment] = []
    for seg in segments:
        if not seg.text.strip():
            continue
        if estimate_tokens(format_segment_line(seg)) > max_text_only:
            normalized_segments.extend(_split_oversized_segment(seg, max_text_only))
        else:
            normalized_segments.append(seg)

    timeline = merge_chronological_timeline(normalized_segments, active_frames)
    if not timeline:
        return []

    chunks: list[NoteChunk] = []
    cur_events: list[ChronoEvent] = []
    cur_frames: list[VisualFrame] = []
    cur_text_tokens = 0

    def _effective_image_slots(text_tok: int, candidate_count: int) -> int:
        if not include_visuals or max_images_per_chunk <= 0 or candidate_count <= 0:
            return 0
        remaining_for_images = max(0, budget_total - text_tok)
        by_budget = remaining_for_images // max(1, tokens_per_image)
        return min(max_images_per_chunk, candidate_count, by_budget)

    def _flush() -> None:
        nonlocal cur_events, cur_frames, cur_text_tokens
        if not cur_events:
            return
        allowed_imgs = _effective_image_slots(cur_text_tokens, len(cur_frames))
        kept_frames = _select_representative_frames(cur_frames, allowed_imgs)
        kept_ids = {f.frame_id for f in kept_frames}

        aliases = [
            FrameAlias(alias=f"V{i}", frame=f) for i, f in enumerate(kept_frames, start=1)
        ]
        filtered_events = [
            ev
            for ev in cur_events
            if ev.kind == "segment" or (ev.frame is not None and ev.frame.frame_id in kept_ids)
        ]
        # Add small marker-text cost (~16 tokens/frame label)
        marker_tokens = len(kept_frames) * 16
        start_ms = filtered_events[0].timestamp_ms if filtered_events else cur_events[0].timestamp_ms
        end_ms = filtered_events[-1].timestamp_ms if filtered_events else cur_events[-1].timestamp_ms
        chunks.append(
            NoteChunk(
                chunk_index=len(chunks) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                events=filtered_events,
                frame_aliases=aliases,
                estimated_text_tokens=cur_text_tokens + marker_tokens,
                estimated_image_tokens=len(kept_frames) * tokens_per_image,
            )
        )
        cur_events = []
        cur_frames = []
        cur_text_tokens = 0

    for ev in timeline:
        if ev.kind == "segment" and ev.segment is not None:
            seg_tok = estimate_tokens(format_segment_line(ev.segment)) + 2
            # Reserve room for captured frames (up to max_images_per_chunk) so manual grabs aren't crowded out
            reserved_imgs = (
                min(len(cur_frames), max_images_per_chunk) * tokens_per_image
                if (cur_frames and include_visuals and max_images_per_chunk > 0)
                else 0
            )
            if cur_events and (cur_text_tokens + seg_tok + reserved_imgs > budget_total):
                _flush()
            cur_events.append(ev)
            cur_text_tokens += seg_tok
        elif ev.kind == "frame" and ev.frame is not None:
            cur_events.append(ev)
            cur_frames.append(ev.frame)

    _flush()
    return chunks
