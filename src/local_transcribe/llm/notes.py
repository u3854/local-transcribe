"""Serial rolling-context Markdown notes and summary pipeline for transcripts + visual cues."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from local_transcribe.config import Settings
from local_transcribe.llm.chunker import (
    NoteChunk,
    build_note_chunks,
    estimate_tokens,
    format_segment_line,
)
from local_transcribe.llm.client import (
    LlmTraceRecorder,
    OpenAICompatClient,
    cooperative_cooldown,
    encode_image_data_url,
)
from local_transcribe.storage.cache import TranscriptSegment, format_ms_clock
from local_transcribe.visual.frames import VisualFrame

NOTE_PRESETS: dict[str, dict[str, str]] = {
    "detailed": {
        "label": "Detailed Structured Notes",
        "instruction": (
            "Create thorough, well-structured Markdown notes covering every topic, explanation, "
            "example, and technical detail discussed. Group related points under clear headings."
        ),
    },
    "class_notes": {
        "label": "Class / Study Notes",
        "instruction": (
            "Create comprehensive study notes covering all concepts, definitions, workflows, "
            "and explanations taught in order. Skip casual banter, greetings, or brief recap."
        ),
    },
    "summary": {
        "label": "Executive Summary & Updates",
        "instruction": (
            "Summarize the main objectives, key updates, important findings, and outcomes "
            "concisely using crisp headings and bullet points."
        ),
    },
    "actions": {
        "label": "Action Items & Decisions",
        "instruction": (
            "Extract all concrete action items (include owner and timeline only if explicitly stated), "
            "decisions agreed upon, and unresolved open questions."
        ),
    },
}

_MARKER_RE = re.compile(
    r"!\[[^\]]*\]\((?:\[\[?)?(V\d+)(?:\]\]?)?\)|\[\[?(V\d+)\]?\]"
)
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_LIST_LINE_RE = re.compile(r"^(\s*)((?:[-*+]|\d+\.)\s+)(.*)$")


class PipelineCancelled(RuntimeError):
    """Raised when a running LLM pipeline is cancelled cooperatively."""


@dataclass
class NotesPipelineResult:
    markdown: str
    chunk_count: int
    referenced_frames: list[str] = field(default_factory=list)
    chunk_summaries: list[str] = field(default_factory=list)
    consolidated: bool = False
    trace_summary: dict[str, Any] | None = None


def resolve_instruction(preset: str, custom_instruction: str) -> str:
    """Resolve user instruction from preset + optional custom prompt."""
    custom = (custom_instruction or "").strip()
    preset_info = NOTE_PRESETS.get(preset)
    if preset == "custom":
        return custom or NOTE_PRESETS["detailed"]["instruction"]
    base = preset_info["instruction"] if preset_info else NOTE_PRESETS["detailed"]["instruction"]
    if custom:
        return f"{base}\nAdditional user requirement: {custom}"
    return base


def resolve_visual_markers(
    markdown_text: str,
    alias_lookup: dict[str, VisualFrame],
    *,
    embed_images: bool,
) -> tuple[str, list[str]]:
    """Replace `[[V#]]` markers cleanly preserving list indentation and avoiding mid-sentence splits."""
    referenced: list[str] = []
    embedded_once: set[str] = set()
    valid_paths = {f"frames/{frame.filename}": frame.filename for frame in alias_lookup.values()}

    # Strip any fabricated Markdown image links before line-by-line marker resolution
    def _validate_md_image(match: re.Match[str]) -> str:
        url = match.group(2).strip()
        if url in valid_paths:
            if not embed_images:
                return ""
            fname = valid_paths[url]
            if fname not in referenced:
                referenced.append(fname)
            return match.group(0)
        # Keep genuine [[V#]] / [V#] image wrappers for line resolution below
        inner_marker = re.match(r"^(?:\[\[?)?(V\d+)(?:\]\]?)?$", url)
        if inner_marker:
            return match.group(0)
        return ""

    preprocessed = _MD_IMAGE_RE.sub(_validate_md_image, markdown_text)
    out_lines: list[str] = []

    for line in preprocessed.replace("\r\n", "\n").splitlines():
        matches = list(_MARKER_RE.finditer(line))
        if not matches:
            out_lines.append(line)
            continue

        list_match = _LIST_LINE_RE.match(line)
        if list_match:
            block_indent = " " * (len(list_match.group(1)) + len(list_match.group(2)))
        else:
            lead_len = len(line) - len(line.lstrip(" "))
            block_indent = " " * lead_len

        pending_images: list[str] = []

        def _inline_sub(m: re.Match[str]) -> str:
            alias = m.group(1) or m.group(2)
            frame = alias_lookup.get(alias)
            if frame is None or not embed_images:
                return ""
            rel_path = f"frames/{frame.filename}"
            if frame.filename not in referenced:
                referenced.append(frame.filename)
            clock = format_ms_clock(frame.timestamp_ms)
            if frame.filename not in embedded_once:
                embedded_once.add(frame.filename)
                pending_images.append(f"{block_indent}![Visual Cue at {clock}]({rel_path})")
            # Leave a readable inline reference if surrounded by prose/parentheses
            before = line[: m.start()].strip()
            after = line[m.end() :].strip()
            if before and after:
                return f"Visual Cue at {clock}"
            return ""

        cleaned_line = _MARKER_RE.sub(_inline_sub, line).rstrip()
        cleaned_line = re.sub(r"\s{2,}(?=[:.,;)])", "", cleaned_line)
        # Keep empty placeholder lines out unless list prefix had text
        text_only = cleaned_line.strip()
        if list_match:
            prefix_only = (list_match.group(1) + list_match.group(2)).strip()
            if text_only and text_only != prefix_only:
                out_lines.append(cleaned_line)
        elif text_only:
            out_lines.append(cleaned_line)

        for img_md in pending_images:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            out_lines.append(img_md)
            out_lines.append("")

    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    return cleaned, referenced


def _build_chunk_messages(
    chunk: NoteChunk,
    *,
    total_chunks: int,
    instruction: str,
    prior_summary: str,
    frames_dir: Path | None,
    include_visuals: bool,
    embed_images: bool,
    settings: Settings,
) -> tuple[list[dict[str, Any]], bool, list[dict[str, Any]]]:
    """Build chronological OpenAI chat messages for a single chunk."""
    has_attached_images = bool(
        include_visuals
        and frames_dir is not None
        and chunk.frame_aliases
    )

    rules = [
        "You produce accurate, well-structured Markdown notes from a transcript.",
        "STRICT GROUNDING: Use ONLY facts, names, technical terms, numbers, and decisions explicitly present in the transcript text or clearly visible in attached Visual Cues. Ignore obvious ASR audio noise/nonsense words (such as random non-sequitur repetitions or stray foreign characters) rather than treating them as project names.",
        "Do NOT invent or extrapolate anything that is not directly supported. If speech is ambiguous or incomplete, omit or mark [unclear].",
        f"User Goal / Formatting Instruction: {instruction}",
    ]
    if total_chunks > 1 and chunk.chunk_index > 1:
        rules.append(
            "This is a continuation chunk. Use the Prior Context Summary only to keep terminology and pronouns consistent; do NOT repeat topics already summarized there."
        )

    if has_attached_images:
        if embed_images:
            rules.append(
                "EMBED VISUAL MARKERS: Attached screenshots are labeled [[V1]], [[V2]], etc. Place each relevant tag at most ONCE on its own blank line directly under the bullet or section covering that topic/timestamp (for example, `[[V1]]`). Do NOT put tags inside parentheses; match the frame's timestamp to the section chronologically; skip if blank/redundant."
            )
        else:
            rules.append(
                "Attached Visual Cues are provided for factual context only (slides, names, diagrams). Do NOT output any [[V#]] markers or Markdown image links."
            )
    else:
        rules.append("Do NOT output any image links or [[V#]] markers.")

    system_msg = "\n".join(f"- {r}" for r in rules)

    header_lines = [
        f"Chunk {chunk.chunk_index} of {total_chunks} "
        f"(Time range {format_ms_clock(chunk.start_ms)} - {format_ms_clock(chunk.end_ms)})."
    ]
    if prior_summary.strip():
        header_lines.append(
            f"Prior Context Summary (already covered — do not repeat):\n{prior_summary.strip()}"
        )
    header_lines.append("Chronological Transcript & Visual Timeline:")

    # Build chronological interleaved parts (or plain string if no images attached)
    content_parts: list[dict[str, Any]] = []
    text_buffer: list[str] = ["\n".join(header_lines)]
    actually_used_images = False
    attached_frames_meta: list[dict[str, Any]] = []

    def _flush_text() -> None:
        nonlocal text_buffer
        joined = "\n".join(line for line in text_buffer if line).strip()
        if joined:
            content_parts.append({"type": "text", "text": joined})
        text_buffer = []

    for ev in chunk.events:
        if ev.kind == "segment" and ev.segment is not None:
            text_buffer.append(format_segment_line(ev.segment))
        elif ev.kind == "frame" and ev.frame is not None and has_attached_images and frames_dir:
            img_path = frames_dir / ev.frame.filename
            if not img_path.is_file():
                continue
            alias = chunk.alias_for_frame_id(ev.frame.frame_id)
            clock = format_ms_clock(ev.frame.timestamp_ms)
            if embed_images and alias:
                label = f"[Visual Cue [[{alias}]] at {clock} | {ev.frame.trigger}]"
            else:
                label = f"[Visual Cue at {clock} | {ev.frame.trigger}]"
            text_buffer.append(label)
            _flush_text()
            data_url = encode_image_data_url(
                img_path,
                max_width=settings.llm_image_max_width,
                jpeg_quality=settings.visual_jpeg_quality,
            )
            content_parts.append({"type": "image_url", "image_url": {"url": data_url}})
            attached_frames_meta.append(
                {
                    "alias": alias or "",
                    "filename": ev.frame.filename,
                    "timestamp_ms": ev.frame.timestamp_ms,
                    "clock": clock,
                    "trigger": ev.frame.trigger,
                }
            )
            actually_used_images = True

    if actually_used_images and embed_images and chunk.frame_aliases:
        alias_list = ", ".join(f"[[{fa.alias}]]" for fa in chunk.frame_aliases)
        text_buffer.append(
            f"[Reminder: Place matching visual cue tags ({alias_list}) on their own blank line directly under the relevant section in your Markdown output.]"
        )
    _flush_text()

    if not actually_used_images:
        plain_text = "\n\n".join(p["text"] for p in content_parts)
        return (
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": plain_text},
            ],
            False,
            [],
        )

    return (
        [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": content_parts},
        ],
        True,
        attached_frames_meta,
    )


def _summarize_for_carryover(
    client: OpenAICompatClient,
    note_markdown: str,
    *,
    prior_summary: str,
    reasoning_effort: str,
    temperature: float | None = None,
    trace_recorder: LlmTraceRecorder | None = None,
    chunk_index: int = 1,
    total_chunks: int = 1,
) -> str:
    """Compress the newly generated chunk note into a tight 2-3 line carryover context brief."""
    system_msg = (
        "Write a compact 2-3 sentence rolling summary of what topics, entities, and decisions "
        "were just covered so the next transcript chunk has continuity. "
        "Include only facts present in the text. No headings, no bullet lists, no image links."
    )
    user_parts: list[str] = []
    if prior_summary.strip():
        user_parts.append(f"Earlier summary:\n{prior_summary.strip()}")
    user_parts.append(f"Latest chunk notes:\n{note_markdown.strip()}")
    return client.chat_completion(
        [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ],
        temperature=temperature,
        max_tokens=180,
        reasoning_effort=reasoning_effort,
        use_vision=False,
        trace=trace_recorder,
        trace_stage=f"chunk_{chunk_index}_carryover",
        trace_label=f"Chunk {chunk_index}/{total_chunks} Carryover",
    ).strip()


def _consolidate_notes_budget_safe(
    client: OpenAICompatClient,
    section_notes: list[str],
    *,
    instruction: str,
    embed_images: bool,
    valid_frame_map: dict[str, VisualFrame],
    settings: Settings,
    reasoning_effort: str,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[str], None] | None = None,
    trace_recorder: LlmTraceRecorder | None = None,
) -> tuple[str, list[str]]:
    """Consolidate section notes into one cohesive document, using tree-reduce if over context."""
    single_budget = max(
        1024,
        settings.llm_context_tokens - settings.llm_reserved_output_tokens - 900,
    )

    def _merge_pass(items: list[str], *, final_pass: bool, pass_label: str) -> str:
        joined = "\n\n---\n\n".join(
            f"[Section {idx}]\n{txt}" for idx, txt in enumerate(items, start=1)
        )
        link_rule = (
            "Preserve any relevant Markdown image links ![Visual Cue ...](frames/...) verbatim; do not invent new ones."
            if embed_images
            else "Do NOT include any Markdown image links."
        )
        goal = (
            f"Combine these chronological section notes into one clean, non-redundant final Markdown document matching: {instruction}"
            if final_pass
            else "Condense these section notes into a cohesive intermediate Markdown synthesis keeping all concrete facts, decisions, and valid image links."
        )
        system_msg = "\n".join(
            [
                goal,
                "STRICT GROUNDING: Never invent new information beyond what is in the section notes.",
                link_rule,
            ]
        )
        return client.chat_completion(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": joined},
            ],
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_reserved_output_tokens,
            reasoning_effort=reasoning_effort,
            use_vision=False,
            trace=trace_recorder,
            trace_stage="consolidate_final" if final_pass else "consolidate_reduce",
            trace_label=pass_label,
        ).strip()

    working = list(section_notes)
    round_num = 0
    while len(working) > 1:
        if cancel_event and cancel_event.is_set():
            raise PipelineCancelled("Notes job cancelled by user.")
        combined = "\n\n---\n\n".join(working)
        if estimate_tokens(combined) <= single_budget:
            break

        round_num += 1
        if on_progress:
            on_progress(f"Tree-reducing long section notes (round {round_num})...")
        grouped: list[list[str]] = []
        cur_group: list[str] = []
        cur_tok = 0
        for item in working:
            item_tok = estimate_tokens(item) + 12
            if cur_group and cur_tok + item_tok > single_budget:
                grouped.append(cur_group)
                cur_group = [item]
                cur_tok = item_tok
            else:
                cur_group.append(item)
                cur_tok += item_tok
        if cur_group:
            grouped.append(cur_group)

        # Ensure strict progress even if a single group didn't split smaller
        if len(grouped) == len(working) and len(grouped) > 1:
            grouped = [working[i : i + 2] for i in range(0, len(working), 2)]

        next_working: list[str] = []
        for g_idx, grp in enumerate(grouped, start=1):
            if cancel_event and cancel_event.is_set():
                raise PipelineCancelled("Notes job cancelled by user.")
            if len(grp) == 1:
                next_working.append(grp[0])
            else:
                next_working.append(
                    _merge_pass(
                        grp,
                        final_pass=False,
                        pass_label=f"Tree-Reduce Round {round_num}.{g_idx}",
                    )
                )
        working = next_working

    if cancel_event and cancel_event.is_set():
        raise PipelineCancelled("Notes job cancelled by user.")
    merged_raw = (
        _merge_pass(working, final_pass=True, pass_label="Final Consolidation")
        if len(working) > 1
        else working[0]
    )
    cleaned, referenced = resolve_visual_markers(
        merged_raw, valid_frame_map, embed_images=embed_images
    )
    return cleaned, referenced


def run_notes_pipeline(
    client: OpenAICompatClient,
    settings: Settings,
    segments: list[TranscriptSegment],
    frames: list[VisualFrame],
    *,
    frames_dir: Path | None,
    preset: str = "detailed",
    custom_instruction: str = "",
    include_visuals: bool = True,
    embed_images: bool = True,
    consolidate: bool = False,
    reasoning_effort: str | None = None,
    cooldown_every_n: int | None = None,
    cooldown_sec: float | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float, int, int, str], None] | None = None,
    trace_recorder: LlmTraceRecorder | None = None,
) -> NotesPipelineResult:
    """Generate grounded Markdown notes sequentially across budgeted chronological chunks."""
    if not segments:
        raise ValueError("Transcript has no segments to summarize.")

    effective_visuals = bool(include_visuals and settings.llm_enable_vision and frames and frames_dir)
    effective_embed = bool(effective_visuals and embed_images)
    effort = (
        settings.llm_notes_reasoning_effort
        if reasoning_effort is None
        else reasoning_effort
    )
    instruction = resolve_instruction(preset, custom_instruction)
    eff_cooldown_n = (
        settings.llm_cooldown_every_n_batches
        if cooldown_every_n is None
        else max(0, int(cooldown_every_n))
    )
    eff_cooldown_sec = (
        settings.llm_cooldown_sec
        if cooldown_sec is None
        else max(0.0, float(cooldown_sec))
    )

    chunks = build_note_chunks(
        segments,
        frames if effective_visuals else [],
        context_tokens=settings.llm_context_tokens,
        reserved_output_tokens=settings.llm_reserved_output_tokens,
        tokens_per_image=settings.llm_tokens_per_image,
        max_images_per_chunk=settings.llm_max_images_per_chunk,
        include_visuals=effective_visuals,
    )
    if not chunks:
        raise ValueError("No valid transcript content found in this session.")

    total_chunks = len(chunks)
    total_steps = total_chunks + (max(0, total_chunks - 1)) + (1 if (consolidate and total_chunks > 1) else 0)
    completed_steps = 0

    def _report(msg: str) -> None:
        if on_progress:
            frac = min(0.99, completed_steps / float(max(1, total_steps)))
            on_progress(frac, completed_steps, total_steps, msg)

    prior_summary = ""
    chunk_notes: list[str] = []
    chunk_summaries: list[str] = []
    all_referenced: list[str] = []
    all_alias_frames: dict[str, VisualFrame] = {}

    for chunk in chunks:
        if cancel_event and cancel_event.is_set():
            raise PipelineCancelled("Notes job cancelled by user.")

        _report(f"Writing notes for chunk {chunk.chunk_index}/{total_chunks}...")
        messages, used_vision, attached_frames_meta = _build_chunk_messages(
            chunk,
            total_chunks=total_chunks,
            instruction=instruction,
            prior_summary=prior_summary,
            frames_dir=frames_dir,
            include_visuals=effective_visuals,
            embed_images=effective_embed,
            settings=settings,
        )
        raw_note = client.chat_completion(
            messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_reserved_output_tokens,
            reasoning_effort=effort,
            use_vision=used_vision,
            trace=trace_recorder,
            trace_stage=f"chunk_{chunk.chunk_index}_notes",
            trace_label=f"Chunk {chunk.chunk_index}/{total_chunks} Notes",
            trace_meta={"frames": attached_frames_meta},
        )

        alias_map = {fa.alias: fa.frame for fa in chunk.frame_aliases}
        all_alias_frames.update(alias_map)
        resolved_note, refs = resolve_visual_markers(
            raw_note, alias_map, embed_images=effective_embed
        )
        for fname in refs:
            if fname not in all_referenced:
                all_referenced.append(fname)
        chunk_notes.append(resolved_note)
        completed_steps += 1

        if chunk.chunk_index < total_chunks:
            if cancel_event and cancel_event.is_set():
                raise PipelineCancelled("Notes job cancelled by user.")
            _report(f"Summarizing chunk {chunk.chunk_index}/{total_chunks} for carryover...")
            prior_summary = _summarize_for_carryover(
                client,
                resolved_note,
                prior_summary=prior_summary,
                reasoning_effort=effort,
                temperature=settings.llm_temperature,
                trace_recorder=trace_recorder,
                chunk_index=chunk.chunk_index,
                total_chunks=total_chunks,
            )
            chunk_summaries.append(prior_summary)
            completed_steps += 1

            if (
                eff_cooldown_n > 0
                and eff_cooldown_sec > 0
                and chunk.chunk_index % eff_cooldown_n == 0
            ):
                ok = cooperative_cooldown(
                    eff_cooldown_sec,
                    cancel_event=cancel_event,
                    on_tick=lambda rem: _report(
                        f"Thermal cooldown ({rem}s remaining after chunk {chunk.chunk_index}/{total_chunks})..."
                    ),
                )
                if not ok:
                    raise PipelineCancelled("Notes job cancelled by user.")
                if trace_recorder is not None:
                    trace_recorder.add_cooldown(
                        eff_cooldown_sec,
                        reason=f"After chunk {chunk.chunk_index}/{total_chunks}",
                    )

    did_consolidate = False
    if consolidate and total_chunks > 1:
        _report("Consolidating section notes into final summary...")
        final_md, final_refs = _consolidate_notes_budget_safe(
            client,
            chunk_notes,
            instruction=instruction,
            embed_images=effective_embed,
            valid_frame_map=all_alias_frames,
            settings=settings,
            reasoning_effort=effort,
            cancel_event=cancel_event,
            on_progress=lambda m: _report(m),
            trace_recorder=trace_recorder,
        )
        all_referenced = final_refs
        did_consolidate = True
        completed_steps += 1
    else:
        if total_chunks == 1:
            final_md = chunk_notes[0]
        else:
            final_md = "\n\n".join(chunk_notes).strip()

    if on_progress:
        on_progress(1.0, total_steps, total_steps, "Notes ready")

    return NotesPipelineResult(
        markdown=final_md,
        chunk_count=total_chunks,
        referenced_frames=all_referenced,
        chunk_summaries=chunk_summaries,
        consolidated=did_consolidate,
        trace_summary=trace_recorder.summary() if trace_recorder is not None else None,
    )
