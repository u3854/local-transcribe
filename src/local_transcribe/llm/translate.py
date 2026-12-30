"""Scene-aware batch SRT translation pipeline preserving exact cue indices and timestamps."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from local_transcribe.config import Settings
from local_transcribe.llm.client import (
    LlmTraceRecorder,
    OpenAICompatClient,
    cooperative_cooldown,
    encode_image_data_url,
)
from local_transcribe.llm.profiles import (
    DEFAULT_PROFILE_ID,
    VALID_TRANSLATE_STRATEGIES,
    ModelProfile,
    format_glossary_lines,
    resolve_profile,
)
from local_transcribe.storage.cache import format_ms_clock
from local_transcribe.stt.srt import SrtCue, format_srt, wrap_subtitle_lines
from local_transcribe.visual.frames import VisualFrame

_SRT_TIME_RE = re.compile(
    r"^\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})"
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_XML_TAG_RE = re.compile(r"<s(\d+)>\s*(.*?)\s*</s\1>", re.DOTALL)
_PIPE_LINE_RE = re.compile(r"^\s*(\d+)\s*\|\|\|\s*(.+?)\s*$")

_SRT_TRANSLATION_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "srt_batch_translation",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "translations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "text": {"type": "string"},
                        },
                        "required": ["index", "text"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["translations"],
            "additionalProperties": False,
        },
    },
}


class SrtTranslationCancelled(RuntimeError):
    """Raised when an active SRT translation run is cancelled."""


@dataclass
class SrtTranslationResult:
    srt_text: str
    target_language: str
    cue_count: int
    batch_count: int
    used_frame_count: int = 0
    fallback_cues: int = 0
    scene_briefs: list[str] = field(default_factory=list)
    profile_id: str = DEFAULT_PROFILE_ID
    strategy: str = "scene_grounded"
    trace_summary: dict[str, Any] | None = None


def _hms_to_ms(h: str, m: str, s: str, ms: str) -> int:
    return (int(h) * 3600 + int(m) * 60 + int(s)) * 1000 + int(ms)


def parse_srt(srt_text: str) -> list[SrtCue]:
    """Parse SubRip (.srt) text into ordered `SrtCue` items."""
    text = srt_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    raw_blocks = re.split(r"\n\s*\n", text)
    cues: list[SrtCue] = []
    for raw_block in raw_blocks:
        lines = [ln.rstrip() for ln in raw_block.splitlines() if ln.strip() != ""]
        if len(lines) < 2:
            continue

        # Standard block: line 0 = index, line 1 = timecode, line 2+ = text
        time_line_idx = 1
        cue_index: int | None = None
        if lines[0].strip().isdigit():
            cue_index = int(lines[0].strip())
        elif _SRT_TIME_RE.match(lines[0]):
            time_line_idx = 0
            cue_index = len(cues) + 1
        else:
            continue

        m = _SRT_TIME_RE.match(lines[time_line_idx])
        if not m:
            continue

        start_ms = _hms_to_ms(m.group(1), m.group(2), m.group(3), m.group(4))
        end_ms = _hms_to_ms(m.group(5), m.group(6), m.group(7), m.group(8))
        cue_text = "\n".join(lines[time_line_idx + 1 :]).strip()
        cues.append(
            SrtCue(
                index=cue_index if cue_index is not None else len(cues) + 1,
                start_ms=start_ms,
                end_ms=max(end_ms, start_ms),
                text=cue_text,
            )
        )
    return cues


def select_batch_frames(
    frames: list[VisualFrame],
    batch_start_ms: int,
    batch_end_ms: int,
    *,
    max_frames: int = 2,
) -> list[VisualFrame]:
    """Pick up to `max_frames` equidistant keyframes in a batch span (or latest prior slide)."""
    if max_frames <= 0 or not frames:
        return []

    lo = batch_start_ms - 500
    hi = batch_end_ms + 500
    in_range = [f for f in frames if lo <= f.timestamp_ms <= hi]

    if not in_range:
        # Carry forward the most recent slide shown prior to this batch
        prior = [f for f in frames if f.timestamp_ms < lo]
        return [prior[-1]] if prior else []

    if len(in_range) <= max_frames:
        return in_range

    span = max(1, batch_end_ms - batch_start_ms)
    chosen: list[VisualFrame] = []
    used_ids: set[str] = set()
    for slot in range(max_frames):
        target_ms = batch_start_ms + span * ((slot + 1) / float(max_frames + 1))
        remaining = [f for f in in_range if f.frame_id not in used_ids]
        if not remaining:
            break
        best = min(remaining, key=lambda f: abs(f.timestamp_ms - target_ms))
        chosen.append(best)
        used_ids.add(best.frame_id)

    chosen.sort(key=lambda f: f.timestamp_ms)
    return chosen


def _build_scene_brief_messages(
    batch: list[SrtCue],
    batch_frames: list[VisualFrame],
    *,
    prior_brief: str,
    frames_dir: Path | None,
    settings: Settings,
    glossary: str,
) -> tuple[list[dict[str, Any]], bool, list[dict[str, Any]]]:
    """Build Call A messages: prev summary + up to 2 equidistant frames + 10 raw cues -> S_k."""
    system_lines = [
        "Summarize the scene, topic, speaker context, and any proper nouns or on-screen terms for these subtitle lines in 2-3 concise sentences.",
        "This brief will guide subtitle translation of these exact lines. Include only facts supported by the dialogue, prior summary, or attached video frames.",
        "Output plain prose only (no bullets, no translations, no headings).",
    ]
    if glossary.strip():
        system_lines.append(f"Reference glossary / domain terms: {glossary.strip()}")

    cue_lines = [
        f"[{c.index} | {format_ms_clock(c.start_ms)}-{format_ms_clock(c.end_ms)}] {c.text.replace(chr(10), ' ')}"
        for c in batch
    ]

    intro_parts: list[str] = []
    if prior_brief.strip():
        intro_parts.append(f"Previous batch context summary:\n{prior_brief.strip()}")
    intro_parts.append("Current subtitle cues:\n" + "\n".join(cue_lines))

    content_parts: list[dict[str, Any]] = [{"type": "text", "text": "\n\n".join(intro_parts)}]
    used_vision = False
    attached_frames_meta: list[dict[str, Any]] = []
    if frames_dir is not None and batch_frames:
        for idx, frame in enumerate(batch_frames, start=1):
            img_path = frames_dir / frame.filename
            if not img_path.is_file():
                continue
            clock = format_ms_clock(frame.timestamp_ms)
            content_parts.append(
                {
                    "type": "text",
                    "text": f"[Keyframe {idx} at {clock}]",
                }
            )
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_image_data_url(
                            img_path,
                            max_width=settings.llm_image_max_width,
                            jpeg_quality=settings.visual_jpeg_quality,
                        )
                    },
                }
            )
            attached_frames_meta.append(
                {
                    "alias": f"Keyframe {idx}",
                    "filename": frame.filename,
                    "timestamp_ms": frame.timestamp_ms,
                    "clock": clock,
                    "trigger": frame.trigger,
                }
            )
            used_vision = True

    if not used_vision:
        return (
            [
                {"role": "system", "content": "\n".join(system_lines)},
                {"role": "user", "content": content_parts[0]["text"]},
            ],
            False,
            [],
        )

    return (
        [
            {"role": "system", "content": "\n".join(system_lines)},
            {"role": "user", "content": content_parts},
        ],
        True,
        attached_frames_meta,
    )


def _extract_translation_map(
    raw_text: str,
    expected_indices: list[int],
) -> dict[int, str] | None:
    """Parse structured JSON output and verify every expected cue index is present."""
    candidate = raw_text.strip()
    fence = _JSON_FENCE_RE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Try locating outermost JSON object or array
        start_obj = candidate.find("{")
        end_obj = candidate.rfind("}")
        if start_obj != -1 and end_obj > start_obj:
            try:
                parsed = json.loads(candidate[start_obj : end_obj + 1])
            except json.JSONDecodeError:
                return None
        else:
            return None

    items: Any = None
    if isinstance(parsed, dict) and isinstance(parsed.get("translations"), list):
        items = parsed["translations"]
    elif isinstance(parsed, list):
        items = parsed
    else:
        return None

    result: dict[int, str] = {}
    expected_set = set(expected_indices)
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_idx = item.get("index")
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if idx not in expected_set:
            continue
        txt = str(item.get("text", "")).strip()
        if txt:
            result[idx] = txt

    if len(result) != len(expected_indices):
        return None
    return result


def _translate_batch_cues(
    client: OpenAICompatClient,
    batch: list[SrtCue],
    *,
    scene_brief: str,
    target_language: str,
    glossary: str,
    reasoning_effort: str,
    settings: Settings,
    trace_recorder: LlmTraceRecorder | None = None,
    batch_index: int = 1,
    total_batches: int = 1,
) -> tuple[dict[int, str], int]:
    """Call B: Translate exact cue indices using ONLY current batch `scene_brief` S_k."""
    expected_indices = [c.index for c in batch]
    cues_payload = [{"index": c.index, "text": c.text} for c in batch]

    system_lines = [
        f"You are a precise subtitle translator translating into {target_language}.",
        "Translate each subtitle cue naturally while preserving meaning, tone, and speaker intent.",
        "Never invent facts. Keep every cue mapped to its exact integer `index` without merging, splitting, or skipping cues.",
        'Return ONLY JSON matching {"translations": [{"index": <int>, "text": "<translated>"}]}.',
    ]
    if glossary.strip():
        system_lines.append(f"Glossary / preferred terms: {glossary.strip()}")

    user_sections: list[str] = []
    if scene_brief.strip():
        user_sections.append(f"Current scene summary:\n{scene_brief.strip()}")
    user_sections.append(
        "Cues to translate (preserve exact indices):\n"
        + json.dumps(cues_payload, ensure_ascii=False, indent=2)
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "\n".join(system_lines)},
        {"role": "user", "content": "\n\n".join(user_sections)},
    ]

    last_raw = ""
    for attempt in range(3):
        stage = (
            f"batch_{batch_index}_translate"
            if attempt == 0
            else f"batch_{batch_index}_translate_retry_{attempt}"
        )
        label = (
            f"Batch {batch_index}/{total_batches} Translate"
            if attempt == 0
            else f"Batch {batch_index}/{total_batches} Translate (Retry {attempt})"
        )
        raw = client.chat_completion(
            messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_reserved_output_tokens,
            response_format=_SRT_TRANSLATION_SCHEMA,
            reasoning_effort=reasoning_effort,
            use_vision=False,
            trace=trace_recorder,
            trace_stage=stage,
            trace_label=label,
        )
        last_raw = raw
        mapped = _extract_translation_map(raw, expected_indices)
        if mapped is not None:
            return mapped, 0

        if attempt < 2:
            messages = [
                messages[0],
                messages[1],
                {"role": "assistant", "content": last_raw},
                {
                    "role": "user",
                    "content": (
                        f"Your JSON missed or mismatched some required indices. Return valid JSON containing ALL exact indices {expected_indices} inside `{{\"translations\": [...]}}`."
                    ),
                },
            ]

    # Partial salvage + source-text fallback for any unreturned cues so timing never drifts
    partial: dict[int, str] = {}
    fallback_count = 0
    candidate = last_raw.strip()
    fence = _JSON_FENCE_RE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()
    try:
        parsed = json.loads(candidate)
        items = parsed.get("translations", []) if isinstance(parsed, dict) else parsed
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("index") is not None:
                    try:
                        idx = int(item["index"])
                    except (TypeError, ValueError):
                        continue
                    txt = str(item.get("text", "")).strip()
                    if txt:
                        partial[idx] = txt
    except Exception:
        pass

    final_map: dict[int, str] = {}
    for cue in batch:
        if cue.index in partial:
            final_map[cue.index] = partial[cue.index]
        else:
            final_map[cue.index] = cue.text
            fallback_count += 1
    return final_map, fallback_count


def _build_hymt_context_prefix(
    *,
    background_context: str = "",
    scene_brief: str = "",
    prior_lines: list[str] | None = None,
    glossary: str = "",
    profile: ModelProfile,
) -> str:
    """Build Hy-MT3 style [Background Information] and terminology prefix blocks."""
    sections: list[str] = []

    if profile.supports_background_context:
        bg_parts: list[str] = []
        if background_context.strip():
            bg_parts.append(background_context.strip())
        if scene_brief.strip():
            bg_parts.append(scene_brief.strip())
        if prior_lines:
            cleaned_lines = [ln.replace("\n", " ").strip() for ln in prior_lines if ln.strip()]
            if cleaned_lines:
                bg_parts.append(
                    "Previous lines for context only (DO NOT translate these):\n"
                    + "\n".join(f"- {ln}" for ln in cleaned_lines)
                )
        if bg_parts:
            sections.append("[Background Information]\n" + "\n\n".join(bg_parts))

    if profile.supports_glossary and glossary.strip():
        gloss_lines = format_glossary_lines(glossary)
        if gloss_lines:
            sections.append("Reference the following translations:\n" + "\n".join(gloss_lines))

    return ("\n\n".join(sections) + "\n\n") if sections else ""


def _parse_xml_tag_batch(
    raw_text: str,
    expected_indices: list[int],
) -> dict[int, str]:
    """Extract `<sN>...</sN>` translations matching `expected_indices`."""
    expected_set = set(expected_indices)
    found: dict[int, str] = {}
    for match in _XML_TAG_RE.finditer(raw_text or ""):
        idx = int(match.group(1))
        if idx not in expected_set:
            continue
        txt = match.group(2).strip()
        if txt:
            found[idx] = txt
    return found


def _parse_pipe_batch(
    raw_text: str,
    expected_indices: list[int],
) -> dict[int, str]:
    """Extract `N ||| text` translations matching `expected_indices`."""
    expected_set = set(expected_indices)
    found: dict[int, str] = {}
    for line in (raw_text or "").splitlines():
        match = _PIPE_LINE_RE.match(line)
        if not match:
            continue
        idx = int(match.group(1))
        if idx not in expected_set:
            continue
        txt = match.group(2).strip()
        if txt:
            found[idx] = txt
    return found


def _translate_cue_direct(
    client: OpenAICompatClient,
    cue: SrtCue,
    *,
    target_language: str,
    prefix: str,
    reasoning_effort: str | None,
    profile: ModelProfile,
    trace_recorder: LlmTraceRecorder | None = None,
    stage: str = "cue_direct",
    label: str = "Translate Cue",
) -> str:
    """Translate a single cue using a strict user-only prompt with no schema overhead."""
    if prefix:
        prompt = (
            f"{prefix}"
            f"Translate ONLY the following source text into {target_language}, and output only "
            "the translation result without any extra explanation:\n\n"
            f"[Source Text]\n{cue.text}"
        )
    else:
        prompt = (
            f"Translate the following text into {target_language}, and output only the "
            "translation result without any extra explanation:\n\n"
            f"{cue.text}"
        )
    eff_temp = None if profile.id != DEFAULT_PROFILE_ID else client.settings.llm_temperature
    out = client.chat_completion(
        [{"role": "user", "content": prompt}],
        temperature=eff_temp,
        reasoning_effort=reasoning_effort,
        use_vision=False,
        trace=trace_recorder,
        trace_stage=stage,
        trace_label=label,
    ).strip()
    return out or cue.text


def _translate_batch_tagged(
    client: OpenAICompatClient,
    batch: list[SrtCue],
    *,
    mode: str,  # "xml_batch" | "pipe_batch"
    target_language: str,
    prefix: str,
    reasoning_effort: str | None,
    profile: ModelProfile,
    trace_recorder: LlmTraceRecorder | None = None,
    batch_index: int = 1,
    total_batches: int = 1,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[int, str], int]:
    """Translate a cue batch via `<sN>` XML tags or `N ||| text`, with per-cue fallback."""
    expected_indices = [c.index for c in batch]
    if mode == "pipe_batch":
        body = "\n".join(f"{c.index} ||| {c.text.replace(chr(10), ' ')}" for c in batch)
        instruction = (
            f"Translate ONLY the numbered lines below into {target_language}. "
            "Preserve every leading index number and `|||` delimiter exactly. "
            "Output only the translated lines without any extra explanation:"
        )
    else:
        body = "\n".join(f"<s{c.index}>{c.text}</s{c.index}>" for c in batch)
        first_idx, last_idx = expected_indices[0], expected_indices[-1]
        instruction = (
            f"Translate ONLY the text inside each <sN>...</sN> tag into {target_language}. "
            f"Preserve every tag <s{first_idx}> through <s{last_idx}> exactly in place and keep "
            "line breaks inside a tag only where natural. Output only the translated tagged lines "
            "without any extra explanation:"
        )

    prompt = f"{prefix}{instruction}\n\n{body}"
    eff_temp = None if profile.id != DEFAULT_PROFILE_ID else client.settings.llm_temperature
    raw = client.chat_completion(
        [{"role": "user", "content": prompt}],
        temperature=eff_temp,
        reasoning_effort=reasoning_effort,
        use_vision=False,
        trace=trace_recorder,
        trace_stage=f"batch_{batch_index}_translate_{mode}",
        trace_label=f"Batch {batch_index}/{total_batches} Translate ({mode})",
    )
    parsed = (
        _parse_pipe_batch(raw, expected_indices)
        if mode == "pipe_batch"
        else _parse_xml_tag_batch(raw, expected_indices)
    )

    fallback_count = 0
    final_map: dict[int, str] = {}
    for cue in batch:
        if cue.index in parsed:
            final_map[cue.index] = parsed[cue.index]
            continue
        if cancel_event and cancel_event.is_set():
            raise SrtTranslationCancelled("SRT translation cancelled by user.")
        # Salvage any missing/mismatched cue cleanly with direct 1-to-1 translation
        final_map[cue.index] = _translate_cue_direct(
            client,
            cue,
            target_language=target_language,
            prefix=prefix,
            reasoning_effort=reasoning_effort,
            profile=profile,
            trace_recorder=trace_recorder,
            stage=f"batch_{batch_index}_fallback_cue_{cue.index}",
            label=f"Batch {batch_index}/{total_batches} Cue {cue.index} Fallback",
        )
        fallback_count += 1
    return final_map, fallback_count


def run_srt_translation_pipeline(
    client: OpenAICompatClient,
    settings: Settings,
    srt_text: str,
    *,
    target_language: str,
    frames: list[VisualFrame] | None = None,
    frames_dir: Path | None = None,
    batch_size: int | None = None,
    frames_per_batch: int | None = None,
    include_visuals: bool = True,
    bilingual: bool = False,
    glossary: str = "",
    background_context: str = "",
    strategy: str | None = None,
    profile: ModelProfile | None = None,
    reasoning_effort: str | None = None,
    cooldown_every_n: int | None = None,
    cooldown_sec: float | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float, int, int, str], None] | None = None,
    trace_recorder: LlmTraceRecorder | None = None,
) -> SrtTranslationResult:
    """Translate an SRT file using the active profile's strategy & prompt conventions."""
    lang = target_language.strip()
    if not lang:
        raise ValueError("Target language is required for SRT translation.")

    cues = parse_srt(srt_text)
    if not cues:
        raise ValueError("SRT file contains no valid subtitle cues.")

    active_profile = profile or resolve_profile(settings.llm_profile, settings.cache_dir)
    requested_strategy = (strategy or "").strip() or active_profile.translate_strategy
    if requested_strategy not in VALID_TRANSLATE_STRATEGIES:
        raise ValueError(
            f"Unknown translation strategy '{requested_strategy}'. "
            f"Expected one of: {', '.join(VALID_TRANSLATE_STRATEGIES)}."
        )
    eff_strategy = requested_strategy
    if eff_strategy == "scene_grounded" and not active_profile.supports_summarization:
        eff_strategy = (
            "xml_batch"
            if (active_profile.supports_background_context or active_profile.supports_glossary)
            else "per_cue"
        )

    eff_batch_size = (
        1
        if eff_strategy == "per_cue"
        else max(1, batch_size or settings.llm_srt_batch_size)
    )
    can_use_vision = bool(
        eff_strategy == "scene_grounded"
        and include_visuals
        and settings.llm_enable_vision
        and active_profile.supports_vision
        and frames
        and frames_dir
    )
    eff_frames_per_batch = (
        0
        if not can_use_vision
        else (
            settings.llm_srt_frames_per_batch
            if frames_per_batch is None
            else max(0, frames_per_batch)
        )
    )
    effort = (
        (
            settings.llm_translate_reasoning_effort
            if reasoning_effort is None
            else reasoning_effort
        )
        if active_profile.send_reasoning_effort
        else None
    )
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

    batches = [
        cues[i : i + eff_batch_size] for i in range(0, len(cues), eff_batch_size)
    ]
    total_batches = len(batches)
    total_steps = (
        total_batches * 2 if eff_strategy == "scene_grounded" else total_batches
    )
    completed_steps = 0

    def _report(msg: str) -> None:
        if on_progress:
            frac = min(0.99, completed_steps / float(max(1, total_steps)))
            on_progress(frac, completed_steps, total_steps, msg)

    prior_brief = ""
    prior_source_lines: list[str] = []
    scene_briefs: list[str] = []
    translated_cues: list[SrtCue] = []
    used_frame_ids: set[str] = set()
    fallback_total = 0

    for b_idx, batch in enumerate(batches, start=1):
        if cancel_event and cancel_event.is_set():
            raise SrtTranslationCancelled("SRT translation cancelled by user.")

        scene_brief = ""
        if eff_strategy == "scene_grounded":
            batch_start_ms = batch[0].start_ms
            batch_end_ms = batch[-1].end_ms
            batch_frames = (
                select_batch_frames(
                    frames or [],
                    batch_start_ms,
                    batch_end_ms,
                    max_frames=eff_frames_per_batch,
                )
                if eff_frames_per_batch > 0
                else []
            )

            _report(f"Summarizing scene {b_idx}/{total_batches}...")
            brief_msgs, used_vision, attached_frames_meta = _build_scene_brief_messages(
                batch,
                batch_frames,
                prior_brief=prior_brief,
                frames_dir=frames_dir,
                settings=settings,
                glossary=glossary,
            )
            if used_vision:
                for f in batch_frames:
                    used_frame_ids.add(f.frame_id)

            brief_temp = (
                settings.llm_temperature
                if active_profile.id == DEFAULT_PROFILE_ID
                else None
            )
            scene_brief = client.chat_completion(
                brief_msgs,
                temperature=brief_temp,
                max_tokens=180,
                reasoning_effort=effort,
                use_vision=used_vision,
                trace=trace_recorder,
                trace_stage=f"batch_{b_idx}_scene_brief",
                trace_label=f"Batch {b_idx}/{total_batches} Scene Brief",
                trace_meta={"frames": attached_frames_meta},
            ).strip()
            scene_briefs.append(scene_brief)
            completed_steps += 1

            if cancel_event and cancel_event.is_set():
                raise SrtTranslationCancelled("SRT translation cancelled by user.")

            _report(f"Translating batch {b_idx}/{total_batches} into {lang}...")
            if active_profile.supports_json_schema and active_profile.supports_system_prompt:
                combined_brief = "\n\n".join(
                    p for p in (background_context.strip(), scene_brief) if p
                )
                translated_map, fallback_cnt = _translate_batch_cues(
                    client,
                    batch,
                    scene_brief=combined_brief,
                    target_language=lang,
                    glossary=glossary,
                    reasoning_effort=effort or "",
                    settings=settings,
                    trace_recorder=trace_recorder,
                    batch_index=b_idx,
                    total_batches=total_batches,
                )
            else:
                prefix = _build_hymt_context_prefix(
                    background_context=background_context,
                    scene_brief=scene_brief,
                    glossary=glossary,
                    profile=active_profile,
                )
                translated_map, fallback_cnt = _translate_batch_tagged(
                    client,
                    batch,
                    mode="xml_batch",
                    target_language=lang,
                    prefix=prefix,
                    reasoning_effort=effort,
                    profile=active_profile,
                    trace_recorder=trace_recorder,
                    batch_index=b_idx,
                    total_batches=total_batches,
                    cancel_event=cancel_event,
                )
            prior_brief = scene_brief
        elif eff_strategy == "per_cue":
            cue = batch[0]
            _report(f"Translating cue {b_idx}/{total_batches} into {lang}...")
            rolling = (
                prior_source_lines[-active_profile.rolling_context_lines :]
                if active_profile.translate_use_rolling_context
                else None
            )
            prefix = _build_hymt_context_prefix(
                background_context=background_context,
                prior_lines=rolling,
                glossary=glossary,
                profile=active_profile,
            )
            translated_text = _translate_cue_direct(
                client,
                cue,
                target_language=lang,
                prefix=prefix,
                reasoning_effort=effort,
                profile=active_profile,
                trace_recorder=trace_recorder,
                stage=f"cue_{b_idx}_translate",
                label=f"Cue {b_idx}/{total_batches} Translate",
            )
            translated_map, fallback_cnt = {cue.index: translated_text}, 0
        else:
            # "xml_batch" or "pipe_batch"
            _report(f"Translating batch {b_idx}/{total_batches} into {lang}...")
            rolling = (
                prior_source_lines[-active_profile.rolling_context_lines :]
                if active_profile.translate_use_rolling_context
                else None
            )
            prefix = _build_hymt_context_prefix(
                background_context=background_context,
                prior_lines=rolling,
                glossary=glossary,
                profile=active_profile,
            )
            translated_map, fallback_cnt = _translate_batch_tagged(
                client,
                batch,
                mode=eff_strategy,
                target_language=lang,
                prefix=prefix,
                reasoning_effort=effort,
                profile=active_profile,
                trace_recorder=trace_recorder,
                batch_index=b_idx,
                total_batches=total_batches,
                cancel_event=cancel_event,
            )

        fallback_total += fallback_cnt
        completed_steps += 1

        for cue in batch:
            raw_translated = translated_map.get(cue.index, cue.text)
            wrapped = wrap_subtitle_lines(
                raw_translated,
                max_chars=settings.srt_max_chars_per_line,
                max_lines=settings.srt_max_lines,
            )
            final_text = f"{wrapped}\n{cue.text}" if bilingual else wrapped
            translated_cues.append(
                SrtCue(
                    index=cue.index,
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    text=final_text,
                )
            )
            prior_source_lines.append(cue.text)

        if (
            b_idx < total_batches
            and eff_cooldown_n > 0
            and eff_cooldown_sec > 0
            and b_idx % eff_cooldown_n == 0
        ):
            ok = cooperative_cooldown(
                eff_cooldown_sec,
                cancel_event=cancel_event,
                on_tick=lambda rem: _report(
                    f"Thermal cooldown ({rem}s remaining after batch {b_idx}/{total_batches})..."
                ),
            )
            if not ok:
                raise SrtTranslationCancelled("SRT translation cancelled by user.")
            if trace_recorder is not None:
                trace_recorder.add_cooldown(
                    eff_cooldown_sec,
                    reason=f"After batch {b_idx}/{total_batches}",
                )

    if on_progress:
        on_progress(1.0, total_steps, total_steps, f"Translated {len(translated_cues)} cues")

    return SrtTranslationResult(
        srt_text=format_srt(translated_cues),
        target_language=lang,
        cue_count=len(translated_cues),
        batch_count=total_batches,
        used_frame_count=len(used_frame_ids),
        fallback_cues=fallback_total,
        scene_briefs=scene_briefs,
        profile_id=active_profile.id,
        strategy=eff_strategy,
        trace_summary=trace_recorder.summary() if trace_recorder is not None else None,
    )
