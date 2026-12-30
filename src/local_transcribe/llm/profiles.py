"""Model profiles defining sampler params, capabilities, and translation strategies."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

TranslateStrategy = Literal["scene_grounded", "xml_batch", "pipe_batch", "per_cue"]

VALID_TRANSLATE_STRATEGIES: tuple[TranslateStrategy, ...] = (
    "scene_grounded",
    "xml_batch",
    "pipe_batch",
    "per_cue",
)

DEFAULT_PROFILE_ID = "gemma4"

_GLOSSARY_PAIR_RE = re.compile(r"^\s*(.+?)\s*(?:->|=>|=|:)\s*(.+?)\s*$")


@dataclass(frozen=True)
class ModelProfile:
    """Declarative config adapting LLM client + pipelines to a model family."""

    id: str
    label: str
    description: str = ""

    # Sampler / request compatibility (None omits optional keys or inherits Settings)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repeat_penalty: float | None = None
    context_tokens: int = 16384
    max_output_tokens: int = 2048
    send_reasoning_effort: bool = True
    send_disable_thinking: bool = True
    supports_json_schema: bool = True

    # Capabilities (gate pipeline behavior & UI affordances)
    supports_vision: bool = True
    supports_system_prompt: bool = True
    supports_summarization: bool = True
    supports_notes: bool = True
    supports_background_context: bool = True
    supports_glossary: bool = True

    # Default SRT translation behavior
    translate_strategy: TranslateStrategy = "scene_grounded"
    translate_use_rolling_context: bool = False
    rolling_context_lines: int = 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty,
            "context_tokens": self.context_tokens,
            "max_output_tokens": self.max_output_tokens,
            "send_reasoning_effort": self.send_reasoning_effort,
            "send_disable_thinking": self.send_disable_thinking,
            "supports_json_schema": self.supports_json_schema,
            "supports_vision": self.supports_vision,
            "supports_system_prompt": self.supports_system_prompt,
            "supports_summarization": self.supports_summarization,
            "supports_notes": self.supports_notes,
            "supports_background_context": self.supports_background_context,
            "supports_glossary": self.supports_glossary,
            "translate_strategy": self.translate_strategy,
            "translate_use_rolling_context": self.translate_use_rolling_context,
            "rolling_context_lines": self.rolling_context_lines,
        }


BUILTIN_PROFILES: dict[str, ModelProfile] = {
    "gemma4": ModelProfile(
        id="gemma4",
        label="Gemma 4 / General VLM",
        description="All-purpose vision + text model. Supports AI meeting notes and 2-step scene-grounded SRT translation using optional video keyframes and structured JSON batches.",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        repeat_penalty=1.1,
        context_tokens=16384,
        max_output_tokens=2048,
        send_reasoning_effort=True,
        send_disable_thinking=True,
        supports_json_schema=True,
        supports_vision=True,
        supports_system_prompt=True,
        supports_summarization=True,
        supports_notes=True,
        supports_background_context=True,
        supports_glossary=True,
        translate_strategy="scene_grounded",
        translate_use_rolling_context=False,
    ),
    "hy-mt3-context": ModelProfile(
        id="hy-mt3-context",
        label="Hy-MT3 · Fast Context (XML Batch)",
        description="Dedicated text-only translation model. Single-pass XML <sN> batching with background info, glossary, and the last 3 source lines for continuity (~1.5x faster). Translation only (no AI notes).",
        temperature=0.7,
        top_p=0.6,
        top_k=20,
        repeat_penalty=1.05,
        context_tokens=4096,
        max_output_tokens=2048,
        send_reasoning_effort=False,
        send_disable_thinking=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_prompt=False,
        supports_summarization=False,
        supports_notes=False,
        supports_background_context=True,
        supports_glossary=True,
        translate_strategy="xml_batch",
        translate_use_rolling_context=True,
        rolling_context_lines=3,
    ),
    "hy-mt3-scene": ModelProfile(
        id="hy-mt3-scene",
        label="Hy-MT3 · Scene Summary (Hybrid)",
        description="Text-only 2-step translation: first drafts a short topic brief from each batch of lines, then translates via XML <sN> tags using that brief + glossary. Higher consistency than Fast Context, no vision or AI notes.",
        temperature=0.7,
        top_p=0.6,
        top_k=20,
        repeat_penalty=1.05,
        context_tokens=4096,
        max_output_tokens=2048,
        send_reasoning_effort=False,
        send_disable_thinking=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_prompt=True,
        supports_summarization=True,
        supports_notes=False,
        supports_background_context=True,
        supports_glossary=True,
        translate_strategy="scene_grounded",
        translate_use_rolling_context=False,
    ),
    "direct-mt": ModelProfile(
        id="direct-mt",
        label="Direct MT · Line-by-Line (Strict)",
        description="Simplest 1-line-at-a-time text translation with no batching, glossary, background context, or images. Slowest, but safest fallback for strict translation models that break formatting in batches.",
        temperature=0.3,
        top_p=0.9,
        top_k=None,
        repeat_penalty=None,
        context_tokens=4096,
        max_output_tokens=1024,
        send_reasoning_effort=False,
        send_disable_thinking=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_prompt=False,
        supports_summarization=False,
        supports_notes=False,
        supports_background_context=False,
        supports_glossary=False,
        translate_strategy="per_cue",
        translate_use_rolling_context=False,
    ),
}


def _coerce_profile(raw: dict[str, Any]) -> ModelProfile | None:
    pid = str(raw.get("id") or "").strip()
    if not pid:
        return None
    base = BUILTIN_PROFILES.get(pid) or BUILTIN_PROFILES[DEFAULT_PROFILE_ID]
    allowed_fields = {f.name for f in fields(ModelProfile)}
    overrides: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in allowed_fields:
            continue
        if k == "translate_strategy" and v not in VALID_TRANSLATE_STRATEGIES:
            continue
        overrides[k] = v
    if "label" not in overrides:
        overrides["label"] = pid
    merged = {**base.to_dict(), **overrides, "id": pid}
    return ModelProfile(**merged)


def load_custom_profiles(cache_dir: Path | None) -> dict[str, ModelProfile]:
    """Load optional user-defined/overridden profiles from `cache_dir/llm_profiles.json`."""
    if cache_dir is None:
        return {}
    path = cache_dir / "llm_profiles.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    items = data.get("profiles") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return {}
    out: dict[str, ModelProfile] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        prof = _coerce_profile(item)
        if prof is not None:
            out[prof.id] = prof
    return out


def list_profiles(cache_dir: Path | None = None) -> list[ModelProfile]:
    """Return built-in profiles merged with any custom profiles in `cache_dir`."""
    merged = dict(BUILTIN_PROFILES)
    merged.update(load_custom_profiles(cache_dir))
    return list(merged.values())


def resolve_profile(profile_id: str | None, cache_dir: Path | None = None) -> ModelProfile:
    """Resolve a profile ID (falling back to `DEFAULT_PROFILE_ID` when unknown)."""
    cleaned = (profile_id or "").strip()
    custom = load_custom_profiles(cache_dir)
    if cleaned in custom:
        return custom[cleaned]
    if cleaned in BUILTIN_PROFILES:
        return BUILTIN_PROFILES[cleaned]
    return BUILTIN_PROFILES[DEFAULT_PROFILE_ID]


def format_glossary_lines(glossary: str) -> list[str]:
    """Convert flexible glossary input into Hy-MT3 'X translates to Y' reference lines.

    Supports newline or comma-separated `src = dst`, `src -> dst`, `src: dst`,
    or raw descriptive lines.
    """
    raw = (glossary or "").strip()
    if not raw:
        return []
    entries: list[str] = []
    # Split on newlines first; split single-line semicolon-separated pairs too
    for raw_line in raw.replace(";", "\n").splitlines():
        line = raw_line.strip().lstrip("-*").strip()
        if not line:
            continue
        if "translates to" in line.lower() or "翻译成" in line:
            entries.append(line)
            continue
        m = _GLOSSARY_PAIR_RE.match(line)
        if m:
            src, dst = m.group(1).strip(), m.group(2).strip()
            if src and dst:
                entries.append(f"{src} translates to {dst}")
                continue
        entries.append(line)
    return entries
