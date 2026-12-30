"""Centralized configuration for local-transcribe.

All runtime variables (server, cache directories, model, VAD parameters,
export defaults, keyboard shortcuts, and SRT formatting) are defined here
and can be overridden via environment variables or a local `.env` file.
"""

from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Literal

from dotenv import dotenv_values

STT_MODEL_PRESETS: list[dict[str, str]] = [
    {
        "id": "mlx-community/whisper-small-mlx",
        "label": "Small (~459 MB · fast)",
    },
    {
        "id": "mlx-community/whisper-large-v3-turbo-asr-8bit",
        "label": "Large v3 Turbo 8-bit (~864 MB · accurate)",
    },
]


def _get_var(env_map: dict[str, str], key: str) -> str | None:
    raw = os.getenv(key)
    if raw is not None:
        return raw
    return env_map.get(key)


def _env_bool(env_map: dict[str, str], key: str, default: bool) -> bool:
    raw = _get_var(env_map, key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(env_map: dict[str, str], key: str, default: int) -> int:
    raw = _get_var(env_map, key)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _env_float(env_map: dict[str, str], key: str, default: float) -> float:
    raw = _get_var(env_map, key)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


def _env_str(env_map: dict[str, str], key: str, default: str) -> str:
    raw = _get_var(env_map, key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def detect_lan_ip() -> str | None:
    """Return the host's primary outbound LAN IPv4 address if detectable."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return None


def normalize_llm_base_url(raw: str) -> str:
    """Normalize an OpenAI-compatible base URL (scheme + no trailing slash)."""
    cleaned = str(raw or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        cleaned = f"http://{cleaned}"
    return cleaned.rstrip("/")


def runtime_settings_path(cache_dir: Path) -> Path:
    """Return path to runtime UI-editable overrides inside `cache_dir`."""
    return cache_dir / "runtime_settings.json"


_RUNTIME_LLM_KEYS = (
    "llm_base_url",
    "llm_model",
    "llm_profile",
    "llm_vision_base_url",
    "llm_vision_model",
    "llm_api_key",
)

_RUNTIME_MODEL_KEY = "model_id"


def load_runtime_model_override(cache_dir: Path) -> str | None:
    """Load persisted runtime Whisper model override if present."""
    path = runtime_settings_path(cache_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    val = data.get(_RUNTIME_MODEL_KEY)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def save_runtime_model_override(cache_dir: Path, model_id: str) -> Path:
    """Persist last selected Whisper model ID into `cache_dir/runtime_settings.json`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = runtime_settings_path(cache_dir)
    existing: dict[str, str] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = {str(k): str(v) for k, v in loaded.items() if isinstance(v, str)}
        except Exception:
            existing = {}
    existing[_RUNTIME_MODEL_KEY] = str(model_id).strip()
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return path


def load_runtime_llm_overrides(cache_dir: Path) -> dict[str, str]:
    """Load persisted runtime LLM endpoint overrides if present."""
    path = runtime_settings_path(cache_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for key in _RUNTIME_LLM_KEYS:
        if key in data and isinstance(data[key], str):
            out[key] = data[key]
    return out


def save_runtime_llm_overrides(cache_dir: Path, overrides: dict[str, str]) -> Path:
    """Persist runtime LLM endpoint overrides into `cache_dir/runtime_settings.json`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = runtime_settings_path(cache_dir)
    existing: dict[str, str] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = {str(k): str(v) for k, v in loaded.items() if isinstance(v, str)}
        except Exception:
            existing = {}
    for key in _RUNTIME_LLM_KEYS:
        if key in overrides:
            existing[key] = str(overrides[key])
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return path


def update_env_host_setting(project_root: Path, host: str) -> Path:
    """Update or insert `LOCAL_TRANSCRIBE_HOST` in `project_root/.env` preserving comments."""
    env_file = project_root / ".env"
    target_line = f"LOCAL_TRANSCRIBE_HOST={host}"
    if env_file.is_file():
        lines = env_file.read_text(encoding="utf-8").splitlines()
    else:
        example_file = project_root / ".env.example"
        if example_file.is_file():
            lines = example_file.read_text(encoding="utf-8").splitlines()
        else:
            lines = []

    replaced = False
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("LOCAL_TRANSCRIBE_HOST="):
            new_lines.append(target_line)
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        if new_lines and new_lines[-1].strip() != "":
            new_lines.append("")
        new_lines.append(target_line)

    env_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return env_file


@dataclass(frozen=True)
class ShortcutConfig:
    """Keyboard shortcut bindings served to the Web UI."""

    start_stop: str = "Alt+S"
    pause_resume: str = "Alt+P"
    copy_transcript: str = "Alt+C"
    clear_view: str = "Alt+X"
    grab_frame: str = "Alt+G"
    toggle_visual: str = "Alt+V"

    def to_dict(self) -> Dict[str, str]:
        return {
            "start_stop": self.start_stop,
            "pause_resume": self.pause_resume,
            "copy_transcript": self.copy_transcript,
            "clear_view": self.clear_view,
            "grab_frame": self.grab_frame,
            "toggle_visual": self.toggle_visual,
        }


@dataclass(frozen=True)
class Settings:
    """Single source of truth for all local-transcribe settings."""

    project_root: Path

    # Server
    host: str = "127.0.0.1"
    port: int = 8765
    https: bool = False
    max_concurrent_live_sessions: int = 2

    # Storage & Model
    cache_dir: Path = Path("./.cache")
    hf_home: Path = Path("~/.cache/huggingface").expanduser()
    model_id: str = "mlx-community/whisper-small-mlx"
    keep_model_loaded: bool = True
    language: str | None = None

    # Audio & VAD Chunking
    sample_rate: int = 16000
    energy_threshold: float = 0.015
    silence_gap_sec: float = 1.0
    min_speech_sec: float = 0.35
    max_chunk_sec: float = 25.0
    pre_roll_sec: float = 0.25

    # UI & Export
    include_timestamps_default: bool = False
    shortcuts: ShortcutConfig = field(default_factory=ShortcutConfig)

    # Visual Cues
    visual_mode_default: Literal["change", "interval"] = "change"
    visual_poll_interval_sec: float = 2.5
    visual_fixed_interval_sec: float = 15.0
    visual_min_save_gap_sec: float = 2.0
    visual_change_threshold: float = 0.05
    visual_dhash_dup_distance: int = 4
    visual_max_width: int = 1280
    visual_jpeg_quality: int = 82
    visual_max_frames_per_session: int = 300
    srt_extract_frames_default: bool = False
    video_scene_threshold: float = 0.18
    video_fallback_interval_sec: float = 20.0

    # Video -> SRT
    srt_max_chars_per_line: int = 42
    srt_max_lines: int = 2
    max_upload_mb: int = 2048
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    # Phase 2 LLM Pipeline (OpenAI-compatible / llama-server)
    llm_base_url: str = "http://127.0.0.1:9931/v1"
    llm_api_key: str = ""
    llm_model: str = "local-model"
    llm_profile: str = "gemma4"
    llm_vision_base_url: str = ""
    llm_vision_model: str = ""
    llm_timeout_sec: float = 180.0
    llm_context_tokens: int = 16384
    llm_reserved_output_tokens: int = 2048
    llm_temperature: float = 1.0
    llm_top_p: float = 0.95
    llm_top_k: int = 64
    llm_repeat_penalty: float = 1.1
    llm_notes_reasoning_effort: str = "none"
    llm_translate_reasoning_effort: str = "none"
    llm_disable_thinking: bool = True
    llm_enable_vision: bool = True
    llm_tokens_per_image: int = 900
    llm_max_images_per_chunk: int = 5
    llm_image_max_width: int = 1024
    llm_srt_batch_size: int = 10
    llm_srt_frames_per_batch: int = 2
    llm_cooldown_every_n_batches: int = 3
    llm_cooldown_sec: float = 60.0
    llm_auto_unload_whisper: bool = True
    llm_save_trace: bool = True

    @property
    def sessions_dir(self) -> Path:
        return self.cache_dir / "sessions"

    @property
    def uploads_dir(self) -> Path:
        return self.cache_dir / "uploads"

    @property
    def jobs_dir(self) -> Path:
        return self.cache_dir / "jobs"

    @property
    def certs_dir(self) -> Path:
        return self.cache_dir / "certs"

    @property
    def bin_dir(self) -> Path:
        return self.cache_dir / "bin"

    def ensure_cache_dirs(self) -> None:
        """Create all unified cache subdirectories if they do not exist."""
        for directory in (
            self.cache_dir,
            self.sessions_dir,
            self.uploads_dir,
            self.jobs_dir,
            self.certs_dir,
            self.bin_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def to_client_config(self) -> dict:
        """Return safe runtime configuration consumed by the Web UI."""
        stt_models = [dict(item) for item in STT_MODEL_PRESETS]
        if self.model_id and not any(m["id"] == self.model_id for m in stt_models):
            stt_models.append({"id": self.model_id, "label": self.model_id})
        return {
            "server": {
                "host": self.host,
                "port": self.port,
                "https": self.https,
            },
            "model_id": self.model_id,
            "stt_models": stt_models,
            "language": self.language or "",
            "sample_rate": self.sample_rate,
            "max_concurrent_live_sessions": self.max_concurrent_live_sessions,
            "vad": {
                "energy_threshold": self.energy_threshold,
                "silence_gap_sec": self.silence_gap_sec,
                "min_speech_sec": self.min_speech_sec,
                "max_chunk_sec": self.max_chunk_sec,
                "pre_roll_sec": self.pre_roll_sec,
            },
            "include_timestamps_default": self.include_timestamps_default,
            "shortcuts": self.shortcuts.to_dict(),
            "visual": {
                "mode_default": self.visual_mode_default,
                "poll_interval_sec": self.visual_poll_interval_sec,
                "fixed_interval_sec": self.visual_fixed_interval_sec,
                "min_save_gap_sec": self.visual_min_save_gap_sec,
                "change_threshold": self.visual_change_threshold,
                "max_width": self.visual_max_width,
                "jpeg_quality": self.visual_jpeg_quality,
                "max_frames_per_session": self.visual_max_frames_per_session,
                "srt_extract_frames_default": self.srt_extract_frames_default,
            },
            "max_upload_mb": self.max_upload_mb,
            "llm": {
                "base_url": self.llm_base_url,
                "model": self.llm_model,
                "profile": self.llm_profile,
                "vision_base_url": self.llm_vision_base_url,
                "vision_model": self.llm_vision_model,
                "has_api_key": bool(self.llm_api_key.strip()),
                "context_tokens": self.llm_context_tokens,
                "reserved_output_tokens": self.llm_reserved_output_tokens,
                "temperature": self.llm_temperature,
                "top_p": self.llm_top_p,
                "top_k": self.llm_top_k,
                "repeat_penalty": self.llm_repeat_penalty,
                "enable_vision": self.llm_enable_vision,
                "notes_reasoning_effort": self.llm_notes_reasoning_effort,
                "translate_reasoning_effort": self.llm_translate_reasoning_effort,
                "srt_batch_size": self.llm_srt_batch_size,
                "srt_frames_per_batch": self.llm_srt_frames_per_batch,
                "cooldown_every_n_batches": self.llm_cooldown_every_n_batches,
                "cooldown_sec": self.llm_cooldown_sec,
                "auto_unload_whisper": self.llm_auto_unload_whisper,
                "save_trace": self.llm_save_trace,
            },
        }


def load_settings(project_root: Path | None = None) -> Settings:
    """Load settings from `.env` (if present) and environment variables."""
    root = (project_root or Path.cwd()).resolve()
    env_file = root / ".env"
    env_map: dict[str, str] = {}
    if env_file.is_file():
        env_map = {k: v for k, v in dotenv_values(env_file).items() if v is not None}

    raw_cache = _env_str(env_map, "LOCAL_TRANSCRIBE_CACHE_DIR", "./.cache")
    cache_path = Path(raw_cache).expanduser()
    if not cache_path.is_absolute():
        cache_path = (root / cache_path).resolve()

    hf_home = Path(_env_str(env_map, "HF_HOME", "~/.cache/huggingface")).expanduser()
    # Propagate HF_HOME so huggingface_hub / mlx_audio use the shared cache
    os.environ.setdefault("HF_HOME", str(hf_home))

    lang_raw = (_get_var(env_map, "LOCAL_TRANSCRIBE_LANGUAGE") or "").strip()
    language = lang_raw if lang_raw else None

    shortcuts = ShortcutConfig(
        start_stop=_env_str(env_map, "LOCAL_TRANSCRIBE_SHORTCUT_START_STOP", "Alt+S"),
        pause_resume=_env_str(env_map, "LOCAL_TRANSCRIBE_SHORTCUT_PAUSE", "Alt+P"),
        copy_transcript=_env_str(env_map, "LOCAL_TRANSCRIBE_SHORTCUT_COPY", "Alt+C"),
        clear_view=_env_str(env_map, "LOCAL_TRANSCRIBE_SHORTCUT_CLEAR", "Alt+X"),
        grab_frame=_env_str(env_map, "LOCAL_TRANSCRIBE_SHORTCUT_GRAB_FRAME", "Alt+G"),
        toggle_visual=_env_str(env_map, "LOCAL_TRANSCRIBE_SHORTCUT_VISUAL_TOGGLE", "Alt+V"),
    )

    raw_visual_mode = _env_str(env_map, "LOCAL_TRANSCRIBE_VISUAL_MODE_DEFAULT", "change").lower()
    visual_mode_default: Literal["change", "interval"] = (
        "interval" if raw_visual_mode == "interval" else "change"
    )

    runtime_overrides = load_runtime_llm_overrides(cache_path)
    persisted_model_id = load_runtime_model_override(cache_path)
    model_id = (
        persisted_model_id
        if persisted_model_id
        else _env_str(env_map, "LOCAL_TRANSCRIBE_MODEL", "mlx-community/whisper-small-mlx")
    )
    llm_base_url = (
        normalize_llm_base_url(runtime_overrides["llm_base_url"])
        if "llm_base_url" in runtime_overrides and runtime_overrides["llm_base_url"].strip()
        else normalize_llm_base_url(
            _env_str(env_map, "LOCAL_TRANSCRIBE_LLM_BASE_URL", Settings.llm_base_url)
        )
    ) or Settings.llm_base_url
    llm_api_key = (
        runtime_overrides["llm_api_key"]
        if "llm_api_key" in runtime_overrides
        else _env_str(env_map, "LOCAL_TRANSCRIBE_LLM_API_KEY", "")
    )
    llm_model = (
        runtime_overrides["llm_model"].strip() or "local-model"
        if "llm_model" in runtime_overrides
        else _env_str(env_map, "LOCAL_TRANSCRIBE_LLM_MODEL", "local-model")
    )
    llm_profile = (
        runtime_overrides["llm_profile"].strip() or "gemma4"
        if "llm_profile" in runtime_overrides
        else _env_str(env_map, "LOCAL_TRANSCRIBE_LLM_PROFILE", "gemma4")
    )
    llm_vision_base_url = (
        normalize_llm_base_url(runtime_overrides["llm_vision_base_url"])
        if "llm_vision_base_url" in runtime_overrides
        else normalize_llm_base_url(_env_str(env_map, "LOCAL_TRANSCRIBE_LLM_VISION_BASE_URL", ""))
    )
    llm_vision_model = (
        runtime_overrides["llm_vision_model"].strip()
        if "llm_vision_model" in runtime_overrides
        else _env_str(env_map, "LOCAL_TRANSCRIBE_LLM_VISION_MODEL", "")
    )

    settings = Settings(
        project_root=root,
        host=_env_str(env_map, "LOCAL_TRANSCRIBE_HOST", "127.0.0.1"),
        port=_env_int(env_map, "LOCAL_TRANSCRIBE_PORT", 8765),
        https=_env_bool(env_map, "LOCAL_TRANSCRIBE_HTTPS", False),
        max_concurrent_live_sessions=max(
            1, _env_int(env_map, "LOCAL_TRANSCRIBE_MAX_LIVE_SESSIONS", 2)
        ),
        cache_dir=cache_path,
        hf_home=hf_home,
        model_id=model_id,
        keep_model_loaded=_env_bool(env_map, "LOCAL_TRANSCRIBE_KEEP_MODEL_LOADED", True),
        language=language,
        sample_rate=_env_int(env_map, "LOCAL_TRANSCRIBE_SAMPLE_RATE", 16000),
        energy_threshold=_env_float(env_map, "LOCAL_TRANSCRIBE_ENERGY_THRESHOLD", 0.015),
        silence_gap_sec=_env_float(env_map, "LOCAL_TRANSCRIBE_SILENCE_GAP_SEC", 1.0),
        min_speech_sec=_env_float(env_map, "LOCAL_TRANSCRIBE_MIN_SPEECH_SEC", 0.35),
        max_chunk_sec=_env_float(env_map, "LOCAL_TRANSCRIBE_MAX_CHUNK_SEC", 25.0),
        pre_roll_sec=_env_float(env_map, "LOCAL_TRANSCRIBE_PRE_ROLL_SEC", 0.25),
        include_timestamps_default=_env_bool(
            env_map, "LOCAL_TRANSCRIBE_INCLUDE_TIMESTAMPS_DEFAULT", False
        ),
        shortcuts=shortcuts,
        visual_mode_default=visual_mode_default,
        visual_poll_interval_sec=_env_float(
            env_map, "LOCAL_TRANSCRIBE_VISUAL_POLL_INTERVAL_SEC", 2.5
        ),
        visual_fixed_interval_sec=_env_float(
            env_map, "LOCAL_TRANSCRIBE_VISUAL_FIXED_INTERVAL_SEC", 15.0
        ),
        visual_min_save_gap_sec=_env_float(
            env_map, "LOCAL_TRANSCRIBE_VISUAL_MIN_SAVE_GAP_SEC", 2.0
        ),
        visual_change_threshold=_env_float(
            env_map, "LOCAL_TRANSCRIBE_VISUAL_CHANGE_THRESHOLD", 0.05
        ),
        visual_dhash_dup_distance=_env_int(
            env_map, "LOCAL_TRANSCRIBE_VISUAL_DHASH_DUP_DISTANCE", 4
        ),
        visual_max_width=_env_int(env_map, "LOCAL_TRANSCRIBE_VISUAL_MAX_WIDTH", 1280),
        visual_jpeg_quality=_env_int(env_map, "LOCAL_TRANSCRIBE_VISUAL_JPEG_QUALITY", 82),
        visual_max_frames_per_session=_env_int(
            env_map, "LOCAL_TRANSCRIBE_VISUAL_MAX_FRAMES", 300
        ),
        srt_extract_frames_default=_env_bool(
            env_map, "LOCAL_TRANSCRIBE_SRT_EXTRACT_FRAMES_DEFAULT", False
        ),
        video_scene_threshold=_env_float(
            env_map, "LOCAL_TRANSCRIBE_VIDEO_SCENE_THRESHOLD", 0.18
        ),
        video_fallback_interval_sec=_env_float(
            env_map, "LOCAL_TRANSCRIBE_VIDEO_FALLBACK_INTERVAL_SEC", 20.0
        ),
        srt_max_chars_per_line=_env_int(env_map, "LOCAL_TRANSCRIBE_SRT_MAX_CHARS_PER_LINE", 42),
        srt_max_lines=_env_int(env_map, "LOCAL_TRANSCRIBE_SRT_MAX_LINES", 2),
        max_upload_mb=_env_int(env_map, "LOCAL_TRANSCRIBE_MAX_UPLOAD_MB", 2048),
        ffmpeg_bin=_env_str(env_map, "LOCAL_TRANSCRIBE_FFMPEG_BIN", "ffmpeg"),
        ffprobe_bin=_env_str(env_map, "LOCAL_TRANSCRIBE_FFPROBE_BIN", "ffprobe"),
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        llm_profile=llm_profile,
        llm_vision_base_url=llm_vision_base_url,
        llm_vision_model=llm_vision_model,
        llm_timeout_sec=_env_float(env_map, "LOCAL_TRANSCRIBE_LLM_TIMEOUT_SEC", 180.0),
        llm_context_tokens=max(
            2048, _env_int(env_map, "LOCAL_TRANSCRIBE_LLM_CONTEXT_TOKENS", 16384)
        ),
        llm_reserved_output_tokens=max(
            256, _env_int(env_map, "LOCAL_TRANSCRIBE_LLM_RESERVED_OUTPUT_TOKENS", 2048)
        ),
        llm_temperature=_env_float(env_map, "LOCAL_TRANSCRIBE_LLM_TEMPERATURE", 1.0),
        llm_top_p=min(
            1.0, max(0.0, _env_float(env_map, "LOCAL_TRANSCRIBE_LLM_TOP_P", 0.95))
        ),
        llm_top_k=max(0, _env_int(env_map, "LOCAL_TRANSCRIBE_LLM_TOP_K", 64)),
        llm_repeat_penalty=max(
            0.0, _env_float(env_map, "LOCAL_TRANSCRIBE_LLM_REPEAT_PENALTY", 1.1)
        ),
        llm_notes_reasoning_effort=_env_str(
            env_map, "LOCAL_TRANSCRIBE_LLM_NOTES_REASONING_EFFORT", "none"
        ).lower(),
        llm_translate_reasoning_effort=_env_str(
            env_map, "LOCAL_TRANSCRIBE_LLM_TRANSLATE_REASONING_EFFORT", "none"
        ).lower(),
        llm_disable_thinking=_env_bool(
            env_map, "LOCAL_TRANSCRIBE_LLM_DISABLE_THINKING", True
        ),
        llm_enable_vision=_env_bool(env_map, "LOCAL_TRANSCRIBE_LLM_ENABLE_VISION", True),
        llm_tokens_per_image=max(
            128, _env_int(env_map, "LOCAL_TRANSCRIBE_LLM_TOKENS_PER_IMAGE", 900)
        ),
        llm_max_images_per_chunk=max(
            0, _env_int(env_map, "LOCAL_TRANSCRIBE_LLM_MAX_IMAGES_PER_CHUNK", 5)
        ),
        llm_image_max_width=max(
            320, _env_int(env_map, "LOCAL_TRANSCRIBE_LLM_IMAGE_MAX_WIDTH", 1024)
        ),
        llm_srt_batch_size=max(
            1, _env_int(env_map, "LOCAL_TRANSCRIBE_LLM_SRT_BATCH_SIZE", 10)
        ),
        llm_srt_frames_per_batch=max(
            0, _env_int(env_map, "LOCAL_TRANSCRIBE_LLM_SRT_FRAMES_PER_BATCH", 2)
        ),
        llm_cooldown_every_n_batches=max(
            0, _env_int(env_map, "LOCAL_TRANSCRIBE_LLM_COOLDOWN_EVERY_N", 3)
        ),
        llm_cooldown_sec=max(
            0.0, _env_float(env_map, "LOCAL_TRANSCRIBE_LLM_COOLDOWN_SEC", 60.0)
        ),
        llm_auto_unload_whisper=_env_bool(
            env_map, "LOCAL_TRANSCRIBE_LLM_AUTO_UNLOAD_WHISPER", True
        ),
        llm_save_trace=_env_bool(
            env_map, "LOCAL_TRANSCRIBE_LLM_SAVE_TRACE", True
        ),
    )
    settings.ensure_cache_dirs()
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached process-wide settings."""
    return load_settings()
