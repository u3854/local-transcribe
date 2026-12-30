"""Unified OpenAI-compatible HTTP client targeting local llama-server or Web APIs."""

from __future__ import annotations

import base64
import math
import re
import threading
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import httpx
from PIL import Image, ImageOps

from local_transcribe.config import Settings
from local_transcribe.llm.profiles import DEFAULT_PROFILE_ID, ModelProfile, resolve_profile

_THINK_BLOCK_RE = re.compile(
    r"<(?:think|thought|\|thought\|)>.*?<(?:\/(?:think|thought)|\|\/?thought\|)>",
    re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_THINK_RE = re.compile(
    r"^\s*<(?:think|thought|\|thought\|)>.*?(?=\n\n|\Z)",
    re.DOTALL | re.IGNORECASE,
)


class LlmClientError(RuntimeError):
    """User-facing error raised when an LLM API call fails or is unreachable."""


def cooperative_cooldown(
    seconds: float,
    *,
    cancel_event: threading.Event | None = None,
    on_tick: Callable[[int], None] | None = None,
) -> bool:
    """Sleep `seconds` in <=1s increments so thermal rests stay responsive to cancel.

    Returns False if `cancel_event` was set during the pause, True otherwise.
    """
    if seconds <= 0:
        return True
    deadline = time.monotonic() + float(seconds)
    last_reported = -1
    while True:
        if cancel_event and cancel_event.is_set():
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return True
        rem_ceil = int(math.ceil(remaining))
        if on_tick and rem_ceil != last_reported:
            last_reported = rem_ceil
            on_tick(rem_ceil)
        step = min(1.0, remaining)
        if cancel_event is not None:
            if cancel_event.wait(timeout=step):
                return False
        else:
            time.sleep(step)


def strip_reasoning_tags(text: str) -> str:
    """Remove leaked model thinking tags such as <think>...</think> or <thought>...</thought>."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think" in cleaned.lower() or "<thought" in cleaned.lower():
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def normalize_reasoning_effort(value: str | None) -> str | None:
    """Normalize UI/config reasoning values ('0' -> 'none', blank -> None)."""
    if value is None:
        return None
    raw = str(value).strip().lower()
    if not raw:
        return None
    if raw in {"0", "off", "false", "disabled", "none"}:
        return "none"
    if raw in {"minimal", "low", "medium", "high"}:
        return raw
    return raw


def encode_image_data_url(
    image_path: Path,
    *,
    max_width: int = 1024,
    jpeg_quality: int = 82,
) -> str:
    """Load an image, resize safely for VLM token efficiency, and encode as data URL JPEG."""
    with Image.open(image_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        if max_width > 0 and img.width > max_width:
            ratio = max_width / float(img.width)
            new_height = max(1, int(round(img.height * ratio)))
            img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _sanitize_messages_for_trace(
    messages: list[dict[str, Any]],
    *,
    frames_meta: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strip heavy base64 image URLs from trace messages and return lightweight frame refs."""
    sanitized: list[dict[str, Any]] = []
    attached_frames: list[dict[str, Any]] = []
    img_idx = 0
    meta_list = frames_meta or []

    for msg in messages:
        role = str(msg.get("role", ""))
        content = msg.get("content")
        if isinstance(content, list):
            clean_parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    clean_parts.append({"type": "text", "text": str(part)})
                    continue
                if part.get("type") == "image_url":
                    meta = (
                        dict(meta_list[img_idx])
                        if img_idx < len(meta_list) and isinstance(meta_list[img_idx], dict)
                        else {}
                    )
                    img_idx += 1
                    raw_url = str((part.get("image_url") or {}).get("url", ""))
                    if raw_url.startswith("data:") and "data_size_chars" not in meta:
                        meta["data_size_chars"] = len(raw_url)
                    if meta.get("filename"):
                        attached_frames.append(meta)
                    clean_parts.append({"type": "image_ref", **meta})
                else:
                    clean_parts.append(dict(part))
            sanitized.append({"role": role, "content": clean_parts})
        else:
            sanitized.append({"role": role, "content": str(content or "")})
    return sanitized, attached_frames


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return round(float(val), 2)
    except (TypeError, ValueError):
        return None


class LlmTraceRecorder:
    """Thread-safe collector for LLM call prompts, responses, token usage, and timings."""

    def __init__(
        self,
        *,
        kind: str,
        target_id: str,
        model_id: str = "",
        profile_id: str = "",
        strategy: str = "",
        record_prompts: bool = True,
    ) -> None:
        self.kind = kind
        self.target_id = target_id
        self.model_id = model_id
        self.profile_id = profile_id
        self.strategy = strategy
        self.record_prompts = record_prompts
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self._steps: list[dict[str, Any]] = []
        self._cooldown_ms: float = 0.0
        self._cooldowns: list[dict[str, Any]] = []

    def add_cooldown(self, seconds: float, *, reason: str = "") -> None:
        if seconds <= 0:
            return
        ms = round(float(seconds) * 1000.0, 1)
        with self._lock:
            self._cooldown_ms += ms
            self._cooldowns.append({"duration_ms": ms, "reason": reason})

    def record_call(
        self,
        *,
        stage: str,
        label: str,
        model: str,
        use_vision: bool,
        temperature: float,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        max_tokens: int,
        reasoning_effort: str | None,
        messages: list[dict[str, Any]],
        latency_ms: float,
        status: str = "ok",
        output: str = "",
        raw_output: str | None = None,
        finish_reason: str | None = None,
        usage: dict[str, Any] | None = None,
        timings: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        error: str | None = None,
        trace_meta: dict[str, Any] | None = None,
    ) -> None:
        sanitized_msgs, attached_frames = _sanitize_messages_for_trace(
            messages,
            frames_meta=(trace_meta or {}).get("frames"),
        )
        u = usage or {}
        prompt_tokens = _safe_int(u.get("prompt_tokens"))
        completion_tokens = _safe_int(u.get("completion_tokens"))
        total_tokens = _safe_int(u.get("total_tokens"))
        if total_tokens is None and (prompt_tokens is not None or completion_tokens is not None):
            total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

        t = timings or {}
        clean_timings = {
            k: v
            for k, v in {
                "prompt_n": _safe_int(t.get("prompt_n")),
                "prompt_ms": _safe_float(t.get("prompt_ms")),
                "prompt_per_second": _safe_float(t.get("prompt_per_second")),
                "predicted_n": _safe_int(t.get("predicted_n")),
                "predicted_ms": _safe_float(t.get("predicted_ms")),
                "predicted_per_second": _safe_float(t.get("predicted_per_second")),
            }.items()
            if v is not None
        }

        with self._lock:
            step_idx = len(self._steps) + 1
            entry: dict[str, Any] = {
                "step_index": step_idx,
                "stage": stage or f"step_{step_idx}",
                "label": label or stage or f"Step {step_idx}",
                "recorded_at": datetime.now().isoformat(timespec="seconds"),
                "status": status,
                "model": model,
                "use_vision": use_vision,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "repeat_penalty": repeat_penalty,
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort or "default",
                "latency_ms": round(float(latency_ms), 1),
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "timings": clean_timings or None,
                "attached_frames": attached_frames,
                "error": error,
            }
            if response_format is not None:
                entry["response_format_type"] = str(response_format.get("type", "json"))
            if self.record_prompts:
                entry["messages"] = sanitized_msgs
                entry["output"] = output
                if raw_output is not None and raw_output.strip() != output.strip():
                    entry["raw_output"] = raw_output
            self._steps.append(entry)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            steps = list(self._steps)
            cooldown_ms = round(self._cooldown_ms, 1)

        call_count = len(steps)
        error_count = sum(1 for s in steps if s.get("status") == "error")
        retry_count = sum(1 for s in steps if "retry" in str(s.get("stage", "")))
        prompt_tokens = sum(s.get("prompt_tokens") or 0 for s in steps)
        completion_tokens = sum(s.get("completion_tokens") or 0 for s in steps)
        total_tokens = sum(s.get("total_tokens") or 0 for s in steps)
        inference_ms = round(sum(float(s.get("latency_ms") or 0.0) for s in steps), 1)
        wall_ms = round((time.perf_counter() - self._t0) * 1000.0, 1)
        gen_speeds = [
            float((s.get("timings") or {}).get("predicted_per_second"))
            for s in steps
            if (s.get("timings") or {}).get("predicted_per_second")
        ]
        avg_tps = round(sum(gen_speeds) / len(gen_speeds), 1) if gen_speeds else None
        if avg_tps is None and completion_tokens > 0 and inference_ms > 0:
            avg_tps = round(completion_tokens / (inference_ms / 1000.0), 1)

        return {
            "call_count": call_count,
            "error_count": error_count,
            "retry_count": retry_count,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "inference_ms": inference_ms,
            "cooldown_ms": cooldown_ms,
            "wall_ms": wall_ms,
            "avg_tokens_per_sec": avg_tps,
        }

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            steps = list(self._steps)
            cooldowns = list(self._cooldowns)
        return {
            "kind": self.kind,
            "target_id": self.target_id,
            "model_id": self.model_id,
            "profile_id": self.profile_id,
            "strategy": self.strategy,
            "created_at": self.created_at,
            "summary": self.summary(),
            "cooldowns": cooldowns,
            "steps": steps,
        }


class OpenAICompatClient:
    """Zero-SDK client for OpenAI-compatible `/v1/chat/completions` endpoints."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self._transport = transport

    def update_settings(self, settings: Settings) -> None:
        """Swap active runtime settings so URL/model/key edits apply immediately."""
        self.settings = settings

    def endpoint_config(self, *, use_vision: bool = False) -> tuple[str, str, str]:
        """Return `(base_url, model, api_key)` for text or vision requests."""
        base_url = (
            (self.settings.llm_vision_base_url or self.settings.llm_base_url)
            if use_vision
            else self.settings.llm_base_url
        ).rstrip("/")
        model = (
            (self.settings.llm_vision_model or self.settings.llm_model)
            if use_vision
            else self.settings.llm_model
        ).strip() or "local-model"
        api_key = self.settings.llm_api_key.strip()
        return base_url, model, api_key

    def _headers(self, api_key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _new_client(self, *, timeout: float) -> httpx.Client:
        kwargs: dict[str, Any] = {"timeout": timeout}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    def check_health(self, *, use_vision: bool = False) -> dict[str, Any]:
        """Probe GET `<base_url>/models` to inspect reachability and active model IDs."""
        base_url, model, api_key = self.endpoint_config(use_vision=use_vision)
        url = f"{base_url}/models"
        try:
            with self._new_client(timeout=5.0) as client:
                resp = client.get(url, headers=self._headers(api_key))
            if resp.status_code >= 400:
                return {
                    "reachable": False,
                    "base_url": base_url,
                    "configured_model": model,
                    "available_models": [],
                    "error": f"HTTP {resp.status_code}: {resp.text[:240]}",
                }
            data = resp.json()
            models: list[str] = []
            for item in data.get("data", []):
                if isinstance(item, dict) and item.get("id"):
                    models.append(str(item["id"]))
            return {
                "reachable": True,
                "base_url": base_url,
                "configured_model": model,
                "available_models": models,
                "error": None,
            }
        except httpx.ConnectError:
            return {
                "reachable": False,
                "base_url": base_url,
                "configured_model": model,
                "available_models": [],
                "error": f"Could not connect to {base_url}. Is llama-server running?",
            }
        except Exception as exc:
            return {
                "reachable": False,
                "base_url": base_url,
                "configured_model": model,
                "available_models": [],
                "error": str(exc),
            }

    def active_profile(self) -> ModelProfile:
        """Return the active `ModelProfile` resolved from settings & custom overrides."""
        return resolve_profile(self.settings.llm_profile, self.settings.cache_dir)

    def get_server_props(self, *, use_vision: bool = False) -> dict[str, Any] | None:
        """Best-effort probe of llama-server `/props` for live `n_ctx` & `modalities`."""
        base_url, _model, api_key = self.endpoint_config(use_vision=use_vision)
        origin = base_url[:-3] if base_url.endswith("/v1") else base_url
        url = f"{origin.rstrip('/')}/props"
        try:
            with self._new_client(timeout=3.0) as client:
                resp = client.get(url, headers=self._headers(api_key))
            if resp.status_code >= 400:
                return None
            data = resp.json()
            if not isinstance(data, dict):
                return None
            dgs = data.get("default_generation_settings") or {}
            modalities = data.get("modalities")
            return {
                "n_ctx": _safe_int(dgs.get("n_ctx")),
                "modalities": modalities if isinstance(modalities, dict) else None,
            }
        except Exception:
            return None

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        disable_thinking: bool | None = None,
        use_vision: bool = False,
        trace: LlmTraceRecorder | None = None,
        trace_stage: str = "",
        trace_label: str = "",
        trace_meta: dict[str, Any] | None = None,
    ) -> str:
        """Send a chat completion request with profile-aware defaults, fallback, and tracing."""
        base_url, model, api_key = self.endpoint_config(use_vision=use_vision)
        url = f"{base_url}/chat/completions"
        profile = self.active_profile()
        use_settings_defaults = profile.id == DEFAULT_PROFILE_ID

        if temperature is not None:
            temp = float(temperature)
        elif not use_settings_defaults and profile.temperature is not None:
            temp = float(profile.temperature)
        else:
            temp = self.settings.llm_temperature

        if top_p is not None:
            eff_top_p = float(top_p)
        elif not use_settings_defaults and profile.top_p is not None:
            eff_top_p = float(profile.top_p)
        else:
            eff_top_p = self.settings.llm_top_p

        if top_k is not None:
            eff_top_k: int | None = int(top_k)
        elif not use_settings_defaults:
            eff_top_k = int(profile.top_k) if profile.top_k is not None else None
        else:
            eff_top_k = self.settings.llm_top_k

        if repeat_penalty is not None:
            eff_repeat_penalty: float | None = float(repeat_penalty)
        elif not use_settings_defaults:
            eff_repeat_penalty = (
                float(profile.repeat_penalty) if profile.repeat_penalty is not None else None
            )
        else:
            eff_repeat_penalty = self.settings.llm_repeat_penalty

        if max_tokens is not None:
            out_tokens = int(max_tokens)
        elif not use_settings_defaults:
            out_tokens = int(profile.max_output_tokens)
        else:
            out_tokens = self.settings.llm_reserved_output_tokens

        effort = (
            normalize_reasoning_effort(reasoning_effort)
            if profile.send_reasoning_effort
            else None
        )
        should_disable_thinking = (
            False
            if not profile.send_disable_thinking
            else (
                self.settings.llm_disable_thinking
                if disable_thinking is None
                else bool(disable_thinking)
            )
        )
        eff_response_format = response_format
        if (
            eff_response_format is not None
            and not profile.supports_json_schema
            and eff_response_format.get("type") == "json_schema"
        ):
            eff_response_format = None

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temp,
            "top_p": eff_top_p,
            "max_tokens": out_tokens,
            "stream": False,
        }
        if eff_top_k is not None and eff_top_k > 0:
            payload["top_k"] = eff_top_k
        if eff_repeat_penalty is not None and eff_repeat_penalty > 0:
            payload["repeat_penalty"] = eff_repeat_penalty
        if effort is not None:
            payload["reasoning_effort"] = effort
        if should_disable_thinking and (effort in (None, "none", "minimal")):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if eff_response_format is not None:
            payload["response_format"] = eff_response_format

        trace_top_k = eff_top_k if (eff_top_k is not None and eff_top_k > 0) else None
        trace_repeat = (
            eff_repeat_penalty
            if (eff_repeat_penalty is not None and eff_repeat_penalty > 0)
            else None
        )

        t0 = time.perf_counter()
        try:
            resp_json = self._post_with_fallbacks(url, api_key, payload)
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if trace is not None:
                trace.record_call(
                    stage=trace_stage,
                    label=trace_label,
                    model=model,
                    use_vision=use_vision,
                    temperature=temp,
                    top_p=eff_top_p,
                    top_k=trace_top_k,
                    repeat_penalty=trace_repeat,
                    max_tokens=out_tokens,
                    reasoning_effort=effort,
                    messages=messages,
                    latency_ms=latency_ms,
                    status="error",
                    response_format=eff_response_format,
                    error=str(exc),
                    trace_meta=trace_meta,
                )
            raise

        latency_ms = (time.perf_counter() - t0) * 1000.0
        choices = resp_json.get("choices") or []
        if not choices:
            if trace is not None:
                trace.record_call(
                    stage=trace_stage,
                    label=trace_label,
                    model=model,
                    use_vision=use_vision,
                    temperature=temp,
                    top_p=eff_top_p,
                    top_k=trace_top_k,
                    repeat_penalty=trace_repeat,
                    max_tokens=out_tokens,
                    reasoning_effort=effort,
                    messages=messages,
                    latency_ms=latency_ms,
                    status="error",
                    usage=resp_json.get("usage"),
                    timings=resp_json.get("timings"),
                    response_format=eff_response_format,
                    error="LLM returned no choices in response.",
                    trace_meta=trace_meta,
                )
            raise LlmClientError("LLM returned no choices in response.")

        first = choices[0]
        message = first.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            raw_text = "\n".join(parts)
        else:
            raw_text = str(content or "")
        cleaned = strip_reasoning_tags(raw_text)

        if trace is not None:
            trace.record_call(
                stage=trace_stage,
                label=trace_label,
                model=str(resp_json.get("model") or model),
                use_vision=use_vision,
                temperature=temp,
                top_p=eff_top_p,
                top_k=trace_top_k,
                repeat_penalty=trace_repeat,
                max_tokens=out_tokens,
                reasoning_effort=effort,
                messages=messages,
                latency_ms=latency_ms,
                status="ok",
                output=cleaned,
                raw_output=raw_text,
                finish_reason=first.get("finish_reason"),
                usage=resp_json.get("usage"),
                timings=resp_json.get("timings"),
                response_format=eff_response_format,
                trace_meta=trace_meta,
            )
        return cleaned

    def _post_with_fallbacks(
        self,
        url: str,
        api_key: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Retry automatically on HTTP 400/422 caused by vendor-specific schema or reasoning keys."""
        attempt_payload = dict(payload)
        while True:
            try:
                with self._new_client(timeout=self.settings.llm_timeout_sec) as client:
                    resp = client.post(
                        url,
                        headers=self._headers(api_key),
                        json=attempt_payload,
                    )
            except httpx.ConnectError as exc:
                raise LlmClientError(
                    f"Cannot reach LLM server at {url}. Start llama-server or verify LOCAL_TRANSCRIBE_LLM_BASE_URL."
                ) from exc
            except httpx.TimeoutException as exc:
                raise LlmClientError(
                    f"LLM request timed out after {self.settings.llm_timeout_sec:.0f}s."
                ) from exc

            if resp.status_code < 400:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise LlmClientError(f"Invalid JSON returned by LLM: {resp.text[:300]}") from exc

            # Graceful degradation if an OpenAI-compatible host rejects optional fields
            if resp.status_code in (400, 422):
                if "chat_template_kwargs" in attempt_payload:
                    attempt_payload.pop("chat_template_kwargs", None)
                    continue
                if "reasoning_effort" in attempt_payload:
                    attempt_payload.pop("reasoning_effort", None)
                    continue
                if "repeat_penalty" in attempt_payload:
                    attempt_payload.pop("repeat_penalty", None)
                    continue
                if "top_k" in attempt_payload:
                    attempt_payload.pop("top_k", None)
                    continue
                fmt = attempt_payload.get("response_format")
                if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
                    attempt_payload["response_format"] = {"type": "json_object"}
                    continue
                if "response_format" in attempt_payload:
                    attempt_payload.pop("response_format", None)
                    continue

            raise LlmClientError(f"LLM API error ({resp.status_code}): {resp.text[:400]}")
