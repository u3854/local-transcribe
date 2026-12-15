"""Unified OpenAI-compatible HTTP client targeting local llama-server or Web APIs."""

from __future__ import annotations

import base64
import math
import re
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import httpx
from PIL import Image, ImageOps

from local_transcribe.config import Settings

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

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        disable_thinking: bool | None = None,
        use_vision: bool = False,
    ) -> str:
        """Send a chat completion request with graceful fallback for vendor parameters."""
        base_url, model, api_key = self.endpoint_config(use_vision=use_vision)
        url = f"{base_url}/chat/completions"

        temp = self.settings.llm_temperature if temperature is None else float(temperature)
        out_tokens = (
            self.settings.llm_reserved_output_tokens
            if max_tokens is None
            else int(max_tokens)
        )
        effort = normalize_reasoning_effort(reasoning_effort)
        should_disable_thinking = (
            self.settings.llm_disable_thinking
            if disable_thinking is None
            else bool(disable_thinking)
        )

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": out_tokens,
            "stream": False,
        }
        if effort is not None:
            payload["reasoning_effort"] = effort
        if should_disable_thinking and (effort in (None, "none", "minimal")):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if response_format is not None:
            payload["response_format"] = response_format

        resp_json = self._post_with_fallbacks(url, api_key, payload)
        choices = resp_json.get("choices") or []
        if not choices:
            raise LlmClientError("LLM returned no choices in response.")
        message = choices[0].get("message") or {}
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
        return strip_reasoning_tags(raw_text)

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
                fmt = attempt_payload.get("response_format")
                if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
                    attempt_payload["response_format"] = {"type": "json_object"}
                    continue
                if "response_format" in attempt_payload:
                    attempt_payload.pop("response_format", None)
                    continue

            raise LlmClientError(f"LLM API error ({resp.status_code}): {resp.text[:400]}")
