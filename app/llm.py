from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Protocol

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_HTTP_TIMEOUT_SECONDS = 20.0
DEFAULT_RETRY_DELAY_SECONDS = 0.5
DEFAULT_RATE_LIMIT_FALLBACK_SECONDS = 5.0
MAX_RATE_LIMIT_RETRY_AFTER_SECONDS = 20.0


def parse_retry_after(header_value: str | None) -> float:
    """Parse Retry-After (seconds or HTTP-date), capped at 20s with 5s fallback."""
    if not header_value or not header_value.strip():
        return DEFAULT_RATE_LIMIT_FALLBACK_SECONDS
    raw = header_value.strip()
    try:
        seconds = float(raw)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError):
            return DEFAULT_RATE_LIMIT_FALLBACK_SECONDS
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(seconds):
        return DEFAULT_RATE_LIMIT_FALLBACK_SECONDS
    if seconds < 0:
        return DEFAULT_RATE_LIMIT_FALLBACK_SECONDS
    return min(seconds, MAX_RATE_LIMIT_RETRY_AFTER_SECONDS)


class LLMConfigError(RuntimeError):
    """Raised when required LLM configuration is missing."""


class LLMError(RuntimeError):
    """Raised when the LLM API call fails or returns an invalid response."""


class LLMClient(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class GroqLLMClient:
    """Minimal Groq OpenAI-compatible chat completions client using httpx."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._retry_delay_seconds = retry_delay_seconds
        self._transport = transport

    def _resolve_config(self) -> tuple[str, str]:
        api_key = (settings.groq_api_key if self._api_key is None else self._api_key).strip()
        model = (settings.llm_model if self._model is None else self._model).strip()
        if not api_key:
            raise LLMConfigError("GROQ_API_KEY is not configured")
        if not model:
            raise LLMConfigError("LLM_MODEL is not configured")
        return api_key, model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        api_key, model = self._resolve_config()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }

        with httpx.Client(timeout=self._timeout_seconds, transport=self._transport) as client:
            for attempt in range(2):
                try:
                    response = client.post(GROQ_CHAT_COMPLETIONS_URL, headers=headers, json=body)
                except httpx.TimeoutException as exc:
                    logger.warning("Groq request timed out (model=%s, attempt=%d)", model, attempt + 1)
                    raise LLMError("Groq API request timed out") from exc
                except httpx.RequestError as exc:
                    logger.warning(
                        "Groq request failed (model=%s, attempt=%d, error=%s)",
                        model,
                        attempt + 1,
                        type(exc).__name__,
                    )
                    raise LLMError(f"Groq API request failed: {type(exc).__name__}") from exc

                status = response.status_code
                if status == 429 or 500 <= status < 600:
                    logger.warning(
                        "Groq returned retryable status %d (model=%s, attempt=%d)",
                        status,
                        model,
                        attempt + 1,
                    )
                    if attempt == 0:
                        if status == 429:
                            delay = parse_retry_after(response.headers.get("Retry-After"))
                        else:
                            delay = self._retry_delay_seconds
                        if delay > 0:
                            time.sleep(delay)
                        continue
                    raise LLMError(f"Groq API request failed with HTTP {status}")

                if status >= 400:
                    logger.warning("Groq returned HTTP %d (model=%s)", status, model)
                    raise LLMError(f"Groq API request failed with HTTP {status}")

                try:
                    data = response.json()
                    content = data["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    logger.warning("Groq returned malformed response payload (model=%s)", model)
                    raise LLMError("Groq API returned malformed response payload") from exc

                if not isinstance(content, str) or not content.strip():
                    logger.warning("Groq returned empty content (model=%s)", model)
                    raise LLMError("Groq API returned empty content")

                return content

        raise LLMError("Groq API request failed")
