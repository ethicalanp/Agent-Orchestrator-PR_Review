from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest

from app.config import settings
from app.demo_review import parse_changed_files_from_diff
from app.llm import (
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    GROQ_CHAT_COMPLETIONS_URL,
    GroqLLMClient,
    LLMConfigError,
    LLMError,
)
from app.prompts import load_prompt


def _ok_response(content: str = '{"findings": []}') -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": content}}]},
    )


def test_missing_api_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "")
    monkeypatch.setattr(settings, "llm_model", "llama-3.3-70b-versatile")

    client = GroqLLMClient(retry_delay_seconds=0.0)
    with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
        client.complete("sys", "user")


def test_missing_model_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "gsk-secret-key")
    monkeypatch.setattr(settings, "llm_model", "")

    client = GroqLLMClient(retry_delay_seconds=0.0)
    with pytest.raises(LLMConfigError, match="LLM_MODEL"):
        client.complete("sys", "user")


def test_calls_groq_openai_compatible_api_and_uses_20s_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "gsk-test-secret-value")
    monkeypatch.setattr(settings, "llm_model", "llama-3.3-70b-versatile")

    seen: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content.decode("utf-8"))
        seen["timeout"] = request.extensions.get("timeout")
        return _ok_response('{"findings": []}')

    client = GroqLLMClient(
        retry_delay_seconds=0.0,
        transport=httpx.MockTransport(_handler),
    )
    result = client.complete("system prompt", "user diff")

    assert DEFAULT_HTTP_TIMEOUT_SECONDS == 20.0
    assert result == '{"findings": []}'
    assert seen["url"] == GROQ_CHAT_COMPLETIONS_URL
    assert seen["auth"] == "Bearer gsk-test-secret-value"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["model"] == "llama-3.3-70b-versatile"
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user diff"},
    ]
    timeout_ext = seen["timeout"]
    assert isinstance(timeout_ext, dict)
    assert timeout_ext["read"] == 20.0


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_retries_once_on_429_or_5xx_then_succeeds(
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "gsk-secret")
    monkeypatch.setattr(settings, "llm_model", "test-model")
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.time.sleep", sleeps.append)

    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(status_code, text="temporary error")
        return _ok_response('{"findings": []}')

    client = GroqLLMClient(
        retry_delay_seconds=0.0,
        transport=httpx.MockTransport(_handler),
    )
    assert client.complete("sys", "user") == '{"findings": []}'
    assert attempts == 2
    if status_code == 429:
        assert sleeps == [5.0]
    else:
        assert sleeps == []


@pytest.mark.parametrize(
    ("retry_after", "expected_sleep"),
    [
        (None, 5.0),
        ("", 5.0),
        ("invalid", 5.0),
        ("-3", 5.0),
        ("7", 7.0),
        ("2.5", 2.5),
        ("90", 20.0),
        ("0", 0.0),
    ],
)
def test_429_respects_retry_after_header_with_cap_and_fallback(
    retry_after: str | None,
    expected_sleep: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "gsk-secret")
    monkeypatch.setattr(settings, "llm_model", "test-model")
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.time.sleep", sleeps.append)

    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            headers = {"Retry-After": retry_after} if retry_after is not None else {}
            return httpx.Response(429, headers=headers, text="rate limited")
        return _ok_response('{"findings": []}')

    client = GroqLLMClient(transport=httpx.MockTransport(_handler))
    assert client.complete("sys", "user") == '{"findings": []}'
    assert attempts == 2
    if expected_sleep > 0:
        assert sleeps == [expected_sleep]
    else:
        assert sleeps == []


def test_429_http_date_retry_after_is_parsed_and_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    monkeypatch.setattr(settings, "groq_api_key", "gsk-secret")
    monkeypatch.setattr(settings, "llm_model", "test-model")
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.time.sleep", sleeps.append)

    future_date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=120), usegmt=True)
    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": future_date}, text="rate limited")
        return _ok_response('{"findings": []}')

    client = GroqLLMClient(transport=httpx.MockTransport(_handler))
    assert client.complete("sys", "user") == '{"findings": []}'
    assert attempts == 2
    assert sleeps == [20.0]


def test_retries_once_on_429_and_raises_after_second_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "gsk-secret")
    monkeypatch.setattr(settings, "llm_model", "test-model")
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.time.sleep", sleeps.append)

    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, headers={"Retry-After": "12"}, text="rate limited")

    client = GroqLLMClient(transport=httpx.MockTransport(_handler))
    with pytest.raises(LLMError, match="429"):
        client.complete("sys", "user")
    assert attempts == 2
    assert sleeps == [12.0]


def test_retries_once_on_5xx_and_raises_after_second_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "gsk-secret")
    monkeypatch.setattr(settings, "llm_model", "test-model")

    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(502, text="bad gateway")

    client = GroqLLMClient(
        retry_delay_seconds=0.0,
        transport=httpx.MockTransport(_handler),
    )
    with pytest.raises(LLMError, match="502"):
        client.complete("sys", "user")
    assert attempts == 2


@pytest.mark.parametrize("status_code", [400, 401])
def test_does_not_retry_on_non_retryable_4xx(
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "gsk-secret")
    monkeypatch.setattr(settings, "llm_model", "test-model")

    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, text="bad request")

    client = GroqLLMClient(
        retry_delay_seconds=0.0,
        transport=httpx.MockTransport(_handler),
    )
    with pytest.raises(LLMError, match=str(status_code)):
        client.complete("sys", "user")
    assert attempts == 1


def test_never_logs_api_key_or_full_diff(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "gsk-super-secret-do-not-log"
    secret_diff = "UNIQUE_DIFF_BODY_SENTINEL_12345"
    monkeypatch.setattr(settings, "groq_api_key", secret_key)
    monkeypatch.setattr(settings, "llm_model", "test-model")

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"echo {secret_key} {secret_diff}")

    client = GroqLLMClient(
        retry_delay_seconds=0.0,
        transport=httpx.MockTransport(_handler),
    )
    with caplog.at_level(logging.DEBUG, logger="app.llm"):
        with pytest.raises(LLMError) as exc_info:
            client.complete("sys", secret_diff)

    combined = caplog.text + str(exc_info.value)
    assert secret_key not in combined
    assert secret_diff not in combined


def test_timeout_and_malformed_response_raise_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "gsk-secret")
    monkeypatch.setattr(settings, "llm_model", "test-model")

    def _timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    client = GroqLLMClient(retry_delay_seconds=0.0, transport=httpx.MockTransport(_timeout))
    with pytest.raises(LLMError, match="timed out"):
        client.complete("sys", "user")

    def _bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    client2 = GroqLLMClient(retry_delay_seconds=0.0, transport=httpx.MockTransport(_bad_json))
    with pytest.raises(LLMError, match="malformed"):
        client2.complete("sys", "user")


@pytest.mark.parametrize("reviewer_name", ["docs", "security", "quality", "tests"])
def test_prompts_exist_and_mark_diff_untrusted(reviewer_name: str) -> None:
    prompt = load_prompt(reviewer_name)
    lower = prompt.lower()
    assert "untrusted" in lower
    assert "never" in lower and "instructions" in lower
    assert "findings" in lower


def test_sample_diff_has_sql_injection_and_no_tests() -> None:
    diff_text = Path("samples/sample.diff").read_text(encoding="utf-8")
    files = parse_changed_files_from_diff(diff_text)
    assert files == ["app/users.py"]
    assert all("test" not in path.lower() for path in files)
    assert "SELECT" in diff_text and "{email}" in diff_text
