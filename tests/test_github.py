from __future__ import annotations

import json
import logging

import httpx
import pytest

from app.config import settings
from app.github import (
    DEFAULT_MAX_DIFF_CHARS,
    GITHUB_API_BASE,
    GitHubAuthError,
    GitHubClient,
    GitHubError,
    GitHubForbiddenError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    GitHubTimeoutError,
)
from app.orchestrator import LangGraphWorkflowEngine
from app.review_pr import main as review_pr_main
from app.review_pr import review_pr


class _FakeLLMClient:
    def __init__(self, payload: dict[str, object] | None = None) -> None:
        self._payload = payload or {"findings": []}

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(self._payload)


def test_fetches_paginated_files_read_only_and_uses_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "github_token", "ghp-test-token")
    seen_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if "page=2" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {"filename": "README.md", "patch": "@@ -1 +1 @@\n-old\n+new"},
                ],
            )
        next_url = f"{GITHUB_API_BASE}/repos/octocat/hello-world/pulls/7/files?per_page=100&page=2"
        return httpx.Response(
            200,
            headers={"Link": f'<{next_url}>; rel="next"'},
            json=[
                {"filename": "app/main.py", "patch": "@@ -1 +1 @@\n+x = 1"},
            ],
        )

    client = GitHubClient(transport=httpx.MockTransport(_handler))
    pr_diff = client.fetch_pr_diff("octocat/hello-world", 7)

    assert len(seen_requests) == 2
    assert all(req.method == "GET" for req in seen_requests)
    assert all(req.headers.get("Authorization") == "Bearer ghp-test-token" for req in seen_requests)
    assert pr_diff.changed_files == ["app/main.py", "README.md"]
    assert "diff --git a/app/main.py b/app/main.py" in pr_diff.diff
    assert "diff --git a/README.md b/README.md" in pr_diff.diff
    assert pr_diff.skipped_files == []
    assert pr_diff.truncated is False


def test_omits_authorization_header_when_token_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "github_token", "")
    seen_auth: list[str | None] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization"))
        return httpx.Response(200, json=[])

    client = GitHubClient(transport=httpx.MockTransport(_handler))
    client.fetch_pr_diff("octocat/hello-world", 1)
    assert seen_auth == [None]


def test_refuses_cross_origin_pagination_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "github_token", "ghp-secret-token")

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Link": '<https://evil.example/files?page=2>; rel="next"'},
            json=[{"filename": "a.py", "patch": "@@ -1 +1 @@\n+1"}],
        )

    client = GitHubClient(transport=httpx.MockTransport(_handler))
    with pytest.raises(GitHubError, match="different origin"):
        client.fetch_pr_diff("octocat/hello-world", 1)


def test_skips_binary_and_missing_patches_and_reports_them() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"filename": "assets/logo.png"},
                {"filename": "data/blob.bin", "patch": None},
                {"filename": "empty.txt", "patch": ""},
                {"filename": "app/users.py", "patch": "@@ -0,0 +1 @@\n+x = 1"},
            ],
        )

    client = GitHubClient(token="", transport=httpx.MockTransport(_handler))
    pr_diff = client.fetch_pr_diff("octocat/hello-world", 3)

    assert pr_diff.changed_files == ["app/users.py"]
    assert pr_diff.skipped_files == ["assets/logo.png", "data/blob.bin", "empty.txt"]
    assert "logo.png" not in pr_diff.diff
    assert "blob.bin" not in pr_diff.diff


def test_enforces_max_diff_size_and_reports_truncation() -> None:
    big_patch = "@@ -1 +1 @@\n+" + ("a" * 200)

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"filename": "first.py", "patch": big_patch},
                {"filename": "second.py", "patch": big_patch},
            ],
        )

    client = GitHubClient(token="", max_diff_chars=120, transport=httpx.MockTransport(_handler))
    pr_diff = client.fetch_pr_diff("octocat/hello-world", 4)

    assert DEFAULT_MAX_DIFF_CHARS == 50_000
    assert pr_diff.truncated is True
    assert len(pr_diff.diff) <= 120
    assert pr_diff.truncated_files == ["first.py", "second.py"]


@pytest.mark.parametrize(
    ("response", "expected_exc", "expected_text"),
    [
        (httpx.Response(401, json={"message": "Bad credentials"}), GitHubAuthError, "401"),
        (httpx.Response(403, json={"message": "Resource not accessible"}), GitHubForbiddenError, "403"),
        (
            httpx.Response(
                403,
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1700000000"},
                json={"message": "API rate limit exceeded"},
            ),
            GitHubRateLimitError,
            "rate limit",
        ),
        (
            httpx.Response(403, json={"message": "You have exceeded a secondary rate limit"}),
            GitHubRateLimitError,
            "rate limit",
        ),
        (
            httpx.Response(429, headers={"Retry-After": "30"}, json={"message": "Too many requests"}),
            GitHubRateLimitError,
            "retry after 30s",
        ),
        (httpx.Response(404, json={"message": "Not Found"}), GitHubNotFoundError, "404"),
    ],
)
def test_clear_errors_for_http_statuses(
    response: httpx.Response,
    expected_exc: type[GitHubError],
    expected_text: str,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return response

    client = GitHubClient(token="ghp-do-not-leak", transport=httpx.MockTransport(_handler))
    with pytest.raises(expected_exc, match=expected_text) as exc_info:
        client.fetch_pr_diff("octocat/hello-world", 99)
    assert "ghp-do-not-leak" not in str(exc_info.value)


def test_timeout_and_never_logs_token(caplog: pytest.LogCaptureFixture) -> None:
    secret_token = "ghp-super-secret-never-log"

    def _timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timeout with {secret_token}")

    client = GitHubClient(token=secret_token, transport=httpx.MockTransport(_timeout))
    with caplog.at_level(logging.DEBUG, logger="app.github"):
        with pytest.raises(GitHubTimeoutError, match="timed out") as exc_info:
            client.fetch_pr_diff("octocat/hello-world", 5)

    combined = caplog.text + str(exc_info.value)
    assert secret_token not in combined


def test_malformed_json_and_invalid_repo_inputs() -> None:
    def _bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not json")

    client = GitHubClient(token="", transport=httpx.MockTransport(_bad_json))
    with pytest.raises(GitHubError, match="invalid JSON"):
        client.fetch_pr_diff("octocat/hello-world", 1)

    for bad_repo, bad_num in [("invalid", 1), ("a/b/c", 1), ("../x", 1), ("a/b", 0), ("a/b", -5)]:
        with pytest.raises(ValueError):
            client.fetch_pr_diff(bad_repo, bad_num)


def test_review_pr_fetches_and_reviews_with_fake_http_and_fake_llm() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        return httpx.Response(
            200,
            json=[
                {"filename": "logo.png"},
                {"filename": "app/users.py", "patch": "@@ -0,0 +1 @@\n+query = f\"SELECT * FROM users WHERE email='{email}'\""},
            ],
        )

    gh_client = GitHubClient(token="", transport=httpx.MockTransport(_handler))
    fake_llm = _FakeLLMClient(
        {
            "findings": [
                {
                    "severity": "high",
                    "category": "sql-injection",
                    "file": "app/users.py",
                    "line": 1,
                    "rationale": "Interpolated SQL query.",
                    "confidence": 0.95,
                }
            ]
        }
    )
    engine = LangGraphWorkflowEngine(llm_client=fake_llm)
    pr_diff, result, retrieval = review_pr("octocat/hello-world", 12, github_client=gh_client, engine=engine)

    assert pr_diff.skipped_files == ["logo.png"]
    assert pr_diff.changed_files == ["app/users.py"]
    assert retrieval.status == "empty"
    assert retrieval.chunks == []
    assert result.selected_reviewers == ["security", "quality", "tests"]
    assert result.dropped_wrong_category == 1
    assert len(result.findings) == 1
    assert result.findings[0].agents == ["quality", "security"]
    assert result.findings[0].route == "escalate"
    assert "high" in result.findings[0].route_reason


def test_review_pr_cli_reports_github_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _boom(self: GitHubClient, repo: str, pr_number: int) -> None:
        raise GitHubNotFoundError(f"GitHub PR not found (HTTP 404): {repo}#{pr_number}")

    monkeypatch.setattr(GitHubClient, "fetch_pr_diff", _boom)
    code = review_pr_main(["octocat/hello-world", "404"])
    captured = capsys.readouterr()
    assert code == 1
    assert "404" in captured.err
