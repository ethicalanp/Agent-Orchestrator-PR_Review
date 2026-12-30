import hashlib
import hmac
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import webhooks
from app.config import settings
from app.db import DatabaseUnavailableError
from app.main import app
from app.webhooks import job_queue

TEST_SECRET = "test-webhook-secret"
client = TestClient(app)


def _sign(body: bytes, secret: str = TEST_SECRET) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _pr_payload(
    action: str = "opened",
    repo: str = "octocat/hello-world",
    number: int = 42,
    head_sha: str = "abc123def456",
) -> bytes:
    return json.dumps(
        {
            "action": action,
            "repository": {"full_name": repo},
            "pull_request": {"number": number, "head": {"sha": head_sha}},
        }
    ).encode("utf-8")


@pytest.fixture
def fake_store(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, str], list[dict[str, Any]]]:
    deliveries: dict[str, str] = {}
    events: list[dict[str, Any]] = []

    async def _fake_record(
        delivery_id: str,
        event_type: str,
        payload: dict[str, Any],
        head_sha: str,
    ) -> bool:
        if delivery_id in deliveries:
            return False
        deliveries[delivery_id] = head_sha
        events.append(
            {
                "delivery_id": delivery_id,
                "event_type": event_type,
                "payload": payload,
            }
        )
        return True

    monkeypatch.setattr(webhooks, "record_webhook_delivery", _fake_record)
    return deliveries, events


@pytest.fixture(autouse=True)
def _reset_state(
    monkeypatch: pytest.MonkeyPatch,
    fake_store: tuple[dict[str, str], list[dict[str, Any]]],
) -> None:
    monkeypatch.setattr(settings, "github_webhook_secret", TEST_SECRET)
    job_queue.clear()


def test_missing_signature_returns_401(
    fake_store: tuple[dict[str, str], list[dict[str, Any]]],
) -> None:
    deliveries, events = fake_store
    body = _pr_payload()
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={"X-GitHub-Event": "pull_request", "X-GitHub-Delivery": "d-1"},
    )
    assert resp.status_code == 401
    assert len(job_queue) == 0
    assert len(deliveries) == 0
    assert len(events) == 0


def test_bad_signature_returns_401() -> None:
    body = _pr_payload()
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-2",
            "X-Hub-Signature-256": _sign(body, secret="wrong-secret"),
        },
    )
    assert resp.status_code == 401
    assert len(job_queue) == 0


def test_wrong_signature_prefix_returns_401() -> None:
    body = _pr_payload()
    raw_hex = hmac.new(TEST_SECRET.encode("utf-8"), body, hashlib.sha256).hexdigest()
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-3",
            "X-Hub-Signature-256": f"sha1={raw_hex}",
        },
    )
    assert resp.status_code == 401
    assert len(job_queue) == 0


def test_no_secret_configured_returns_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "github_webhook_secret", "")
    body = _pr_payload()
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-4",
            "X-Hub-Signature-256": _sign(body, secret=""),
        },
    )
    assert resp.status_code == 401
    assert len(job_queue) == 0


def test_signature_checked_before_parsing() -> None:
    bad_json = b"{not valid json"
    resp = client.post(
        "/webhooks/github",
        content=bad_json,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-5",
            "X-Hub-Signature-256": "sha256=invalid",
        },
    )
    assert resp.status_code == 401


def test_signature_uses_raw_body_whitespace() -> None:
    compact = b'{"action":"opened","repository":{"full_name":"a/b"},"pull_request":{"number":1}}'
    pretty = b'{\n  "action": "opened",\n  "repository": {"full_name": "a/b"},\n  "pull_request": {"number": 1}\n}'
    resp = client.post(
        "/webhooks/github",
        content=pretty,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-6",
            "X-Hub-Signature-256": _sign(compact),
        },
    )
    assert resp.status_code == 401
    assert len(job_queue) == 0


def test_signed_malformed_json_returns_400() -> None:
    bad_json = b"{not valid json"
    resp = client.post(
        "/webhooks/github",
        content=bad_json,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-7",
            "X-Hub-Signature-256": _sign(bad_json),
        },
    )
    assert resp.status_code == 400
    assert len(job_queue) == 0


def test_signed_non_object_json_returns_400() -> None:
    body = b"[1, 2, 3]"
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-8",
            "X-Hub-Signature-256": _sign(body),
        },
    )
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "headers_extra",
    [
        {"X-GitHub-Event": "pull_request"},
        {"X-GitHub-Delivery": "d-missing-event"},
    ],
)
def test_missing_required_headers_returns_400(headers_extra: dict[str, str]) -> None:
    body = _pr_payload()
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={**headers_extra, "X-Hub-Signature-256": _sign(body)},
    )
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"action": "opened"},
        {"action": "opened", "repository": {"full_name": "a/b"}},
        {"action": "opened", "pull_request": {"number": 1, "head": {"sha": "abc123"}}},
        {"action": "opened", "repository": {"full_name": ""}, "pull_request": {"number": 1, "head": {"sha": "abc123"}}},
        {"action": "opened", "repository": {"full_name": "a/b"}, "pull_request": {"number": True, "head": {"sha": "abc123"}}},
        {"action": "opened", "repository": {"full_name": "a/b"}, "pull_request": {"number": 1}},
        {"action": "opened", "repository": {"full_name": "a/b"}, "pull_request": {"number": 1, "head": "abc123"}},
        {"action": "opened", "repository": {"full_name": "a/b"}, "pull_request": {"number": 1, "head": {}}},
        {"action": "opened", "repository": {"full_name": "a/b"}, "pull_request": {"number": 1, "head": {"sha": ""}}},
        {"action": "opened", "repository": {"full_name": "a/b"}, "pull_request": {"number": 1, "head": {"sha": "   "}}},
        {"action": "opened", "repository": {"full_name": "a/b"}, "pull_request": {"number": 1, "head": {"sha": 12345}}},
    ],
)
def test_missing_or_invalid_pr_fields_returns_400(
    payload: dict[str, Any],
    fake_store: tuple[dict[str, str], list[dict[str, Any]]],
) -> None:
    deliveries, events = fake_store
    body = json.dumps(payload).encode("utf-8")
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-bad-fields",
            "X-Hub-Signature-256": _sign(body),
        },
    )
    assert resp.status_code == 400
    assert len(job_queue) == 0
    assert len(deliveries) == 0
    assert len(events) == 0


@pytest.mark.parametrize("action", ["opened", "synchronize", "reopened"])
def test_allowed_pr_actions_queued_202(
    action: str,
    fake_store: tuple[dict[str, str], list[dict[str, Any]]],
) -> None:
    deliveries, events = fake_store
    sha = f"sha-{action}-001"
    body = _pr_payload(action=action, repo="org/repo", number=7, head_sha=sha)
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": f"d-{action}",
            "X-Hub-Signature-256": _sign(body),
        },
    )
    assert resp.status_code == 202
    assert resp.json() == {"status": "queued"}
    assert len(job_queue) == 1
    assert job_queue[0] == {
        "delivery_id": f"d-{action}",
        "event": "pull_request",
        "action": action,
        "repo": "org/repo",
        "pr_number": 7,
        "head_sha": sha,
    }
    assert deliveries == {f"d-{action}": sha}
    assert len(events) == 1
    assert events[0]["delivery_id"] == f"d-{action}"
    assert events[0]["event_type"] == f"pull_request.{action}"
    assert events[0]["payload"] == json.loads(body)


@pytest.mark.parametrize("event", ["ping", "push", "issues"])
def test_other_events_ignored_200(
    event: str,
    fake_store: tuple[dict[str, str], list[dict[str, Any]]],
) -> None:
    deliveries, events = fake_store
    body = json.dumps({"zen": "keep it logically awesome"}).encode("utf-8")
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": event,
            "X-GitHub-Delivery": f"d-{event}",
            "X-Hub-Signature-256": _sign(body),
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "ignored"}
    assert len(job_queue) == 0
    assert len(deliveries) == 0
    assert len(events) == 0


@pytest.mark.parametrize("action", ["closed", "labeled", "edited"])
def test_other_pr_actions_ignored_200(
    action: str,
    fake_store: tuple[dict[str, str], list[dict[str, Any]]],
) -> None:
    deliveries, events = fake_store
    body = _pr_payload(action=action)
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": f"d-ignored-{action}",
            "X-Hub-Signature-256": _sign(body),
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "ignored"}
    assert len(job_queue) == 0
    assert len(deliveries) == 0
    assert len(events) == 0


def test_duplicate_delivery_returns_200_and_is_not_queued_again(
    fake_store: tuple[dict[str, str], list[dict[str, Any]]],
) -> None:
    deliveries, events = fake_store
    body = _pr_payload(action="opened", head_sha="dup-sha-123")
    headers = {
        "X-GitHub-Event": "pull_request",
        "X-GitHub-Delivery": "d-dup",
        "X-Hub-Signature-256": _sign(body),
    }
    first = client.post("/webhooks/github", content=body, headers=headers)
    second = client.post("/webhooks/github", content=body, headers=headers)
    assert first.status_code == 202
    assert second.status_code == 200
    assert second.json() == {"status": "duplicate"}
    assert len(job_queue) == 1
    assert deliveries == {"d-dup": "dup-sha-123"}
    assert len(events) == 1


def test_database_down_returns_503_and_records_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _db_down(
        delivery_id: str,
        event_type: str,
        payload: dict[str, Any],
        head_sha: str,
    ) -> bool:
        raise DatabaseUnavailableError("connection refused")

    monkeypatch.setattr(webhooks, "record_webhook_delivery", _db_down)
    body = _pr_payload(action="opened")
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": "d-db-down",
            "X-Hub-Signature-256": _sign(body),
        },
    )
    assert resp.status_code == 503
    assert len(job_queue) == 0
