from __future__ import annotations

import subprocess
import sys
import threading
from typing import Any

import pytest
from pydantic import ValidationError

from app.orchestrator import (
    Finding,
    LangGraphWorkflowEngine,
    WorkflowEngine,
    select_reviewers,
)


def _sample_job(delivery_id: str = "d-m4-1") -> dict[str, Any]:
    return {
        "delivery_id": delivery_id,
        "event": "pull_request",
        "action": "opened",
        "repo": "octocat/hello-world",
        "pr_number": 42,
        "head_sha": "abc123def456",
    }


@pytest.mark.parametrize(
    ("changed_files", "expected"),
    [
        ([], []),
        (["   ", ""], []),
        (["README.md"], ["docs"]),
        (["docs/guide.rst", "CHANGELOG.MD", "docs\\intro.RST"], ["docs"]),
        (["app/main.py"], ["security", "quality", "tests"]),
        (["Dockerfile", ".env.example"], ["security", "quality", "tests"]),
        (["README.md", "app/main.py"], ["docs", "security", "quality", "tests"]),
        (["docs/guide.rst", "tests/test_db.py"], ["docs", "security", "quality", "tests"]),
    ],
)
def test_supervisor_routing_rules(changed_files: list[str], expected: list[str]) -> None:
    assert select_reviewers(changed_files) == expected


def test_finding_validates_required_fields_and_confidence_bounds() -> None:
    finding = Finding(
        agent="security",
        severity="high",
        category="injection",
        file="app/db.py",
        line=10,
        rationale="Use parameterised queries.",
        confidence=0.95,
    )
    assert finding.confidence == 0.95

    for bad_confidence in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValidationError):
            Finding(
                agent="security",
                severity="low",
                category="test",
                file="a.py",
                line=1,
                rationale="bad",
                confidence=bad_confidence,
            )

    with pytest.raises(ValidationError):
        Finding(
            agent="quality",
            severity="low",
            category="style",
            file="a.py",
            line=0,
            rationale="invalid line",
            confidence=0.5,
        )


def test_engine_runs_selected_reviewers_and_aggregates_findings() -> None:
    engine: WorkflowEngine = LangGraphWorkflowEngine()

    docs_result = engine.run(_sample_job("d-docs"), ["README.md"])
    assert docs_result.status == "completed"
    assert docs_result.selected_reviewers == ["docs"]
    assert {f.agent for f in docs_result.findings} == {"docs"}
    assert docs_result.errors == []

    code_result = engine.run(_sample_job("d-code"), ["app/webhooks.py"])
    assert code_result.status == "completed"
    assert code_result.selected_reviewers == ["security", "quality", "tests"]
    assert {f.agent for f in code_result.findings} == {"security", "quality", "tests"}
    assert code_result.errors == []

    mixed_result = engine.run(_sample_job("d-mixed"), ["README.md", "app/webhooks.py"])
    assert mixed_result.status == "completed"
    assert mixed_result.selected_reviewers == ["docs", "security", "quality", "tests"]
    assert {f.agent for f in mixed_result.findings} == {"docs", "security", "quality", "tests"}
    assert mixed_result.errors == []

    empty_result = engine.run(_sample_job("d-empty"), [])
    assert empty_result.status == "completed"
    assert empty_result.selected_reviewers == []
    assert empty_result.findings == []
    assert empty_result.errors == []


def test_selected_reviewers_execute_in_parallel() -> None:
    barrier = threading.Barrier(3, timeout=2.0)

    def _barrier_reviewer(agent: str):
        def _fn(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
            # Will raise BrokenBarrierError if reviewers run sequentially.
            barrier.wait()
            return [
                Finding(
                    agent=agent,
                    severity="info",
                    category="parallel",
                    file=changed_files[0],
                    line=1,
                    rationale="ran concurrently",
                    confidence=1.0,
                )
            ]

        return _fn

    engine = LangGraphWorkflowEngine(
        reviewers={
            "security": _barrier_reviewer("security"),
            "quality": _barrier_reviewer("quality"),
            "tests": _barrier_reviewer("tests"),
        }
    )
    result = engine.run(_sample_job("d-parallel"), ["app/main.py"])
    assert result.status == "completed"
    assert result.errors == []
    assert {f.agent for f in result.findings} == {"security", "quality", "tests"}


def test_reviewer_exception_does_not_stop_others() -> None:
    def _boom(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
        raise RuntimeError("stub failure")

    engine = LangGraphWorkflowEngine(reviewers={"security": _boom})
    result = engine.run(_sample_job("d-fail"), ["README.md", "app/main.py"])

    assert result.status == "partial"
    assert {f.agent for f in result.findings} == {"docs", "quality", "tests"}
    assert len(result.errors) == 1
    assert result.errors[0].agent == "security"
    assert result.errors[0].error_type == "RuntimeError"
    assert "stub failure" in result.errors[0].message


def test_reviewer_timeout_does_not_stop_others() -> None:
    release = threading.Event()

    def _slow(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
        release.wait(timeout=5.0)
        return []

    engine = LangGraphWorkflowEngine(
        reviewers={"quality": _slow},
        timeout_seconds=0.1,
    )
    try:
        result = engine.run(_sample_job("d-timeout"), ["README.md", "app/main.py"])
    finally:
        release.set()

    assert result.status == "partial"
    assert {f.agent for f in result.findings} == {"docs", "security", "tests"}
    assert len(result.errors) == 1
    assert result.errors[0].agent == "quality"
    assert result.errors[0].error_type == "timeout"


def test_invalid_reviewer_output_is_isolated() -> None:
    def _bad_finding(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
        return [
            {  # type: ignore[list-item]
                "agent": "tests",
                "severity": "low",
                "category": "testing",
                "file": changed_files[0],
                "line": 1,
                "rationale": "out of bounds confidence",
                "confidence": 1.5,
            }
        ]

    engine = LangGraphWorkflowEngine(reviewers={"tests": _bad_finding})
    result = engine.run(_sample_job("d-invalid-out"), ["app/main.py"])

    assert result.status == "partial"
    assert {f.agent for f in result.findings} == {"security", "quality"}
    assert len(result.errors) == 1
    assert result.errors[0].agent == "tests"
    assert result.errors[0].error_type == "ValidationError"


def test_get_state_returns_checkpointed_result_and_isolates_threads() -> None:
    engine: WorkflowEngine = LangGraphWorkflowEngine()
    assert engine.get_state("does-not-exist") is None

    first = engine.run(_sample_job("thread-a"), ["README.md"], thread_id="thread-a")
    second = engine.run(_sample_job("thread-b"), ["app/main.py"], thread_id="thread-b")

    loaded_a = engine.get_state("thread-a")
    loaded_b = engine.get_state("thread-b")

    assert loaded_a == first
    assert loaded_b == second
    assert loaded_a is not None and loaded_a.selected_reviewers == ["docs"]
    assert loaded_b is not None and loaded_b.selected_reviewers == ["security", "quality", "tests"]


def test_rerun_with_same_thread_id_starts_fresh() -> None:
    def _boom(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
        raise RuntimeError("stub failure")

    engine = LangGraphWorkflowEngine(reviewers={"security": _boom})
    first = engine.run(_sample_job("d-rerun"), ["README.md", "app/main.py"], thread_id="same-thread")
    second = engine.run(_sample_job("d-rerun"), ["README.md", "app/main.py"], thread_id="same-thread")
    loaded = engine.get_state("same-thread")

    assert len(first.findings) == 3
    assert len(first.errors) == 1
    assert len(second.findings) == 3
    assert len(second.errors) == 1
    assert loaded == second


def test_demo_review_cli_prints_selected_reviewers_and_findings() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "app.demo_review"],
        capture_output=True,
        text=True,
        check=True,
    )
    output = proc.stdout
    assert "Selected reviewers: docs, security, quality, tests" in output
    assert "Findings:" in output
    for agent in ("docs", "security", "quality", "tests"):
        assert f"[{agent}]" in output
