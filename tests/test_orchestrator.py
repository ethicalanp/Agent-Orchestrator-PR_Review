from __future__ import annotations

import json
import threading
from typing import Any

import pytest
from pydantic import ValidationError

from app.demo_review import run_demo
from app.llm import LLMError
from app.orchestrator import (
    DEFAULT_REVIEWER_TIMEOUT_SECONDS,
    Finding,
    LangGraphWorkflowEngine,
    WorkflowEngine,
    merge_and_gate_findings,
    parse_llm_findings,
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


_AGENT_CATEGORIES = {
    "docs": "documentation",
    "security": "input-validation",
    "quality": "maintainability",
    "tests": "missing-tests",
}


def _stub_reviewer(agent: str):
    def _fn(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
        return [
            Finding(
                agent=agent,
                severity="info",
                category=_AGENT_CATEGORIES[agent],  # type: ignore[arg-type]
                file=changed_files[0],
                line=1,
                rationale=f"stub finding from {agent}",
                confidence=0.7,
            )
        ]

    return _fn


def _stub_reviewers() -> dict[str, Any]:
    return {
        name: _stub_reviewer(name)
        for name in ("docs", "security", "quality", "tests")
    }


class _FakeLLMClient:
    def __init__(self, responses: dict[str, str | Exception] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        with self._lock:
            self.calls.append((system_prompt, user_prompt))
        for key, value in self.responses.items():
            if key in system_prompt.lower():
                if isinstance(value, Exception):
                    raise value
                return value
        return json.dumps({"findings": []})


def test_default_reviewer_timeout_is_60s() -> None:
    assert DEFAULT_REVIEWER_TIMEOUT_SECONDS == 60.0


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
        category="sql-injection",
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
                category="other",
                file="a.py",
                line=1,
                rationale="bad",
                confidence=bad_confidence,
            )

    with pytest.raises(ValidationError):
        Finding(
            agent="quality",
            severity="low",
            category="maintainability",
            file="a.py",
            line=0,
            rationale="invalid line",
            confidence=0.5,
        )

    with pytest.raises(ValidationError):
        Finding(
            agent="security",
            severity="low",
            category="not-a-valid-category",  # type: ignore[arg-type]
            file="a.py",
            line=1,
            rationale="bad category",
            confidence=0.5,
        )


def test_parse_llm_findings_forces_agent_and_drops_files_not_in_diff() -> None:
    raw = json.dumps(
        {
            "findings": [
                {
                    "agent": "spoofed-agent",
                    "severity": "high",
                    "category": "sql-injection",
                    "file": "./app/users.py",
                    "line": 5,
                    "rationale": "Interpolated SQL query.",
                    "confidence": 0.95,
                },
                {
                    "agent": "other",
                    "severity": "low",
                    "category": "other",
                    "file": "app/not_in_diff.py",
                    "line": 1,
                    "rationale": "Should be dropped.",
                    "confidence": 0.5,
                },
            ]
        }
    )
    findings = parse_llm_findings(raw, agent="security", changed_files=["app/users.py"])
    assert len(findings) == 1
    assert findings[0].agent == "security"
    assert findings[0].file == "app/users.py"


@pytest.mark.parametrize(
    "bad_raw",
    [
        "not json at all",
        "[]",
        '{"missing": []}',
        '{"findings": "nope"}',
        '{"findings": [{"severity": "high", "category": "x", "file": "a.py", "line": 1, "rationale": "r", "confidence": 1.5}]}',
    ],
)
def test_parse_llm_findings_rejects_invalid_output(bad_raw: str) -> None:
    with pytest.raises((ValueError, ValidationError)):
        parse_llm_findings(bad_raw, agent="security", changed_files=["a.py"])


def test_engine_runs_selected_reviewers_and_aggregates_findings() -> None:
    engine: WorkflowEngine = LangGraphWorkflowEngine(reviewers=_stub_reviewers())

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


def test_engine_with_fake_llm_isolates_api_failure_and_never_fakes_findings() -> None:
    fake_llm = _FakeLLMClient(
        responses={
            "security reviewer": json.dumps(
                {
                    "findings": [
                        {
                            "agent": "wrong",
                            "severity": "critical",
                            "category": "sql-injection",
                            "file": "app/users.py",
                            "line": 5,
                            "rationale": "Untrusted email interpolated into SQL.",
                            "confidence": 0.98,
                        },
                        {
                            "severity": "low",
                            "category": "other",
                            "file": "other.py",
                            "line": 1,
                            "rationale": "Not in diff.",
                            "confidence": 0.4,
                        },
                    ]
                }
            ),
            "code quality reviewer": LLMError("Groq API request failed with HTTP 503"),
            "tests reviewer": "not valid json",
        }
    )
    engine = LangGraphWorkflowEngine(llm_client=fake_llm)
    result = engine.run(
        _sample_job("d-llm"),
        ["app/users.py"],
        diff="diff --git a/app/users.py b/app/users.py\n+query = f\"SELECT * FROM users WHERE email='{email}'\"",
    )

    assert result.status == "partial"
    assert result.selected_reviewers == ["security", "quality", "tests"]
    assert len(result.findings) == 1
    assert result.findings[0].agent == "security"
    assert result.findings[0].file == "app/users.py"
    error_agents = {e.agent: e.error_type for e in result.errors}
    assert error_agents == {"quality": "LLMError", "tests": "JSONDecodeError"}
    assert all("<untrusted_diff>" in user_prompt for _, user_prompt in fake_llm.calls)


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
                    category="other",
                    file=changed_files[0],
                    line=1,
                    rationale="ran concurrently",
                    confidence=1.0,
                )
            ]

        return _fn

    engine = LangGraphWorkflowEngine(
        reviewers={
            "docs": _stub_reviewer("docs"),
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

    reviewers = _stub_reviewers()
    reviewers["security"] = _boom
    engine = LangGraphWorkflowEngine(reviewers=reviewers)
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

    reviewers = _stub_reviewers()
    reviewers["quality"] = _slow
    engine = LangGraphWorkflowEngine(
        reviewers=reviewers,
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
                "category": "missing-tests",
                "file": changed_files[0],
                "line": 1,
                "rationale": "out of bounds confidence",
                "confidence": 1.5,
            }
        ]

    reviewers = _stub_reviewers()
    reviewers["tests"] = _bad_finding
    engine = LangGraphWorkflowEngine(reviewers=reviewers)
    result = engine.run(_sample_job("d-invalid-out"), ["app/main.py"])

    assert result.status == "partial"
    assert {f.agent for f in result.findings} == {"security", "quality"}
    assert len(result.errors) == 1
    assert result.errors[0].agent == "tests"
    assert result.errors[0].error_type == "ValidationError"


def test_get_state_returns_checkpointed_result_and_isolates_threads() -> None:
    engine: WorkflowEngine = LangGraphWorkflowEngine(reviewers=_stub_reviewers())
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

    reviewers = _stub_reviewers()
    reviewers["security"] = _boom
    engine = LangGraphWorkflowEngine(reviewers=reviewers)
    first = engine.run(_sample_job("d-rerun"), ["README.md", "app/main.py"], thread_id="same-thread")
    second = engine.run(_sample_job("d-rerun"), ["README.md", "app/main.py"], thread_id="same-thread")
    loaded = engine.get_state("same-thread")

    assert len(first.findings) == 3
    assert len(first.errors) == 1
    assert len(second.findings) == 3
    assert len(second.errors) == 1
    assert loaded == second


def test_demo_review_uses_sample_diff_with_fake_llm() -> None:
    fake_llm = _FakeLLMClient(
        responses={
            "security reviewer": json.dumps(
                {
                    "findings": [
                        {
                            "severity": "high",
                            "category": "sql-injection",
                            "file": "app/users.py",
                            "line": 5,
                            "rationale": "SQL injection via f-string.",
                            "confidence": 0.96,
                        }
                    ]
                }
            ),
            "tests reviewer": json.dumps(
                {
                    "findings": [
                        {
                            "severity": "medium",
                            "category": "missing-tests",
                            "file": "app/users.py",
                            "line": 4,
                            "rationale": "No tests added for find_user_by_email.",
                            "confidence": 0.90,
                        }
                    ]
                }
            ),
        }
    )
    engine = LangGraphWorkflowEngine(llm_client=fake_llm)
    result = run_demo(engine=engine)
    assert result.changed_files == ["app/users.py"]
    assert result.selected_reviewers == ["security", "quality", "tests"]
    assert {f.agent for f in result.findings} == {"security", "tests"}
    assert result.errors == []


@pytest.mark.parametrize(
    "category",
    [
        "sql-injection",
        "secrets",
        "input-validation",
        "error-handling",
        "resource-management",
        "missing-tests",
        "documentation",
        "maintainability",
        "other",
    ],
)
def test_all_allowed_finding_categories_validate(category: str) -> None:
    finding = Finding(
        agent="security",
        severity="low",
        category=category,  # type: ignore[arg-type]
        file="app/users.py",
        line=1,
        rationale="valid category",
        confidence=0.8,
    )
    assert finding.category == category


def test_merge_combines_same_file_line_category_and_never_merges_other() -> None:
    raw = [
        Finding(
            agent="quality",
            severity="medium",
            category="sql-injection",
            file="app/users.py",
            line=5,
            rationale="Medium rationale",
            confidence=0.95,
        ),
        Finding(
            agent="security",
            severity="high",
            category="sql-injection",
            file="app/users.py",
            line=5,
            rationale="High severity rationale",
            confidence=0.55,
        ),
        Finding(
            agent="tests",
            severity="low",
            category="other",
            file="app/users.py",
            line=5,
            rationale="First other finding",
            confidence=0.8,
        ),
        Finding(
            agent="quality",
            severity="low",
            category="other",
            file="app/users.py",
            line=5,
            rationale="Second other finding",
            confidence=0.9,
        ),
        Finding(
            agent="tests",
            severity="low",
            category="missing-tests",
            file="app/users.py",
            line=6,
            rationale="Different line stays separate",
            confidence=0.6,
        ),
    ]
    merged = merge_and_gate_findings(raw, is_partial=False)
    assert len(merged) == 4

    sql = next(f for f in merged if f.category == "sql-injection")
    assert sql.agents == ["quality", "security"]
    assert sql.severity == "high"
    assert sql.rationale == "High severity rationale"
    assert sql.confidence == 0.55
    assert sql.route == "escalate"
    assert "severity is high" in sql.route_reason
    assert "confidence 0.55 below 0.6" in sql.route_reason

    others = [f for f in merged if f.category == "other"]
    assert len(others) == 2

    missing_tests = next(f for f in merged if f.category == "missing-tests")
    assert missing_tests.route == "review"
    assert missing_tests.route_reason != ""


def test_gating_escalates_on_high_critical_low_confidence_or_partial() -> None:
    crit = merge_and_gate_findings(
        [
            Finding(
                agent="security",
                severity="critical",
                category="secrets",
                file="a.py",
                line=1,
                rationale="key leak",
                confidence=0.9,
            )
        ]
    )[0]
    assert crit.route == "escalate"
    assert "critical" in crit.route_reason

    low_conf = merge_and_gate_findings(
        [
            Finding(
                agent="quality",
                severity="low",
                category="maintainability",
                file="a.py",
                line=2,
                rationale="maybe",
                confidence=0.59,
            )
        ]
    )[0]
    assert low_conf.route == "escalate"
    assert "0.6" in low_conf.route_reason

    partial = merge_and_gate_findings(
        [
            Finding(
                agent="docs",
                severity="info",
                category="documentation",
                file="README.md",
                line=1,
                rationale="minor typo",
                confidence=0.99,
            )
        ],
        is_partial=True,
    )[0]
    assert partial.route == "escalate"
    assert "partial" in partial.route_reason

    normal = merge_and_gate_findings(
        [
            Finding(
                agent="docs",
                severity="medium",
                category="documentation",
                file="README.md",
                line=1,
                rationale="clarify setup",
                confidence=0.6,
            )
        ],
        is_partial=False,
    )[0]
    assert normal.route == "review"
    assert normal.route_reason != ""


def test_review_pr_prints_escalated_findings_first(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.github import PullRequestDiff
    from app.retrieval import RetrievalResult
    from app.review_pr import _print_report

    def _reviewer_docs(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
        return [
            Finding(
                agent="docs",
                severity="low",
                category="documentation",
                file="README.md",
                line=1,
                rationale="Minor wording",
                confidence=0.9,
            )
        ]

    def _reviewer_security(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
        return [
            Finding(
                agent="security",
                severity="high",
                category="sql-injection",
                file="app/users.py",
                line=5,
                rationale="SQLi issue",
                confidence=0.9,
            )
        ]

    reviewers = _stub_reviewers()
    reviewers["docs"] = _reviewer_docs
    reviewers["security"] = _reviewer_security
    engine = LangGraphWorkflowEngine(reviewers=reviewers)
    result = engine.run(_sample_job("d-order"), ["README.md", "app/users.py"])
    pr_diff = PullRequestDiff(repo="o/r", pr_number=1, changed_files=["README.md", "app/users.py"])
    _print_report(pr_diff, result, RetrievalResult(status="empty"))

    out = capsys.readouterr().out
    assert out.index("[ESCALATE]") < out.index("[REVIEW]")
    assert "SQLi issue" in out
    assert "Minor wording" in out


def test_tests_and_docs_drop_wrong_category_and_report_count(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.github import PullRequestDiff
    from app.prompts import load_prompt
    from app.retrieval import RetrievalResult
    from app.review_pr import _print_report

    tests_prompt = load_prompt("tests")
    docs_prompt = load_prompt("docs")
    assert '"category": "missing-tests"' in tests_prompt
    assert "sql-injection" not in tests_prompt
    assert '"category": "documentation"' in docs_prompt
    assert "sql-injection" not in docs_prompt

    fake_llm = _FakeLLMClient(
        responses={
            "tests reviewer": json.dumps(
                {
                    "findings": [
                        {
                            "severity": "high",
                            "category": "sql-injection",
                            "file": "app/users.py",
                            "line": 5,
                            "rationale": "Wrong category for tests reviewer.",
                            "confidence": 0.95,
                        },
                        {
                            "severity": "medium",
                            "category": "missing-tests",
                            "file": "app/users.py",
                            "line": 4,
                            "rationale": "Missing unit test.",
                            "confidence": 0.9,
                        },
                    ]
                }
            ),
            "documentation reviewer": json.dumps(
                {
                    "findings": [
                        {
                            "severity": "high",
                            "category": "sql-injection",
                            "file": "README.md",
                            "line": 1,
                            "rationale": "Wrong category for docs reviewer.",
                            "confidence": 0.95,
                        },
                        {
                            "severity": "low",
                            "category": "documentation",
                            "file": "README.md",
                            "line": 2,
                            "rationale": "Clarify setup step.",
                            "confidence": 0.85,
                        },
                    ]
                }
            ),
        }
    )
    engine = LangGraphWorkflowEngine(llm_client=fake_llm)
    result = engine.run(_sample_job("d-wrong-cat"), ["README.md", "app/users.py"])

    assert result.dropped_wrong_category == 2
    assert {(f.agent, f.category) for f in result.findings} == {
        ("tests", "missing-tests"),
        ("docs", "documentation"),
    }

    pr_diff = PullRequestDiff(repo="o/r", pr_number=5, changed_files=["README.md", "app/users.py"])
    _print_report(pr_diff, result, RetrievalResult(status="empty"))
    out = capsys.readouterr().out
    assert "Dropped findings (wrong category): 2" in out


@pytest.mark.parametrize("raw_severity", ["high", "critical"])
def test_missing_tests_severity_capped_at_medium(raw_severity: str) -> None:
    from app.prompts import load_prompt

    tests_prompt = load_prompt("tests")
    assert '"severity": "info|low|medium"' in tests_prompt
    assert "critical" not in tests_prompt

    raw = json.dumps(
        {
            "findings": [
                {
                    "severity": raw_severity,
                    "category": "missing-tests",
                    "file": "app/users.py",
                    "line": 4,
                    "rationale": "Missing unit test.",
                    "confidence": 0.9,
                }
            ]
        }
    )
    parsed = parse_llm_findings(raw, agent="tests", changed_files=["app/users.py"])
    assert len(parsed) == 1
    assert parsed[0].severity == "medium"

    gated = merge_and_gate_findings(
        [
            Finding(
                agent="tests",
                severity=raw_severity,  # type: ignore[arg-type]
                category="missing-tests",
                file="app/users.py",
                line=4,
                rationale="Missing unit test.",
                confidence=0.9,
            )
        ],
        is_partial=False,
    )
    assert gated[0].severity == "medium"
    assert gated[0].route == "review"
