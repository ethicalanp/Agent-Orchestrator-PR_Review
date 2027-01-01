from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import pytest

from app import db
from app.approve import approve_review
from app.config import settings
from app.github import GitHubClient
from app.orchestrator import Finding, LangGraphWorkflowEngine
from app.retrieval import CodeChunk
from app.review_pr import _print_report, review_pr

MIGRATION_001 = Path("migrations/001_init.sql")
MIGRATION_002 = Path("migrations/002_head_sha.sql")
MIGRATION_004 = Path("migrations/004_reviews.sql")


class _FakeReviewStore:
    def __init__(self) -> None:
        self.reviews: dict[int, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self._next_id = 1
        self._next_finding_id = 1

    def save_review(
        self,
        *,
        repo: str,
        pr_number: int,
        head_sha: str,
        delivery_id: str,
        status: str,
        selected_reviewers: list[str],
        errors: list[dict[str, Any]],
        dropped_wrong_category: int,
        findings: list[dict[str, Any]],
    ) -> dict[str, Any]:
        for rev in self.reviews.values():
            if rev["repo"] == repo and rev["pr_number"] == pr_number and rev["head_sha"] == head_sha:
                if rev["status"] == "completed":
                    return {
                        "review_id": rev["id"],
                        "delivery_id": rev["delivery_id"],
                        "status": "completed",
                        "reused": True,
                        "rerun": False,
                    }
                if any(f["decision"] != "pending" for f in rev["findings"]):
                    raise db.DecisionConflictError("already decided")
                rev["status"] = status
                rev["findings"] = [self._wrap_finding(rev["id"], f) for f in findings]
                self.events.append({"delivery_id": rev["delivery_id"], "event_type": "review.rerun"})
                return {
                    "review_id": rev["id"],
                    "delivery_id": rev["delivery_id"],
                    "status": status,
                    "reused": False,
                    "rerun": True,
                }

        review_id = self._next_id
        self._next_id += 1
        self.reviews[review_id] = {
            "id": review_id,
            "delivery_id": delivery_id,
            "repo": repo,
            "pr_number": pr_number,
            "head_sha": head_sha,
            "status": status,
            "selected_reviewers": selected_reviewers,
            "errors": errors,
            "dropped_wrong_category": dropped_wrong_category,
            "findings": [self._wrap_finding(review_id, f) for f in findings],
        }
        self.events.append({"delivery_id": delivery_id, "event_type": "review.created"})
        return {
            "review_id": review_id,
            "delivery_id": delivery_id,
            "status": status,
            "reused": False,
            "rerun": False,
        }

    def _wrap_finding(self, review_id: int, f: dict[str, Any]) -> dict[str, Any]:
        fid = self._next_finding_id
        self._next_finding_id += 1
        return {
            **f,
            "id": fid,
            "review_id": review_id,
            "decision": "pending",
            "decision_reason": "",
        }

    def get_review(self, review_id: int) -> dict[str, Any] | None:
        return self.reviews.get(review_id)

    def record_decision(
        self,
        review_id: int,
        finding_id: int,
        decision: str,
        reason: str = "",
    ) -> dict[str, Any]:
        if decision == "rejected" and not reason.strip():
            raise ValueError("Rejection requires a reason")
        rev = self.reviews[review_id]
        for finding in rev["findings"]:
            if finding["id"] == finding_id:
                if finding["decision"] != "pending":
                    raise db.DecisionConflictError("already decided")
                finding["decision"] = decision
                finding["decision_reason"] = reason
                event = {
                    "delivery_id": rev["delivery_id"],
                    "event_type": "finding.decision",
                    "decision": decision,
                    "reason": reason,
                    "finding_id": finding_id,
                }
                self.events.append(event)
                return event
        raise db.FindingNotFoundError("not found")


class _EmptyChunkStore:
    def has_indexed(self, repo: str, sha: str) -> bool:
        return True

    def store(self, repo: str, sha: str, chunks: list[CodeChunk]) -> int:
        return 0

    def search(self, repo: str, sha: str, terms: list[str], *, limit: int = 5) -> list[CodeChunk]:
        return []


def test_approve_review_accept_reject_with_reason_and_skip() -> None:
    store = _FakeReviewStore()
    saved = store.save_review(
        repo="o/r",
        pr_number=5,
        head_sha="sha-head-1",
        delivery_id="cli:o/r#5@sha-head-1",
        status="partial",
        selected_reviewers=["security", "quality", "tests"],
        errors=[{"agent": "quality", "error_type": "LLMError", "message": "429"}],
        dropped_wrong_category=0,
        findings=[
            {
                "agent": "security",
                "agents": ["security"],
                "severity": "high",
                "category": "sql-injection",
                "file": "app/users.py",
                "line": 2,
                "rationale": "SQLi",
                "confidence": 0.95,
                "route": "escalate",
                "route_reason": "severity is high",
            },
            {
                "agent": "tests",
                "agents": ["tests"],
                "severity": "medium",
                "category": "missing-tests",
                "file": "app/users.py",
                "line": 1,
                "rationale": "No tests",
                "confidence": 0.9,
                "route": "escalate",
                "route_reason": "review is partial",
            },
            {
                "agent": "docs",
                "agents": ["docs"],
                "severity": "low",
                "category": "documentation",
                "file": "README.md",
                "line": 1,
                "rationale": "Minor wording",
                "confidence": 0.8,
                "route": "escalate",
                "route_reason": "review is partial",
            },
        ],
    )
    answers = iter(["invalid", "a", "r", "", "not a real risk", "s"])
    outputs: list[str] = []

    code = approve_review(
        saved["review_id"],
        store=store,
        input_fn=lambda _prompt: next(answers),
        output_fn=outputs.append,
    )

    assert code == 0
    assert any("PARTIAL REVIEW" in line for line in outputs)
    assert any("reason is required" in line for line in outputs)
    decisions = [(f["decision"], f["decision_reason"]) for f in store.reviews[saved["review_id"]]["findings"]]
    assert decisions == [
        ("accepted", ""),
        ("rejected", "not a real risk"),
        ("skipped", ""),
    ]
    decision_events = [e for e in store.events if e["event_type"] == "finding.decision"]
    assert len(decision_events) == 3

    # Re-running approve shows no pending findings and does not overwrite.
    outputs2: list[str] = []
    assert approve_review(saved["review_id"], store=store, input_fn=lambda _: "a", output_fn=outputs2.append) == 0
    assert any("No pending findings" in line for line in outputs2)


def test_approve_module_never_imports_github_or_httpx() -> None:
    source = Path("app/approve.py").read_text(encoding="utf-8")
    assert "app.github" not in source
    assert "httpx" not in source


def test_review_pr_saves_review_and_marks_partial(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/pulls/5/files?per_page=100"):
            return httpx.Response(
                200,
                json=[{"filename": "app/users.py", "patch": "@@ -0,0 +1 @@\n+def find_user(): pass"}],
            )
        if url.endswith("/pulls/5"):
            return httpx.Response(200, json={"base": {"sha": "base-5"}, "head": {"sha": "head-5"}})
        return httpx.Response(404)

    def _boom(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
        raise RuntimeError("rate limited")

    def _ok(agent: str):
        def _fn(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
            return [
                Finding(
                    agent=agent,
                    severity="medium",
                    category="missing-tests" if agent == "tests" else "maintainability",
                    file=changed_files[0],
                    line=1,
                    rationale="stub",
                    confidence=0.8,
                )
            ]

        return _fn

    gh = GitHubClient(token="", transport=httpx.MockTransport(_handler))
    engine = LangGraphWorkflowEngine(
        reviewers={
            "docs": _ok("docs"),
            "security": _boom,
            "quality": _ok("quality"),
            "tests": _ok("tests"),
        }
    )
    store = _FakeReviewStore()

    pr_diff, result, retrieval = review_pr(
        "octocat/hello",
        5,
        github_client=gh,
        engine=engine,
        chunk_store=_EmptyChunkStore(),
        review_store=store,
    )
    _print_report(pr_diff, result, retrieval)
    out = capsys.readouterr().out

    assert "Status: partial" in out
    assert "PARTIAL REVIEW" in out
    assert "Review ID: 1" in out
    assert "python -m app.approve 1" in out


def test_postgres_reviews_and_decisions_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    dsn = os.environ.get("TEST_DATABASE_URL") or settings.database_url
    if not dsn:
        pytest.skip("Set TEST_DATABASE_URL or DATABASE_URL to run live PostgreSQL integration tests")

    async def _run() -> None:
        schema = f"test_m72_{uuid.uuid4().hex[:12]}"
        admin = await asyncpg.connect(dsn=dsn, timeout=5)
        try:
            await admin.execute(f"CREATE SCHEMA {schema}")
            await admin.execute(f"SET search_path TO {schema}")
            await admin.execute(MIGRATION_001.read_text(encoding="utf-8"))
            await admin.execute(MIGRATION_002.read_text(encoding="utf-8"))
            # Migration 004 safe to run twice
            await admin.execute(MIGRATION_004.read_text(encoding="utf-8"))
            await admin.execute(MIGRATION_004.read_text(encoding="utf-8"))

            pool = await asyncpg.create_pool(
                dsn=dsn,
                min_size=1,
                max_size=2,
                timeout=5,
                server_settings={"search_path": schema},
            )
            monkeypatch.setattr(db, "_pool", pool)
            try:
                sample_finding = {
                    "agent": "security",
                    "agents": ["security"],
                    "severity": "high",
                    "category": "sql-injection",
                    "file": "app/users.py",
                    "line": 2,
                    "rationale": "SQLi",
                    "confidence": 0.95,
                    "route": "escalate",
                    "route_reason": "severity is high",
                }
                # 1) Create partial review (auto-creates CLI delivery row)
                first = await db.save_review(
                    repo="o/r",
                    pr_number=5,
                    head_sha="sha-1",
                    delivery_id="cli:o/r#5@sha-1",
                    status="partial",
                    selected_reviewers=["security", "quality"],
                    errors=[{"agent": "quality", "error_type": "LLMError", "message": "429"}],
                    dropped_wrong_category=0,
                    findings=[sample_finding],
                )
                assert first["reused"] is False
                assert first["rerun"] is False
                rid = first["review_id"]

                # 2) Partial review may be re-run before decisions exist (same review_id)
                rerun = await db.save_review(
                    repo="o/r",
                    pr_number=5,
                    head_sha="sha-1",
                    delivery_id="cli:o/r#5@sha-1",
                    status="completed",
                    selected_reviewers=["security", "quality"],
                    errors=[],
                    dropped_wrong_category=1,
                    findings=[sample_finding],
                )
                assert rerun["review_id"] == rid
                assert rerun["rerun"] is True

                # 3) Completed review is not overwritten on re-run
                reused = await db.save_review(
                    repo="o/r",
                    pr_number=5,
                    head_sha="sha-1",
                    delivery_id="cli:o/r#5@sha-1",
                    status="completed",
                    selected_reviewers=["security"],
                    errors=[],
                    dropped_wrong_category=0,
                    findings=[],
                )
                assert reused["review_id"] == rid
                assert reused["reused"] is True

                loaded = await db.get_review_with_findings(rid)
                assert loaded is not None
                assert len(loaded["findings"]) == 1
                fid = loaded["findings"][0]["id"]

                # 4) Reject without reason fails
                with pytest.raises(ValueError):
                    await db.record_finding_decision(rid, fid, "rejected", "   ")

                # 5) Record decision once and log to agent_events
                await db.record_finding_decision(rid, fid, "rejected", "false positive")

                # 6) Overwriting an existing decision fails
                with pytest.raises(db.DecisionConflictError):
                    await db.record_finding_decision(rid, fid, "accepted", "")

                # 7) Partial review with existing decisions cannot be silently overwritten
                partial2 = await db.save_review(
                    repo="o/r",
                    pr_number=6,
                    head_sha="sha-2",
                    delivery_id="cli:o/r#6@sha-2",
                    status="partial",
                    selected_reviewers=["security"],
                    errors=[{"agent": "security", "error_type": "timeout", "message": "t"}],
                    dropped_wrong_category=0,
                    findings=[sample_finding],
                )
                p2_loaded = await db.get_review_with_findings(partial2["review_id"])
                assert p2_loaded is not None
                await db.record_finding_decision(
                    partial2["review_id"], p2_loaded["findings"][0]["id"], "skipped"
                )
                with pytest.raises(db.DecisionConflictError):
                    await db.save_review(
                        repo="o/r",
                        pr_number=6,
                        head_sha="sha-2",
                        delivery_id="cli:o/r#6@sha-2",
                        status="completed",
                        selected_reviewers=["security"],
                        errors=[],
                        dropped_wrong_category=0,
                        findings=[sample_finding],
                    )

                events = await admin.fetch(
                    "SELECT event_type, delivery_id, payload FROM agent_events WHERE delivery_id = $1 ORDER BY id ASC",
                    "cli:o/r#5@sha-1",
                )
                assert [e["event_type"] for e in events] == [
                    "review.created",
                    "review.rerun",
                    "finding.decision",
                ]
                assert json.loads(events[2]["payload"])["decision"] == "rejected"
                assert json.loads(events[2]["payload"])["reason"] == "false positive"
            finally:
                await db.close_pool()
        finally:
            await admin.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            await admin.close()

    asyncio.run(_run())
