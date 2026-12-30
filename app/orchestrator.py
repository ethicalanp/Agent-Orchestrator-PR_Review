from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Protocol, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

DOC_EXTENSIONS = frozenset({".md", ".rst"})
REVIEWER_NAMES = ("docs", "security", "quality", "tests")
DEFAULT_REVIEWER_TIMEOUT_SECONDS = 5.0


class Finding(BaseModel):
    agent: str
    severity: Literal["info", "low", "medium", "high", "critical"]
    category: str
    file: str
    line: int = Field(ge=1)
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class ReviewerError(BaseModel):
    agent: str
    error_type: str
    message: str


class ReviewResult(BaseModel):
    thread_id: str
    job: dict[str, Any]
    changed_files: list[str]
    selected_reviewers: list[str]
    findings: list[Finding]
    errors: list[ReviewerError]
    status: Literal["completed", "partial"]


ReviewerFn = Callable[[dict[str, Any], list[str]], list[Finding]]


class WorkflowEngine(Protocol):
    def run(
        self,
        job: dict[str, Any],
        changed_files: Sequence[str],
        *,
        thread_id: str | None = None,
    ) -> ReviewResult: ...

    def get_state(self, thread_id: str) -> ReviewResult | None: ...


class _ReviewState(TypedDict):
    thread_id: str
    job: dict[str, Any]
    changed_files: list[str]
    selected_reviewers: list[str]
    findings: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[dict[str, Any]], operator.add]
    status: str


def _is_doc_file(path: str) -> bool:
    return PurePosixPath(path.replace("\\", "/")).suffix.lower() in DOC_EXTENSIONS


def select_reviewers(changed_files: Sequence[str]) -> list[str]:
    """Rule-based supervisor routing (no LLM)."""
    paths = [path for path in changed_files if path and path.strip()]
    if not paths:
        return []

    has_docs = any(_is_doc_file(path) for path in paths)
    has_other = any(not _is_doc_file(path) for path in paths)

    if has_docs and has_other:
        return ["docs", "security", "quality", "tests"]
    if has_docs:
        return ["docs"]
    return ["security", "quality", "tests"]


def _first_doc_file(changed_files: list[str]) -> str:
    return next((p for p in changed_files if _is_doc_file(p)), changed_files[0])


def _first_non_doc_file(changed_files: list[str]) -> str:
    return next((p for p in changed_files if not _is_doc_file(p)), changed_files[0])


def review_docs(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
    target = _first_doc_file(changed_files)
    return [
        Finding(
            agent="docs",
            severity="info",
            category="documentation",
            file=target,
            line=1,
            rationale="Stub check: verify commands and examples match the current behaviour.",
            confidence=0.65,
        )
    ]


def review_security(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
    target = _first_non_doc_file(changed_files)
    return [
        Finding(
            agent="security",
            severity="medium",
            category="security",
            file=target,
            line=1,
            rationale="Stub check: confirm inputs are validated and secrets are loaded from env only.",
            confidence=0.72,
        )
    ]


def review_quality(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
    target = _first_non_doc_file(changed_files)
    return [
        Finding(
            agent="quality",
            severity="low",
            category="maintainability",
            file=target,
            line=1,
            rationale="Stub check: keep functions focused with clear error handling.",
            confidence=0.60,
        )
    ]


def review_tests(job: dict[str, Any], changed_files: list[str]) -> list[Finding]:
    target = _first_non_doc_file(changed_files)
    return [
        Finding(
            agent="tests",
            severity="low",
            category="testing",
            file=target,
            line=1,
            rationale="Stub check: ensure edge cases and failure paths have unit tests.",
            confidence=0.70,
        )
    ]


DEFAULT_REVIEWERS: dict[str, ReviewerFn] = {
    "docs": review_docs,
    "security": review_security,
    "quality": review_quality,
    "tests": review_tests,
}


def _run_reviewer_isolated(
    name: str,
    reviewer: ReviewerFn,
    job: dict[str, Any],
    changed_files: list[str],
    timeout_seconds: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(reviewer, dict(job), list(changed_files))
    try:
        raw_findings = future.result(timeout=timeout_seconds)
        validated = [Finding.model_validate(item).model_dump() for item in raw_findings]
    except FutureTimeoutError:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        err = ReviewerError(
            agent=name,
            error_type="timeout",
            message=f"Reviewer '{name}' timed out after {timeout_seconds}s",
        )
        return [], [err.model_dump()]
    except Exception as exc:
        executor.shutdown(wait=False, cancel_futures=True)
        err = ReviewerError(
            agent=name,
            error_type=type(exc).__name__,
            message=str(exc),
        )
        return [], [err.model_dump()]
    executor.shutdown(wait=False)
    return validated, []


def _to_result(values: Mapping[str, Any]) -> ReviewResult:
    findings = [Finding.model_validate(item) for item in values.get("findings", [])]
    errors = [ReviewerError.model_validate(item) for item in values.get("errors", [])]
    status: Literal["completed", "partial"] = "partial" if errors else "completed"
    return ReviewResult(
        thread_id=str(values["thread_id"]),
        job=dict(values["job"]),
        changed_files=list(values["changed_files"]),
        selected_reviewers=list(values.get("selected_reviewers", [])),
        findings=findings,
        errors=errors,
        status=status,
    )


class LangGraphWorkflowEngine:
    """WorkflowEngine backed by LangGraph with in-memory checkpoints."""

    def __init__(
        self,
        reviewers: Mapping[str, ReviewerFn] | None = None,
        timeout_seconds: float = DEFAULT_REVIEWER_TIMEOUT_SECONDS,
    ) -> None:
        self._reviewers: dict[str, ReviewerFn] = dict(DEFAULT_REVIEWERS)
        if reviewers is not None:
            self._reviewers.update(reviewers)
        self._timeout_seconds = timeout_seconds
        self._checkpointer = InMemorySaver()
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder: StateGraph[_ReviewState] = StateGraph(_ReviewState)

        def supervisor(state: _ReviewState) -> dict[str, Any]:
            return {"selected_reviewers": select_reviewers(state["changed_files"])}

        def route_reviewers(state: _ReviewState) -> list[Send] | str:
            selected = state["selected_reviewers"]
            if not selected:
                return "aggregator"
            return [Send(name, state) for name in selected]

        def make_reviewer_node(name: str, fn: ReviewerFn) -> Callable[[_ReviewState], dict[str, Any]]:
            def _node(state: _ReviewState) -> dict[str, Any]:
                findings, errors = _run_reviewer_isolated(
                    name=name,
                    reviewer=fn,
                    job=state["job"],
                    changed_files=state["changed_files"],
                    timeout_seconds=self._timeout_seconds,
                )
                return {"findings": findings, "errors": errors}

            return _node

        def aggregator(state: _ReviewState) -> dict[str, Any]:
            return {"status": "partial" if state.get("errors") else "completed"}

        builder.add_node("supervisor", supervisor)
        builder.add_edge(START, "supervisor")

        for name in REVIEWER_NAMES:
            builder.add_node(name, make_reviewer_node(name, self._reviewers[name]))
            builder.add_edge(name, "aggregator")

        builder.add_conditional_edges("supervisor", route_reviewers, [*REVIEWER_NAMES, "aggregator"])
        builder.add_node("aggregator", aggregator)
        builder.add_edge("aggregator", END)

        return builder.compile(checkpointer=self._checkpointer)

    def run(
        self,
        job: dict[str, Any],
        changed_files: Sequence[str],
        *,
        thread_id: str | None = None,
    ) -> ReviewResult:
        resolved_thread_id = thread_id or str(job.get("delivery_id") or uuid4())
        initial_state: _ReviewState = {
            "thread_id": resolved_thread_id,
            "job": dict(job),
            "changed_files": list(changed_files),
            "selected_reviewers": [],
            "findings": [],
            "errors": [],
            "status": "pending",
        }
        config = {"configurable": {"thread_id": resolved_thread_id}}
        self._checkpointer.delete_thread(resolved_thread_id)
        final_state = self._graph.invoke(initial_state, config=config)
        return _to_result(final_state)

    def get_state(self, thread_id: str) -> ReviewResult | None:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self._graph.get_state(config)
        if not snapshot or not snapshot.values:
            return None
        return _to_result(snapshot.values)
