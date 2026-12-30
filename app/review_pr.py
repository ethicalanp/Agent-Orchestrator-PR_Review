from __future__ import annotations

import argparse
import sys

from app.github import GitHubClient, GitHubError, PullRequestDiff
from app.orchestrator import LangGraphWorkflowEngine, ReviewResult, WorkflowEngine
from app.retrieval import CodeChunkStore, RetrievalResult, retrieve_related_context


def review_pr(
    repo: str,
    pr_number: int,
    *,
    github_client: GitHubClient | None = None,
    engine: WorkflowEngine | None = None,
    chunk_store: CodeChunkStore | None = None,
) -> tuple[PullRequestDiff, ReviewResult, RetrievalResult]:
    client = github_client if github_client is not None else GitHubClient()
    pr_diff = client.fetch_pr_diff(repo, pr_number)
    retrieval = retrieve_related_context(
        pr_diff.repo,
        pr_diff.pr_number,
        pr_diff.diff,
        github_client=client,
        store=chunk_store,
    )
    context_chunks = [chunk.model_dump() for chunk in retrieval.chunks]
    active_engine: WorkflowEngine = engine if engine is not None else LangGraphWorkflowEngine()
    job = {
        "delivery_id": f"cli-{pr_diff.repo}-{pr_diff.pr_number}",
        "event": "pull_request",
        "action": "cli_review",
        "repo": pr_diff.repo,
        "pr_number": pr_diff.pr_number,
        "head_sha": "",
    }
    result = active_engine.run(
        job=job,
        changed_files=pr_diff.changed_files,
        diff=pr_diff.diff,
        context_chunks=context_chunks,
    )
    return pr_diff, result, retrieval


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.review_pr",
        description="Fetch a GitHub pull request (read-only) and run AI code reviewers.",
    )
    parser.add_argument("repo", help="Repository in owner/repo format")
    parser.add_argument("number", type=int, help="Pull request number")
    return parser


def _print_report(
    pr_diff: PullRequestDiff,
    result: ReviewResult,
    retrieval: RetrievalResult,
) -> None:
    print(f"PR: {pr_diff.repo}#{pr_diff.pr_number}")
    print(f"Status: {result.status}")
    print(f"Selected reviewers: {', '.join(result.selected_reviewers) or 'none'}")
    if pr_diff.skipped_files:
        print(f"Skipped files (binary/missing patch): {', '.join(pr_diff.skipped_files)}")
    if pr_diff.truncated:
        print(f"Diff truncated (affected files): {', '.join(pr_diff.truncated_files)}")

    if retrieval.status == "found":
        print("Context chunks used:")
        for chunk in retrieval.chunks:
            print(f"  - {chunk.path}:{chunk.start_line}-{chunk.end_line}")
    elif retrieval.status == "empty":
        print("no related code found")
    else:
        print(f"context unavailable: {retrieval.reason}")

    print(f"Dropped findings (wrong category): {result.dropped_wrong_category}")
    print("Findings:")
    if not result.findings:
        print("  (none)")
    ordered_findings = sorted(
        result.findings,
        key=lambda f: 0 if f.route == "escalate" else 1,
    )
    for finding in ordered_findings:
        agents_label = ", ".join(finding.agents) if finding.agents else finding.agent
        reason_suffix = f" | reason: {finding.route_reason}" if finding.route_reason else ""
        print(
            f"  - [{finding.route.upper()}] [{agents_label}] {finding.severity} ({finding.category}) "
            f"{finding.file}:{finding.line} confidence={finding.confidence:.2f}{reason_suffix} — {finding.rationale}"
        )
    if result.errors:
        print("Errors:")
        for error in result.errors:
            print(f"  - [{error.agent}] {error.error_type}: {error.message}")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        pr_diff, result, retrieval = review_pr(args.repo, args.number)
    except (GitHubError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_report(pr_diff, result, retrieval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
