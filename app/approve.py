from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable
from typing import Any, Protocol

from app import db


class ReviewStore(Protocol):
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
    ) -> dict[str, Any]: ...

    def get_review(self, review_id: int) -> dict[str, Any] | None: ...

    def record_decision(
        self,
        review_id: int,
        finding_id: int,
        decision: str,
        reason: str = "",
    ) -> dict[str, Any]: ...


class PostgresReviewStore:
    """Sync facade over app.db review and approval helpers."""

    def _run(self, coro: Any) -> Any:
        async def _execute() -> Any:
            try:
                return await coro
            finally:
                await db.close_pool()

        return asyncio.run(_execute())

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
        return dict(
            self._run(
                db.save_review(
                    repo=repo,
                    pr_number=pr_number,
                    head_sha=head_sha,
                    delivery_id=delivery_id,
                    status=status,
                    selected_reviewers=selected_reviewers,
                    errors=errors,
                    dropped_wrong_category=dropped_wrong_category,
                    findings=findings,
                )
            )
        )

    def get_review(self, review_id: int) -> dict[str, Any] | None:
        result = self._run(db.get_review_with_findings(review_id))
        return dict(result) if result is not None else None

    def record_decision(
        self,
        review_id: int,
        finding_id: int,
        decision: str,
        reason: str = "",
    ) -> dict[str, Any]:
        return dict(
            self._run(db.record_finding_decision(review_id, finding_id, decision, reason))
        )


_DECISION_MAP = {
    "a": "accepted",
    "accept": "accepted",
    "r": "rejected",
    "reject": "rejected",
    "s": "skipped",
    "skip": "skipped",
}


def approve_review(
    review_id: int,
    *,
    store: ReviewStore | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    active_store: ReviewStore = store if store is not None else PostgresReviewStore()
    review = active_store.get_review(review_id)
    if review is None:
        output_fn(f"Error: Review {review_id} not found")
        return 1

    output_fn(f"Review ID: {review['id']}")
    output_fn(f"PR: {review['repo']}#{review['pr_number']} ({review['head_sha']})")
    output_fn(f"Status: {review['status']}")
    if review["status"] == "partial":
        output_fn("PARTIAL REVIEW: some reviewers failed; you may re-run review_pr.")

    findings = review.get("findings", [])
    pending = [f for f in findings if f.get("decision") == "pending"]
    if not pending:
        output_fn(f"No pending findings for review {review_id}.")
        return 0

    for finding in pending:
        agents = finding.get("agents") or [finding["agent"]]
        agents_label = ", ".join(str(a) for a in agents)
        output_fn("")
        output_fn(
            f"Finding #{finding['id']} [{str(finding['route']).upper()}] [{agents_label}] "
            f"{finding['severity']} ({finding['category']}) "
            f"{finding['file']}:{finding['line']} confidence={float(finding['confidence']):.2f}"
        )
        if finding.get("route_reason"):
            output_fn(f"  Reason: {finding['route_reason']}")
        output_fn(f"  Rationale: {finding['rationale']}")

        while True:
            raw = input_fn("Decision [a=accept, r=reject, s=skip]: ").strip().lower()
            decision = _DECISION_MAP.get(raw)
            if decision is None:
                output_fn("Please enter a (accept), r (reject), or s (skip).")
                continue

            reason = ""
            if decision == "rejected":
                while not reason:
                    reason = input_fn("Rejection reason (required): ").strip()
                    if not reason:
                        output_fn("A reason is required to reject a finding.")

            try:
                active_store.record_decision(review_id, int(finding["id"]), decision, reason)
            except db.DecisionConflictError as exc:
                output_fn(f"Conflict: {exc}")
                break
            output_fn(f"Recorded: {decision}")
            break

    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.approve",
        description="Interactively approve, reject, or skip pending findings for a saved review.",
    )
    parser.add_argument("review_id", type=int, help="Review ID saved in Postgres")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.review_id < 1:
        print("Error: REVIEW_ID must be a positive integer", file=sys.stderr)
        return 1
    try:
        return approve_review(args.review_id)
    except (db.DatabaseUnavailableError, db.DecisionConflictError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
