import asyncio
import json
import re
from typing import Any

import asyncpg

from app.config import settings

_SAFE_TERM_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

DB_UNAVAILABLE_ERRORS = (
    OSError,
    TimeoutError,
    asyncpg.PostgresConnectionError,
    asyncpg.CannotConnectNowError,
    asyncpg.TooManyConnectionsError,
    asyncpg.AdminShutdownError,
    asyncpg.CrashShutdownError,
    asyncpg.InterfaceError,
)


class DatabaseUnavailableError(RuntimeError):
    """Raised when PostgreSQL cannot be reached or is not configured."""


class DecisionConflictError(RuntimeError):
    """Raised when attempting to overwrite an existing decision or decided review."""


class ReviewNotFoundError(LookupError):
    """Raised when a review ID does not exist."""


class FindingNotFoundError(LookupError):
    """Raised when a finding ID does not exist on the given review."""


VALID_DECISIONS = frozenset({"accepted", "rejected", "skipped"})


_pool: asyncpg.Pool | None = None
_pool_lock: asyncio.Lock | None = None


def _get_lock() -> asyncio.Lock:
    global _pool_lock
    if _pool_lock is None:
        _pool_lock = asyncio.Lock()
    return _pool_lock


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is not None:
        return _pool
    async with _get_lock():
        if _pool is not None:
            return _pool
        if not settings.database_url:
            raise DatabaseUnavailableError("DATABASE_URL is not configured")
        try:
            _pool = await asyncpg.create_pool(
                dsn=settings.database_url,
                min_size=1,
                max_size=5,
                timeout=5,
            )
        except DB_UNAVAILABLE_ERRORS as exc:
            raise DatabaseUnavailableError("Database unavailable") from exc
        return _pool


async def close_pool() -> None:
    global _pool, _pool_lock
    if _pool is not None:
        await _pool.close()
        _pool = None
    _pool_lock = None


async def record_webhook_delivery(
    delivery_id: str,
    event_type: str,
    payload: dict[str, Any],
    head_sha: str,
) -> bool:
    """Atomically record a delivery and its event.

    Returns True if newly recorded, or False if delivery_id already existed.
    """
    try:
        pool = await get_pool()
        async with pool.acquire(timeout=5) as conn:
            async with conn.transaction():
                inserted = await conn.fetchval(
                    """
                    INSERT INTO deliveries (delivery_id, head_sha)
                    VALUES ($1, $2)
                    ON CONFLICT (delivery_id) DO NOTHING
                    RETURNING delivery_id
                    """,
                    delivery_id,
                    head_sha,
                )
                if inserted is None:
                    return False

                await conn.execute(
                    """
                    INSERT INTO agent_events (delivery_id, event_type, payload)
                    VALUES ($1, $2, $3::jsonb)
                    """,
                    delivery_id,
                    event_type,
                    json.dumps(payload),
                )
                return True
    except DB_UNAVAILABLE_ERRORS as exc:
        raise DatabaseUnavailableError("Database unavailable") from exc


async def has_indexed_chunks(repo: str, sha: str) -> bool:
    try:
        pool = await get_pool()
        async with pool.acquire(timeout=5) as conn:
            exists = await conn.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1 FROM code_chunks
                    WHERE repo = $1 AND sha = $2
                )
                """,
                repo,
                sha,
            )
            return bool(exists)
    except DB_UNAVAILABLE_ERRORS as exc:
        raise DatabaseUnavailableError("Database unavailable") from exc


async def store_code_chunks(repo: str, sha: str, chunks: list[dict[str, Any]]) -> int:
    if not chunks:
        return 0
    try:
        pool = await get_pool()
        async with pool.acquire(timeout=5) as conn:
            async with conn.transaction():
                records = [
                    (
                        repo,
                        sha,
                        str(chunk["path"]),
                        str(chunk.get("symbol_name", "")),
                        int(chunk["start_line"]),
                        int(chunk["end_line"]),
                        str(chunk["content"]),
                    )
                    for chunk in chunks
                ]
                await conn.executemany(
                    """
                    INSERT INTO code_chunks (repo, sha, path, symbol_name, start_line, end_line, content)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (repo, sha, path, start_line, end_line) DO NOTHING
                    """,
                    records,
                )
                return len(records)
    except DB_UNAVAILABLE_ERRORS as exc:
        raise DatabaseUnavailableError("Database unavailable") from exc


async def search_code_chunks(
    repo: str,
    sha: str,
    terms: list[str],
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    clean_terms = [term for term in terms if _SAFE_TERM_PATTERN.match(term)]
    if not clean_terms or limit <= 0:
        return []
    tsquery = " | ".join(clean_terms)
    exact_pattern = rf"\y(?:{'|'.join(clean_terms)})\y"
    try:
        pool = await get_pool()
        async with pool.acquire(timeout=5) as conn:
            rows = await conn.fetch(
                """
                SELECT repo, sha, path, symbol_name, start_line, end_line, content
                FROM code_chunks
                WHERE repo = $1
                  AND sha = $2
                  AND search_vector @@ to_tsquery('english', $3)
                  AND (symbol_name ~ $5 OR content ~ $5)
                ORDER BY ts_rank(search_vector, to_tsquery('english', $3)) DESC,
                         path ASC,
                         start_line ASC
                LIMIT $4
                """,
                repo,
                sha,
                tsquery,
                limit,
                exact_pattern,
            )
            return [dict(row) for row in rows]
    except DB_UNAVAILABLE_ERRORS as exc:
        raise DatabaseUnavailableError("Database unavailable") from exc


async def save_review(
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
    """Persist one review per (repo, pr_number, head_sha).

    Completed reviews are not overwritten. Partial reviews may be re-run only
    if no finding has already received a human decision.
    """
    try:
        pool = await get_pool()
        async with pool.acquire(timeout=5) as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    INSERT INTO deliveries (delivery_id, head_sha)
                    VALUES ($1, $2)
                    ON CONFLICT (delivery_id) DO NOTHING
                    """,
                    delivery_id,
                    head_sha,
                )

                existing = await conn.fetchrow(
                    """
                    SELECT id, status, delivery_id
                    FROM reviews
                    WHERE repo = $1 AND pr_number = $2 AND head_sha = $3
                    FOR UPDATE
                    """,
                    repo,
                    pr_number,
                    head_sha,
                )

                reused = False
                rerun = False
                if existing is not None:
                    review_id = int(existing["id"])
                    if existing["status"] == "completed":
                        return {
                            "review_id": review_id,
                            "delivery_id": str(existing["delivery_id"]),
                            "status": "completed",
                            "reused": True,
                            "rerun": False,
                        }
                    has_decision = await conn.fetchval(
                        """
                        SELECT EXISTS (
                            SELECT 1 FROM review_findings
                            WHERE review_id = $1 AND decision <> 'pending'
                        )
                        """,
                        review_id,
                    )
                    if has_decision:
                        raise DecisionConflictError(
                            f"Partial review {review_id} already has human decisions and cannot be overwritten"
                        )
                    await conn.execute("DELETE FROM review_findings WHERE review_id = $1", review_id)
                    await conn.execute(
                        """
                        UPDATE reviews
                        SET status = $2,
                            selected_reviewers = $3::jsonb,
                            errors = $4::jsonb,
                            dropped_wrong_category = $5,
                            updated_at = NOW()
                        WHERE id = $1
                        """,
                        review_id,
                        status,
                        json.dumps(selected_reviewers),
                        json.dumps(errors),
                        dropped_wrong_category,
                    )
                    effective_delivery_id = str(existing["delivery_id"])
                    rerun = True
                    event_type = "review.rerun"
                else:
                    review_id = int(
                        await conn.fetchval(
                            """
                            INSERT INTO reviews (
                                delivery_id, repo, pr_number, head_sha, status,
                                selected_reviewers, errors, dropped_wrong_category
                            )
                            VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8)
                            RETURNING id
                            """,
                            delivery_id,
                            repo,
                            pr_number,
                            head_sha,
                            status,
                            json.dumps(selected_reviewers),
                            json.dumps(errors),
                            dropped_wrong_category,
                        )
                    )
                    effective_delivery_id = delivery_id
                    event_type = "review.created"

                if findings:
                    records = [
                        (
                            review_id,
                            str(f["agent"]),
                            json.dumps(list(f.get("agents") or [f["agent"]])),
                            str(f["severity"]),
                            str(f["category"]),
                            str(f["file"]),
                            int(f["line"]),
                            str(f["rationale"]),
                            float(f["confidence"]),
                            str(f["route"]),
                            str(f.get("route_reason", "")),
                        )
                        for f in findings
                    ]
                    await conn.executemany(
                        """
                        INSERT INTO review_findings (
                            review_id, agent, agents, severity, category,
                            file, line, rationale, confidence, route, route_reason
                        )
                        VALUES ($1, $2, $3::jsonb, $4, $5, $6, $7, $8, $9, $10, $11)
                        """,
                        records,
                    )

                await conn.execute(
                    """
                    INSERT INTO agent_events (delivery_id, event_type, payload)
                    VALUES ($1, $2, $3::jsonb)
                    """,
                    effective_delivery_id,
                    event_type,
                    json.dumps(
                        {
                            "review_id": review_id,
                            "repo": repo,
                            "pr_number": pr_number,
                            "head_sha": head_sha,
                            "status": status,
                            "finding_count": len(findings),
                        }
                    ),
                )

                return {
                    "review_id": review_id,
                    "delivery_id": effective_delivery_id,
                    "status": status,
                    "reused": reused,
                    "rerun": rerun,
                }
    except DB_UNAVAILABLE_ERRORS as exc:
        raise DatabaseUnavailableError("Database unavailable") from exc


async def get_review_with_findings(review_id: int) -> dict[str, Any] | None:
    try:
        pool = await get_pool()
        async with pool.acquire(timeout=5) as conn:
            review = await conn.fetchrow(
                """
                SELECT id, created_at, updated_at, delivery_id, repo, pr_number,
                       head_sha, status, selected_reviewers, errors, dropped_wrong_category
                FROM reviews
                WHERE id = $1
                """,
                review_id,
            )
            if review is None:
                return None
            rows = await conn.fetch(
                """
                SELECT id, review_id, agent, agents, severity, category, file, line,
                       rationale, confidence, route, route_reason,
                       decision, decision_reason, decided_at
                FROM review_findings
                WHERE review_id = $1
                ORDER BY CASE WHEN route = 'escalate' THEN 0 ELSE 1 END, id ASC
                """,
                review_id,
            )
            findings = []
            for row in rows:
                item = dict(row)
                if isinstance(item.get("agents"), str):
                    item["agents"] = json.loads(item["agents"])
                findings.append(item)

            result = dict(review)
            if isinstance(result.get("selected_reviewers"), str):
                result["selected_reviewers"] = json.loads(result["selected_reviewers"])
            if isinstance(result.get("errors"), str):
                result["errors"] = json.loads(result["errors"])
            result["findings"] = findings
            return result
    except DB_UNAVAILABLE_ERRORS as exc:
        raise DatabaseUnavailableError("Database unavailable") from exc


async def record_finding_decision(
    review_id: int,
    finding_id: int,
    decision: str,
    reason: str = "",
) -> dict[str, Any]:
    """Record a human decision once per finding and append it to agent_events."""
    clean_decision = decision.strip().lower()
    clean_reason = reason.strip()
    if clean_decision not in VALID_DECISIONS:
        raise ValueError(f"Invalid decision: {decision}")
    if clean_decision == "rejected" and not clean_reason:
        raise ValueError("Rejection requires a reason")

    try:
        pool = await get_pool()
        async with pool.acquire(timeout=5) as conn:
            async with conn.transaction():
                review = await conn.fetchrow(
                    "SELECT delivery_id FROM reviews WHERE id = $1",
                    review_id,
                )
                if review is None:
                    raise ReviewNotFoundError(f"Review {review_id} not found")

                finding = await conn.fetchrow(
                    """
                    SELECT id, decision, file, line, category
                    FROM review_findings
                    WHERE id = $1 AND review_id = $2
                    FOR UPDATE
                    """,
                    finding_id,
                    review_id,
                )
                if finding is None:
                    raise FindingNotFoundError(
                        f"Finding {finding_id} not found for review {review_id}"
                    )

                existing_decision = str(finding["decision"])
                if existing_decision != "pending":
                    raise DecisionConflictError(
                        f"Finding {finding_id} already decided as '{existing_decision}'; cannot overwrite"
                    )

                await conn.execute(
                    """
                    UPDATE review_findings
                    SET decision = $1,
                        decision_reason = $2,
                        decided_at = NOW()
                    WHERE id = $3 AND review_id = $4 AND decision = 'pending'
                    """,
                    clean_decision,
                    clean_reason,
                    finding_id,
                    review_id,
                )

                event_payload = {
                    "review_id": review_id,
                    "finding_id": finding_id,
                    "decision": clean_decision,
                    "reason": clean_reason,
                    "file": str(finding["file"]),
                    "line": int(finding["line"]),
                    "category": str(finding["category"]),
                }
                await conn.execute(
                    """
                    INSERT INTO agent_events (delivery_id, event_type, payload)
                    VALUES ($1, $2, $3::jsonb)
                    """,
                    str(review["delivery_id"]),
                    "finding.decision",
                    json.dumps(event_payload),
                )
                return event_payload
    except DB_UNAVAILABLE_ERRORS as exc:
        raise DatabaseUnavailableError("Database unavailable") from exc
