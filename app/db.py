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
