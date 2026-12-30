import asyncio
import json
from typing import Any

import asyncpg

from app.config import settings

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
