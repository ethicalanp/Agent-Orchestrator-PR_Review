import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any

import asyncpg
import pytest

from app import db
from app.config import settings

MIGRATION_PATH = Path("migrations/001_init.sql")
HEAD_SHA_MIGRATION_PATH = Path("migrations/002_head_sha.sql")


class _FakeTransaction:
    def __init__(self, conn: "_FakeConn") -> None:
        self._conn = conn
        self._deliveries_snapshot: dict[str, str] = {}
        self._events_snapshot: list[dict[str, Any]] = []

    async def __aenter__(self) -> "_FakeTransaction":
        self._conn.tx_seq += 1
        self._conn.active_tx_id = self._conn.tx_seq
        self._deliveries_snapshot = dict(self._conn.deliveries)
        self._events_snapshot = list(self._conn.events)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._conn.active_tx_id = None
        if exc_type is not None:
            self._conn.deliveries = self._deliveries_snapshot
            self._conn.events = self._events_snapshot
        return False


class _FakeConn:
    def __init__(self, fail_event_insert: bool = False) -> None:
        self.deliveries: dict[str, str] = {}
        self.events: list[dict[str, Any]] = []
        self.queries: list[tuple[str, tuple[Any, ...], int | None]] = []
        self.tx_seq = 0
        self.active_tx_id: int | None = None
        self.fail_event_insert = fail_event_insert

    def transaction(self) -> _FakeTransaction:
        return _FakeTransaction(self)

    async def fetchval(self, query: str, *args: Any) -> Any:
        self.queries.append((query, args, self.active_tx_id))
        delivery_id, head_sha = args[0], args[1]
        if delivery_id in self.deliveries:
            return None
        self.deliveries[delivery_id] = head_sha
        return delivery_id

    async def execute(self, query: str, *args: Any) -> str:
        self.queries.append((query, args, self.active_tx_id))
        if self.fail_event_insert:
            raise asyncpg.AdminShutdownError("terminating connection due to administrator command")
        self.events.append(
            {
                "delivery_id": args[0],
                "event_type": args[1],
                "payload": json.loads(args[2]),
            }
        )
        return "INSERT 0 1"


class _FakeAcquire:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeConn:
        return self._conn

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _FakePool:
    def __init__(self, conn: _FakeConn) -> None:
        self.conn = conn

    def acquire(self, timeout: float | None = None) -> _FakeAcquire:
        return _FakeAcquire(self.conn)


def test_migration_file_exists_and_defines_required_schema() -> None:
    sql = MIGRATION_PATH.read_text(encoding="utf-8")
    upper = sql.upper()
    assert "CREATE TABLE IF NOT EXISTS DELIVERIES" in upper
    assert "UNIQUE" in upper
    assert "CREATE TABLE IF NOT EXISTS AGENT_EVENTS" in upper
    assert "CREATED_AT" in upper
    assert "DELIVERY_ID" in upper
    assert "EVENT_TYPE" in upper
    assert "JSONB" in upper
    assert "BEFORE UPDATE OR DELETE ON AGENT_EVENTS" in upper
    assert "BEFORE TRUNCATE ON AGENT_EVENTS" in upper
    assert "FOR EACH STATEMENT" in upper


def test_migration_002_adds_head_sha_idempotently() -> None:
    sql = HEAD_SHA_MIGRATION_PATH.read_text(encoding="utf-8")
    upper = sql.upper()
    assert "BEGIN;" in upper
    assert "ALTER TABLE DELIVERIES" in upper
    assert "ADD COLUMN IF NOT EXISTS HEAD_SHA TEXT" in upper
    assert "COMMIT;" in upper


def test_record_webhook_writes_delivery_and_event_in_one_parameterised_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _FakeConn()

    async def _fake_pool() -> _FakePool:
        return _FakePool(conn)

    monkeypatch.setattr(db, "get_pool", _fake_pool)

    payload = {"action": "opened", "note": "'; DROP TABLE agent_events; --"}
    first = asyncio.run(db.record_webhook_delivery("d-1", "pull_request.opened", payload, "sha-abc123"))
    second = asyncio.run(db.record_webhook_delivery("d-1", "pull_request.opened", payload, "sha-abc123"))

    assert first is True
    assert second is False
    assert conn.deliveries == {"d-1": "sha-abc123"}
    assert len(conn.events) == 1
    assert conn.events[0] == {
        "delivery_id": "d-1",
        "event_type": "pull_request.opened",
        "payload": payload,
    }
    assert conn.queries[0][2] is not None
    assert conn.queries[0][2] == conn.queries[1][2]
    assert "$1" in conn.queries[0][0] and "$2" in conn.queries[0][0]
    assert "HEAD_SHA" in conn.queries[0][0].upper()
    assert "$1" in conn.queries[1][0] and "$2" in conn.queries[1][0] and "$3::jsonb" in conn.queries[1][0]
    assert "DROP TABLE" not in conn.queries[1][0]


def test_record_webhook_rolls_back_delivery_if_event_insert_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _FakeConn(fail_event_insert=True)

    async def _fake_pool() -> _FakePool:
        return _FakePool(conn)

    monkeypatch.setattr(db, "get_pool", _fake_pool)

    with pytest.raises(db.DatabaseUnavailableError):
        asyncio.run(db.record_webhook_delivery("d-rollback", "pull_request.opened", {"ok": False}, "sha-rb"))

    assert conn.deliveries == {}
    assert conn.events == []


def test_missing_database_url_raises_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "_pool", None)
    monkeypatch.setattr(settings, "database_url", "")

    with pytest.raises(db.DatabaseUnavailableError):
        asyncio.run(db.record_webhook_delivery("d-no-url", "pull_request.opened", {}, "sha-none"))


def test_get_pool_wraps_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "_pool", None)
    monkeypatch.setattr(db, "_pool_lock", None)
    monkeypatch.setattr(settings, "database_url", "postgresql://invalid:5432/db")

    async def _fail_create_pool(**_kwargs: Any) -> Any:
        raise OSError("connection refused")

    monkeypatch.setattr(db.asyncpg, "create_pool", _fail_create_pool)

    with pytest.raises(db.DatabaseUnavailableError):
        asyncio.run(db.get_pool())


def test_in_memory_dedupe_removed_from_webhooks() -> None:
    from app import webhooks

    assert not hasattr(webhooks, "seen_deliveries")


def test_postgres_migration_idempotency_and_append_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = os.environ.get("TEST_DATABASE_URL") or settings.database_url
    if not dsn:
        pytest.skip("Set TEST_DATABASE_URL or DATABASE_URL to run live PostgreSQL integration tests")

    async def _run_isolated() -> None:
        schema = f"test_m3_{uuid.uuid4().hex[:12]}"
        admin = await asyncpg.connect(dsn=dsn, timeout=5)
        try:
            await admin.execute(f"CREATE SCHEMA {schema}")
            sql = MIGRATION_PATH.read_text(encoding="utf-8")
            sql_002 = HEAD_SHA_MIGRATION_PATH.read_text(encoding="utf-8")

            # Safe to run twice
            await admin.execute(f"SET search_path TO {schema}")
            await admin.execute(sql)
            await admin.execute(sql)
            await admin.execute(sql_002)
            await admin.execute(sql_002)

            pool = await asyncpg.create_pool(
                dsn=dsn,
                min_size=1,
                max_size=2,
                timeout=5,
                server_settings={"search_path": schema},
            )
            monkeypatch.setattr(db, "_pool", pool)
            try:
                assert await db.record_webhook_delivery("d-live-1", "pull_request.opened", {"pr": 1}, "deadbeef") is True
                assert await db.record_webhook_delivery("d-live-1", "pull_request.opened", {"pr": 1}, "deadbeef") is False
            finally:
                await db.close_pool()

            delivery_row = await admin.fetchrow(
                "SELECT delivery_id, head_sha FROM deliveries WHERE delivery_id = $1",
                "d-live-1",
            )
            assert delivery_row is not None
            assert delivery_row["head_sha"] == "deadbeef"

            # Unique delivery_id enforced
            with pytest.raises(asyncpg.UniqueViolationError):
                await admin.execute("INSERT INTO deliveries (delivery_id, head_sha) VALUES ($1, $2)", "d-live-1", "deadbeef")

            # UPDATE rejected (including 0-row UPDATE)
            with pytest.raises(asyncpg.RaiseError):
                await admin.execute("UPDATE agent_events SET event_type = $1", "tampered")
            with pytest.raises(asyncpg.RaiseError):
                await admin.execute("UPDATE agent_events SET event_type = $1 WHERE id = -1", "tampered")

            # DELETE rejected (including 0-row DELETE)
            with pytest.raises(asyncpg.RaiseError):
                await admin.execute("DELETE FROM agent_events")
            with pytest.raises(asyncpg.RaiseError):
                await admin.execute("DELETE FROM agent_events WHERE id = -1")

            # TRUNCATE rejected
            with pytest.raises(asyncpg.RaiseError):
                await admin.execute("TRUNCATE TABLE agent_events")

            row = await admin.fetchrow(
                "SELECT id, created_at, delivery_id, event_type, payload FROM agent_events WHERE delivery_id = $1",
                "d-live-1",
            )
            assert row is not None
            assert row["delivery_id"] == "d-live-1"
            assert row["event_type"] == "pull_request.opened"
            assert json.loads(row["payload"]) == {"pr": 1}
        finally:
            await admin.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            await admin.close()

    asyncio.run(_run_isolated())
