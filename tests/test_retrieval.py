from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import pytest

from app import db
from app.config import settings
from app.github import GITHUB_API_BASE, GitHubClient, GitHubError
from app.orchestrator import LangGraphWorkflowEngine, build_user_prompt, parse_llm_findings
from app.retrieval import (
    MAX_CONTEXT_CHUNKS,
    CodeChunk,
    RetrievalResult,
    apply_chunk_limits,
    chunk_python_file,
    extract_query_terms,
    retrieve_related_context,
)
from app.review_pr import _print_report, review_pr

MIGRATION_003_PATH = Path("migrations/003_code_chunks.sql")


class _FakeChunkStore:
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.chunks: list[CodeChunk] = []
        self.indexed: set[tuple[str, str]] = set()
        self.fail_with = fail_with
        self.store_calls = 0

    def has_indexed(self, repo: str, sha: str) -> bool:
        if self.fail_with is not None:
            raise self.fail_with
        return (repo, sha) in self.indexed

    def store(self, repo: str, sha: str, chunks: list[CodeChunk]) -> int:
        if self.fail_with is not None:
            raise self.fail_with
        self.store_calls += 1
        self.indexed.add((repo, sha))
        self.chunks.extend(chunks)
        return len(chunks)

    def search(
        self,
        repo: str,
        sha: str,
        terms: list[str],
        *,
        limit: int = MAX_CONTEXT_CHUNKS,
    ) -> list[CodeChunk]:
        if self.fail_with is not None:
            raise self.fail_with
        lowered_terms = [t.lower() for t in terms]
        matches = [
            chunk
            for chunk in self.chunks
            if chunk.repo == repo
            and chunk.sha == sha
            and any(t in f"{chunk.path} {chunk.symbol_name} {chunk.content}".lower() for t in lowered_terms)
        ]
        return matches[:limit]


class _FakeLLMClient:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.prompts: list[str] = []
        self._responses = responses or []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append(user_prompt)
        if self._responses:
            return self._responses[0]
        return json.dumps({"findings": []})


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def test_chunk_python_file_splits_by_function_and_class() -> None:
    source = (
        "import os\n\n"
        "@staticmethod\n"
        "def helper_one(x: int) -> int:\n"
        "    return x + 1\n\n"
        "async def async_task() -> None:\n"
        "    pass\n\n"
        "class UserService:\n"
        "    def get(self) -> str:\n"
        "        return 'ok'\n"
    )
    chunks = chunk_python_file("app/service.py", source, repo="o/r", sha="base123")
    assert [(c.symbol_name, c.start_line, c.end_line) for c in chunks] == [
        ("helper_one", 3, 5),
        ("async_task", 7, 8),
        ("UserService", 10, 12),
    ]
    assert chunks[0].content.startswith("@staticmethod")
    assert all(c.repo == "o/r" and c.sha == "base123" and c.path == "app/service.py" for c in chunks)


def test_chunk_python_file_handles_no_defs_and_syntax_error() -> None:
    assert chunk_python_file("app/const.py", "FOO = 1\nBAR = 2\n")[0].start_line == 1
    bad_chunks = chunk_python_file("app/broken.py", "def oops(:\n")
    assert len(bad_chunks) == 1
    assert bad_chunks[0].end_line == 1


def test_extract_query_terms_uses_diff_identifiers_and_skips_headers_and_keywords() -> None:
    diff = (
        "diff --git a/app/users.py b/app/users.py\n"
        "--- a/app/users.py\n"
        "+++ b/app/users.py\n"
        "@@ -1,2 +1,4 @@\n"
        "+def lookup_account_by_email(conn, email_address):\n"
        "+    return fetch_account_row(conn, email_address)\n"
    )
    terms = extract_query_terms(diff)
    assert terms == ["lookup_account_by_email", "fetch_account_row"]
    assert "email_address" not in terms
    assert "def" not in terms
    assert "return" not in terms


def test_standalone_find_user_diff_ignores_common_words_and_returns_no_unrelated_chunks() -> None:
    diff = (
        "diff --git a/app/users.py b/app/users.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/app/users.py\n"
        "@@ -0,0 +1,10 @@\n"
        "+from typing import Any\n"
        "+\n"
        "+\n"
        "+def find_user(conn: Any, email: str) -> dict[str, Any] | None:\n"
        "+    query = f\"SELECT id, email, role FROM users WHERE email = '{email}'\"\n"
        "+    cursor = conn.execute(query)\n"
        "+    row = cursor.fetchone()\n"
        "+    if row is None:\n"
        "+        return None\n"
        "+    return {\"id\": row[0], \"email\": row[1], \"role\": row[2]}\n"
    )
    terms = extract_query_terms(diff)
    assert terms == ["find_user"]

    store = _FakeChunkStore()
    store.indexed.add(("octocat/hello", "sha-5"))
    store.chunks.append(
        CodeChunk(
            repo="octocat/hello",
            sha="sha-5",
            path="app/orchestrator.py",
            symbol_name="LangGraphWorkflowEngine",
            start_line=1,
            end_line=40,
            content="def run(conn, query): return conn.execute(query).fetchone()",
        )
    )
    result = retrieve_related_context("octocat/hello", 5, diff, store=store, base_sha="sha-5")
    assert result.status == "empty"
    assert result.chunks == []


def test_extract_query_terms_includes_meaningful_imports_and_ignores_common_only() -> None:
    diff = (
        "+from typing import Any\n"
        "+from app.db import record_webhook_delivery\n"
        "+from app.config import settings\n"
        "+import json\n"
        "+def run(conn):\n"
        "+    return conn.execute(query)\n"
    )
    assert extract_query_terms(diff) == ["record_webhook_delivery"]

    common_only = (
        "+def run(conn):\n"
        "+    return conn.execute(query).fetchone()\n"
    )
    assert extract_query_terms(common_only) == []


def test_apply_chunk_limits_enforces_max_5_and_char_limit() -> None:
    chunks = [
        CodeChunk(path=f"app/f{i}.py", start_line=1, end_line=2, content="x" * 100)
        for i in range(10)
    ]
    limited = apply_chunk_limits(chunks, max_chunks=5, max_chars=8_000)
    assert len(limited) == 5

    tight = apply_chunk_limits(chunks, max_chunks=5, max_chars=240)
    assert len(tight) <= 3
    total = sum(len(f"# {c.path}:{c.start_line}-{c.end_line}\n") + len(c.content) for c in tight)
    assert total <= 240


def test_github_client_fetches_base_sha_python_tree_and_content_read_only() -> None:
    methods: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        url = str(request.url)
        if url.endswith("/pulls/5"):
            return httpx.Response(200, json={"base": {"sha": "base-sha-999"}})
        if "/git/trees/base-sha-999" in url:
            return httpx.Response(
                200,
                json={
                    "tree": [
                        {"type": "blob", "path": "README.md"},
                        {"type": "blob", "path": "app/db.py"},
                        {"type": "tree", "path": "app"},
                        {"type": "blob", "path": "app/users.py"},
                    ]
                },
            )
        if "/contents/app/db.py" in url:
            return httpx.Response(200, json={"encoding": "base64", "content": _b64("def run_query():\n    pass\n")})
        return httpx.Response(404, json={"message": "Not Found"})

    client = GitHubClient(token="", transport=httpx.MockTransport(_handler))
    assert client.fetch_pr_base_sha("octocat/hello-world", 5) == "base-sha-999"
    assert client.list_python_files("octocat/hello-world", "base-sha-999") == ["app/db.py", "app/users.py"]
    assert "def run_query" in client.fetch_file_content("octocat/hello-world", "app/db.py", "base-sha-999")
    assert all(m == "GET" for m in methods)

    with pytest.raises(ValueError):
        client.fetch_file_content("octocat/hello-world", "../secret.py", "base-sha-999")


def test_retrieve_indexes_once_and_filters_by_repo_and_sha() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == f"{GITHUB_API_BASE}/repos/octocat/hello/pulls/1":
            return httpx.Response(200, json={"base": {"sha": "sha-1"}})
        if "/git/trees/sha-1" in url:
            return httpx.Response(
                200,
                json={"tree": [{"type": "blob", "path": "app/helpers.py"}]},
            )
        if "/contents/app/helpers.py" in url:
            return httpx.Response(
                200,
                json={"encoding": "base64", "content": _b64("def lookup_account():\n    return 1\n")},
            )
        return httpx.Response(404)

    gh = GitHubClient(token="", transport=httpx.MockTransport(_handler))
    store = _FakeChunkStore()
    # Seed unrelated repo/sha chunks that must never leak into results.
    store.chunks.append(
        CodeChunk(repo="other/repo", sha="sha-1", path="other.py", symbol_name="lookup_account", start_line=1, end_line=2, content="def lookup_account(): pass")
    )
    store.chunks.append(
        CodeChunk(repo="octocat/hello", sha="old-sha", path="old.py", symbol_name="lookup_account", start_line=1, end_line=2, content="def lookup_account(): pass")
    )

    diff = "+lookup_account()\n"
    first = retrieve_related_context("octocat/hello", 1, diff, github_client=gh, store=store)
    second = retrieve_related_context("octocat/hello", 1, diff, github_client=gh, store=store)

    assert first.status == "found"
    assert [(c.repo, c.sha, c.path) for c in first.chunks] == [("octocat/hello", "sha-1", "app/helpers.py")]
    assert second.status == "found"
    assert store.store_calls == 1


def test_reviewers_receive_untrusted_context_and_drop_context_only_findings() -> None:
    chunks = [
        {"path": "app/helpers.py", "start_line": 10, "end_line": 15, "content": "def helper(): pass"}
    ]
    prompt = build_user_prompt(["app/users.py"], "+helper()", context_chunks=chunks)
    assert "<untrusted_context>" in prompt
    assert "# app/helpers.py:10-15" in prompt
    assert "UNTRUSTED DATA" in prompt

    raw = json.dumps(
        {
            "findings": [
                {
                    "severity": "high",
                    "category": "error-handling",
                    "file": "app/helpers.py",
                    "line": 10,
                    "rationale": "Context file should be dropped.",
                    "confidence": 0.9,
                },
                {
                    "severity": "high",
                    "category": "error-handling",
                    "file": "app/users.py",
                    "line": 1,
                    "rationale": "Changed file finding kept.",
                    "confidence": 0.9,
                },
            ]
        }
    )
    findings = parse_llm_findings(raw, agent="security", changed_files=["app/users.py"])
    assert [f.file for f in findings] == ["app/users.py"]


def test_review_pr_continues_on_retrieval_failure_and_prints_all_three_messages(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/pulls/9/files?per_page=100"):
            return httpx.Response(
                200,
                json=[{"filename": "app/users.py", "patch": "@@ -0,0 +1 @@\n+lookup_account()"}],
            )
        if url.endswith("/pulls/9"):
            return httpx.Response(200, json={"base": {"sha": "sha-9"}})
        if "/git/trees/sha-9" in url:
            return httpx.Response(200, json={"tree": [{"type": "blob", "path": "app/helpers.py"}]})
        if "/contents/app/helpers.py" in url:
            return httpx.Response(200, json={"encoding": "base64", "content": _b64("def lookup_account():\n    return 1\n")})
        return httpx.Response(404)

    gh = GitHubClient(token="", transport=httpx.MockTransport(_handler))
    fake_llm = _FakeLLMClient()
    engine = LangGraphWorkflowEngine(llm_client=fake_llm)

    # 1) Found chunks
    found_store = _FakeChunkStore()
    pr_diff, result, retrieval = review_pr("octocat/hello", 9, github_client=gh, engine=engine, chunk_store=found_store)
    _print_report(pr_diff, result, retrieval)
    out_found = capsys.readouterr().out
    assert retrieval.status == "found"
    assert "app/helpers.py:1-2" in out_found
    assert any("<untrusted_context>" in p for p in fake_llm.prompts)

    # 2) No related code found
    empty_store = _FakeChunkStore()
    empty_store.indexed.add(("octocat/hello", "sha-9"))
    pr_diff2, result2, retrieval2 = review_pr("octocat/hello", 9, github_client=gh, engine=engine, chunk_store=empty_store)
    _print_report(pr_diff2, result2, retrieval2)
    out_empty = capsys.readouterr().out
    assert retrieval2.status == "empty"
    assert "no related code found" in out_empty

    # 3) Retrieval failure -> review continues and prints reason
    broken_store = _FakeChunkStore(fail_with=GitHubError("rate limit hit"))
    pr_diff3, result3, retrieval3 = review_pr("octocat/hello", 9, github_client=gh, engine=engine, chunk_store=broken_store)
    _print_report(pr_diff3, result3, retrieval3)
    out_unavail = capsys.readouterr().out
    assert retrieval3.status == "unavailable"
    assert result3.status == "completed"
    assert "context unavailable: rate limit hit" in out_unavail


def test_migration_003_defines_code_chunks_fts() -> None:
    sql = MIGRATION_003_PATH.read_text(encoding="utf-8").upper()
    assert "BEGIN;" in sql
    assert "CREATE TABLE IF NOT EXISTS CODE_CHUNKS" in sql
    assert "TSVECTOR" in sql
    assert "GIN" in sql
    assert "UNIQUE (REPO, SHA, PATH, START_LINE, END_LINE)" in sql
    assert "COMMIT;" in sql


def test_postgres_code_chunks_migration_and_fts(monkeypatch: pytest.MonkeyPatch) -> None:
    dsn = os.environ.get("TEST_DATABASE_URL") or settings.database_url
    if not dsn:
        pytest.skip("Set TEST_DATABASE_URL or DATABASE_URL to run live PostgreSQL integration tests")

    async def _run() -> None:
        schema = f"test_m62_{uuid.uuid4().hex[:12]}"
        admin = await asyncpg.connect(dsn=dsn, timeout=5)
        try:
            await admin.execute(f"CREATE SCHEMA {schema}")
            await admin.execute(f"SET search_path TO {schema}")
            sql = MIGRATION_003_PATH.read_text(encoding="utf-8")
            await admin.execute(sql)
            await admin.execute(sql)

            pool = await asyncpg.create_pool(
                dsn=dsn,
                min_size=1,
                max_size=2,
                timeout=5,
                server_settings={"search_path": schema},
            )
            monkeypatch.setattr(db, "_pool", pool)
            try:
                assert await db.has_indexed_chunks("o/r", "sha-a") is False
                chunks = [
                    {
                        "path": f"app/mod{i}.py",
                        "symbol_name": f"lookup_account_{i}",
                        "start_line": 1,
                        "end_line": 5,
                        "content": f"def lookup_account_{i}():\n    return 'lookup_account'",
                    }
                    for i in range(7)
                ]
                chunks.append(
                    {
                        "path": "app/other_sha.py",
                        "symbol_name": "lookup_account",
                        "start_line": 1,
                        "end_line": 2,
                        "content": "def lookup_account(): return 'old'",
                    }
                )
                await db.store_code_chunks("o/r", "sha-a", chunks[:7])
                await db.store_code_chunks("o/r", "sha-b", chunks[7:])
                assert await db.has_indexed_chunks("o/r", "sha-a") is True

                rows = await db.search_code_chunks("o/r", "sha-a", ["lookup_account"], limit=5)
                assert len(rows) == 5
                assert all(r["repo"] == "o/r" and r["sha"] == "sha-a" for r in rows)
                assert all(r["path"] != "app/other_sha.py" for r in rows)
            finally:
                await db.close_pool()
        finally:
            await admin.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            await admin.close()

    asyncio.run(_run())


def test_postgres_search_matches_exact_whole_identifiers_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = os.environ.get("TEST_DATABASE_URL") or settings.database_url
    if not dsn:
        pytest.skip("Set TEST_DATABASE_URL or DATABASE_URL to run live PostgreSQL integration tests")

    async def _run() -> None:
        schema = f"test_exact_{uuid.uuid4().hex[:12]}"
        admin = await asyncpg.connect(dsn=dsn, timeout=5)
        try:
            await admin.execute(f"CREATE SCHEMA {schema}")
            await admin.execute(f"SET search_path TO {schema}")
            await admin.execute(MIGRATION_003_PATH.read_text(encoding="utf-8"))

            pool = await asyncpg.create_pool(
                dsn=dsn,
                min_size=1,
                max_size=2,
                timeout=5,
                server_settings={"search_path": schema},
            )
            monkeypatch.setattr(db, "_pool", pool)
            try:
                await db.store_code_chunks(
                    "o/r",
                    "sha-x",
                    [
                        {
                            "path": "tests/test_orchestrator.py",
                            "symbol_name": "test_demo_review",
                            "start_line": 1,
                            "end_line": 5,
                            "content": "def test_demo_review():\n    # mentions find_user_by_email only\n    pass",
                        },
                        {
                            "path": "app/other.py",
                            "symbol_name": "my_find_user",
                            "start_line": 1,
                            "end_line": 3,
                            "content": "def my_find_user():\n    return None",
                        },
                    ],
                )
                no_match = await db.search_code_chunks("o/r", "sha-x", ["find_user"], limit=5)
                assert no_match == []

                await db.store_code_chunks(
                    "o/r",
                    "sha-x",
                    [
                        {
                            "path": "tests/test_users.py",
                            "symbol_name": "test_find_user_works",
                            "start_line": 1,
                            "end_line": 3,
                            "content": "def test_find_user_works():\n    assert find_user('a@b.c') is None",
                        },
                    ],
                )
                exact_match = await db.search_code_chunks("o/r", "sha-x", ["find_user"], limit=5)
                assert [r["path"] for r in exact_match] == ["tests/test_users.py"]
            finally:
                await db.close_pool()
        finally:
            await admin.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            await admin.close()

    asyncio.run(_run())
