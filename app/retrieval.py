from __future__ import annotations

import ast
import asyncio
import builtins
import keyword
import re
import sys
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from app import db
from app.github import GitHubClient

MAX_CONTEXT_CHUNKS = 5
MAX_CONTEXT_CHARS = 8_000
MAX_QUERY_TERMS = 12
_STRING_OR_COMMENT_PATTERN = re.compile(
    r"""(?P<string>\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(?P<comment>#.*)$"""
)
_DEF_PATTERN = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_FROM_IMPORT_PATTERN = re.compile(r"^\s*from\s+\.*([A-Za-z_][A-Za-z0-9_.]*)\s+import\s+(.+)$")
_IMPORT_PATTERN = re.compile(r"^\s*import\s+(.+)$")
_CALL_PATTERN = re.compile(r"(?:\b[A-Za-z_][A-Za-z0-9_]*\s*\.\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_BUILTIN_NAMES = frozenset(name.lower() for name in dir(builtins))
_STDLIB_MODULES = frozenset(name.lower() for name in sys.stdlib_module_names)
_COMMON_WORDS = frozenset(
    {
        "self",
        "cls",
        "none",
        "true",
        "false",
        "str",
        "int",
        "float",
        "bool",
        "dict",
        "list",
        "set",
        "tuple",
        "bytes",
        "any",
        "object",
        "return",
        "import",
        "from",
        "typing",
        "annotations",
        "__future__",
        "test",
        "diff",
        "git",
        "run",
        "main",
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "head",
        "add",
        "append",
        "extend",
        "insert",
        "remove",
        "pop",
        "clear",
        "copy",
        "update",
        "keys",
        "values",
        "items",
        "split",
        "splitlines",
        "join",
        "strip",
        "lstrip",
        "rstrip",
        "removeprefix",
        "removesuffix",
        "replace",
        "lower",
        "upper",
        "title",
        "startswith",
        "endswith",
        "format",
        "encode",
        "decode",
        "find",
        "index",
        "count",
        "sort",
        "read",
        "write",
        "open",
        "close",
        "load",
        "loads",
        "dump",
        "dumps",
        "parse",
        "match",
        "search",
        "findall",
        "sub",
        "compile",
        "execute",
        "executemany",
        "fetchone",
        "fetchall",
        "fetchmany",
        "fetchval",
        "fetchrow",
        "fetch",
        "commit",
        "rollback",
        "connect",
        "acquire",
        "transaction",
        "cursor",
        "info",
        "debug",
        "warning",
        "warn",
        "error",
        "exception",
        "critical",
        "log",
        "sleep",
        "now",
        "wait",
        "cancel",
        "submit",
        "result",
        "shutdown",
        "model_validate",
        "model_dump",
        "model_copy",
        "field",
        "json",
        "text",
        "data",
        "value",
        "query",
        "conn",
        "pool",
        "row",
        "rows",
        "client",
        "server",
        "request",
        "response",
        "status",
        "headers",
        "body",
        "payload",
        "message",
        "content",
        "config",
        "settings",
        "logger",
        "helper",
        "check",
        "validate",
        "create",
        "build",
        "make",
        "handle",
        "process",
        "reset",
        "send",
        "recv",
        "init",
        "setup",
        "start",
        "stop",
        "exists",
    }
)


class CodeChunk(BaseModel):
    repo: str = ""
    sha: str = ""
    path: str
    symbol_name: str = ""
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content: str


class RetrievalResult(BaseModel):
    status: Literal["found", "empty", "unavailable"]
    chunks: list[CodeChunk] = Field(default_factory=list)
    reason: str = ""


class CodeChunkStore(Protocol):
    def has_indexed(self, repo: str, sha: str) -> bool: ...

    def store(self, repo: str, sha: str, chunks: list[CodeChunk]) -> int: ...

    def search(self, repo: str, sha: str, terms: list[str], *, limit: int = MAX_CONTEXT_CHUNKS) -> list[CodeChunk]: ...


class PostgresCodeChunkStore:
    """Sync facade over app.db full-text code_chunks helpers."""

    def _run(self, coro: Any) -> Any:
        async def _execute() -> Any:
            try:
                return await coro
            finally:
                await db.close_pool()

        return asyncio.run(_execute())

    def has_indexed(self, repo: str, sha: str) -> bool:
        return bool(self._run(db.has_indexed_chunks(repo, sha)))

    def store(self, repo: str, sha: str, chunks: list[CodeChunk]) -> int:
        payload = [chunk.model_dump() for chunk in chunks]
        return int(self._run(db.store_code_chunks(repo, sha, payload)))

    def search(
        self,
        repo: str,
        sha: str,
        terms: list[str],
        *,
        limit: int = MAX_CONTEXT_CHUNKS,
    ) -> list[CodeChunk]:
        rows = self._run(db.search_code_chunks(repo, sha, terms, limit=limit))
        return [CodeChunk.model_validate(row) for row in rows]


def chunk_python_file(
    path: str,
    source: str,
    *,
    repo: str = "",
    sha: str = "",
) -> list[CodeChunk]:
    """Split a Python file into chunks by top-level function or class."""
    lines = source.splitlines()
    if not lines:
        return []

    chunks: list[CodeChunk] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        tree = None

    if tree is not None:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                decorator_lines = [d.lineno for d in node.decorator_list]
                start_line = min(decorator_lines, default=node.lineno)
                end_line = node.end_lineno or node.lineno
                content = "\n".join(lines[start_line - 1 : end_line])
                chunks.append(
                    CodeChunk(
                        repo=repo,
                        sha=sha,
                        path=path,
                        symbol_name=node.name,
                        start_line=start_line,
                        end_line=end_line,
                        content=content,
                    )
                )

    if not chunks:
        chunks.append(
            CodeChunk(
                repo=repo,
                sha=sha,
                path=path,
                symbol_name="",
                start_line=1,
                end_line=len(lines),
                content="\n".join(lines),
            )
        )
    return chunks


def _strip_strings_and_comments(line: str) -> str:
    return _STRING_OR_COMMENT_PATTERN.sub(" ", line)


def _is_meaningful_symbol(name: str) -> bool:
    if len(name) < 3 or (name.startswith("__") and name.endswith("__")):
        return False
    if keyword.iskeyword(name):
        return False
    lower = name.lower()
    if lower in _COMMON_WORDS or lower in _BUILTIN_NAMES or lower in _STDLIB_MODULES:
        return False
    return True


def _extract_symbols_from_line(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return []

    code = _strip_strings_and_comments(line)
    symbols: list[str] = []

    def_match = _DEF_PATTERN.match(code)
    if def_match:
        symbols.append(def_match.group(1))
        return symbols

    from_match = _FROM_IMPORT_PATTERN.match(code)
    if from_match:
        module_root = from_match.group(1).split(".")[0].lower()
        if module_root in _STDLIB_MODULES:
            return []
        raw_items = from_match.group(2).strip().strip("()")
        for item in raw_items.split(","):
            imported = item.strip().split()[0] if item.strip() else ""
            if imported and imported != "*":
                symbols.append(imported)
        return symbols

    import_match = _IMPORT_PATTERN.match(code)
    if import_match:
        for item in import_match.group(1).split(","):
            mod = item.strip().split()[0] if item.strip() else ""
            if mod and mod.split(".")[0].lower() not in _STDLIB_MODULES:
                symbols.append(mod.split(".")[-1])
        return symbols

    for match in _CALL_PATTERN.finditer(code):
        symbols.append(match.group(1))
    return symbols


def extract_query_terms(diff: str, *, max_terms: int = MAX_QUERY_TERMS) -> list[str]:
    """Extract meaningful defined, called, or imported symbol names from a unified diff."""
    changed_lines: list[str] = []
    for line in diff.splitlines():
        if line.startswith(("diff --git", "--- ", "+++ ", "@@")):
            continue
        if line.startswith(("+", "-")):
            changed_lines.append(line[1:])

    seen: set[str] = set()
    terms: list[str] = []
    for line in changed_lines:
        for symbol in _extract_symbols_from_line(line):
            lower = symbol.lower()
            if lower in seen or not _is_meaningful_symbol(symbol):
                continue
            seen.add(lower)
            terms.append(symbol)
            if len(terms) >= max_terms:
                return terms
    return terms


def apply_chunk_limits(
    chunks: Sequence[CodeChunk],
    *,
    max_chunks: int = MAX_CONTEXT_CHUNKS,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> list[CodeChunk]:
    """Keep at most max_chunks within max_chars total content length."""
    selected: list[CodeChunk] = []
    total_chars = 0
    for chunk in chunks:
        if len(selected) >= max_chunks:
            break
        remaining = max_chars - total_chars
        if remaining <= 0:
            break
        header = f"# {chunk.path}:{chunk.start_line}-{chunk.end_line}\n"
        body_budget = remaining - len(header)
        if body_budget <= 0:
            break
        if len(chunk.content) > body_budget:
            clipped = chunk.model_copy(update={"content": chunk.content[:body_budget]})
            selected.append(clipped)
            total_chars += len(header) + len(clipped.content)
            break
        selected.append(chunk)
        total_chars += len(header) + len(chunk.content)
    return selected


def retrieve_related_context(
    repo: str,
    pr_number: int,
    diff: str,
    *,
    github_client: GitHubClient | None = None,
    store: CodeChunkStore | None = None,
    base_sha: str | None = None,
    max_chunks: int = MAX_CONTEXT_CHUNKS,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> RetrievalResult:
    """Index base-SHA Python files if needed and retrieve matching code chunks."""
    terms = extract_query_terms(diff)
    if not terms:
        return RetrievalResult(status="empty")

    gh = github_client if github_client is not None else GitHubClient()
    chunk_store: CodeChunkStore = store if store is not None else PostgresCodeChunkStore()
    try:
        resolved_sha = base_sha.strip() if base_sha else gh.fetch_pr_base_sha(repo, pr_number)
        if not chunk_store.has_indexed(repo, resolved_sha):
            py_files = gh.list_python_files(repo, resolved_sha)
            all_chunks: list[CodeChunk] = []
            for path in py_files:
                source = gh.fetch_file_content(repo, path, resolved_sha)
                all_chunks.extend(chunk_python_file(path, source, repo=repo, sha=resolved_sha))
            chunk_store.store(repo, resolved_sha, all_chunks)

        raw_chunks = chunk_store.search(repo, resolved_sha, terms, limit=max_chunks)
        limited = apply_chunk_limits(raw_chunks, max_chunks=max_chunks, max_chars=max_chars)
    except Exception as exc:
        return RetrievalResult(status="unavailable", reason=str(exc) or type(exc).__name__)

    if not limited:
        return RetrievalResult(status="empty")
    return RetrievalResult(status="found", chunks=limited)
