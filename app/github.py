from __future__ import annotations

import base64
import logging
import re
from urllib.parse import quote, urlparse

import httpx
from pydantic import BaseModel, Field

from app.config import settings

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
DEFAULT_HTTP_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_DIFF_CHARS = 50_000
_REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_NEXT_LINK_PATTERN = re.compile(r'<([^>]+)>;\s*rel="next"')


class GitHubError(RuntimeError):
    """Base error for read-only GitHub API failures."""


class GitHubAuthError(GitHubError):
    """Raised on HTTP 401 authentication failure."""


class GitHubForbiddenError(GitHubError):
    """Raised on non-rate-limit HTTP 403 responses."""


class GitHubNotFoundError(GitHubError):
    """Raised on HTTP 404 responses."""


class GitHubRateLimitError(GitHubError):
    """Raised when GitHub primary or secondary rate limits are hit."""


class GitHubTimeoutError(GitHubError):
    """Raised when a GitHub API request times out."""


class PullRequestDiff(BaseModel):
    repo: str
    pr_number: int
    changed_files: list[str] = Field(default_factory=list)
    diff: str = ""
    skipped_files: list[str] = Field(default_factory=list)
    truncated: bool = False
    truncated_files: list[str] = Field(default_factory=list)


def _validate_repo(repo: str) -> str:
    cleaned_repo = repo.strip()
    if not _REPO_PATTERN.match(cleaned_repo) or ".." in cleaned_repo.split("/"):
        raise ValueError("repo must be in 'owner/repo' format")
    return cleaned_repo


def _validate_sha(sha: str) -> str:
    cleaned_sha = sha.strip()
    if not cleaned_sha or not _SHA_PATTERN.match(cleaned_sha) or ".." in cleaned_sha:
        raise ValueError("sha must be a valid Git ref or SHA")
    return cleaned_sha


def _validate_file_path(path: str) -> str:
    cleaned = path.replace("\\", "/").strip().lstrip("/")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(part == ".." for part in parts):
        raise ValueError("Invalid repository file path")
    return "/".join(parts)


def validate_repo_and_number(repo: str, pr_number: int) -> tuple[str, int]:
    cleaned_repo = _validate_repo(repo)
    if isinstance(pr_number, bool) or not isinstance(pr_number, int) or pr_number < 1:
        raise ValueError("PR number must be a positive integer")
    return cleaned_repo, pr_number


def _extract_next_url(link_header: str | None) -> str | None:
    if not link_header:
        return None
    match = _NEXT_LINK_PATTERN.search(link_header)
    if not match:
        return None
    next_url = match.group(1)
    parsed = urlparse(next_url)
    expected = urlparse(GITHUB_API_BASE)
    if parsed.scheme != expected.scheme or parsed.netloc != expected.netloc:
        raise GitHubError("Refusing to follow GitHub pagination link to a different origin")
    return next_url


def _format_patch_block(filename: str, patch: str) -> str:
    body = patch if patch.endswith("\n") else f"{patch}\n"
    return (
        f"diff --git a/{filename} b/{filename}\n"
        f"--- a/{filename}\n"
        f"+++ b/{filename}\n"
        f"{body}"
    )


def _is_rate_limit_response(response: httpx.Response) -> bool:
    if response.status_code == 429:
        return True
    if response.status_code != 403:
        return False
    if response.headers.get("X-RateLimit-Remaining") == "0":
        return True
    try:
        message = str(response.json().get("message", "")).lower()
    except (ValueError, AttributeError):
        return False
    return "rate limit" in message


def _raise_for_status(response: httpx.Response, repo: str, pr_number: int) -> None:
    status = response.status_code
    if status < 400:
        return

    logger.warning(
        "GitHub API error %d for %s#%d",
        status,
        repo,
        pr_number,
    )
    if _is_rate_limit_response(response):
        retry_after = response.headers.get("Retry-After")
        reset = response.headers.get("X-RateLimit-Reset")
        hint = ""
        if retry_after:
            hint = f" (retry after {retry_after}s)"
        elif reset:
            hint = f" (resets at epoch {reset})"
        raise GitHubRateLimitError(
            f"GitHub API rate limit exceeded (HTTP {status}){hint}"
        )
    if status == 401:
        raise GitHubAuthError("GitHub authentication failed (HTTP 401): check GITHUB_TOKEN")
    if status == 403:
        raise GitHubForbiddenError(
            f"GitHub access forbidden (HTTP 403) for {repo}#{pr_number}: check token permissions"
        )
    if status == 404:
        raise GitHubNotFoundError(f"GitHub PR not found (HTTP 404): {repo}#{pr_number}")
    raise GitHubError(f"GitHub API request failed with HTTP {status} for {repo}#{pr_number}")


class GitHubClient:
    """Read-only GitHub REST API client using httpx."""

    def __init__(
        self,
        token: str | None = None,
        *,
        timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        max_diff_chars: int = DEFAULT_MAX_DIFF_CHARS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._token = token
        self._timeout_seconds = timeout_seconds
        self._max_diff_chars = max_diff_chars
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        token = (settings.github_token if self._token is None else self._token).strip()
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def fetch_pr_diff(self, repo: str, pr_number: int) -> PullRequestDiff:
        clean_repo, clean_number = validate_repo_and_number(repo, pr_number)
        url: str | None = f"{GITHUB_API_BASE}/repos/{clean_repo}/pulls/{clean_number}/files?per_page=100"
        headers = self._headers()

        raw_files: list[dict[str, object]] = []
        page = 0
        with httpx.Client(timeout=self._timeout_seconds, transport=self._transport) as client:
            while url is not None:
                page += 1
                try:
                    response = client.get(url, headers=headers)
                except httpx.TimeoutException as exc:
                    logger.warning(
                        "GitHub API timeout for %s#%d (page=%d)",
                        clean_repo,
                        clean_number,
                        page,
                    )
                    raise GitHubTimeoutError(
                        f"GitHub API request timed out for {clean_repo}#{clean_number}"
                    ) from exc
                except httpx.RequestError as exc:
                    logger.warning(
                        "GitHub API request error for %s#%d (page=%d, error=%s)",
                        clean_repo,
                        clean_number,
                        page,
                        type(exc).__name__,
                    )
                    raise GitHubError(
                        f"GitHub API request failed ({type(exc).__name__}) for {clean_repo}#{clean_number}"
                    ) from exc

                _raise_for_status(response, clean_repo, clean_number)

                try:
                    payload = response.json()
                except ValueError as exc:
                    raise GitHubError("GitHub API returned invalid JSON") from exc

                if not isinstance(payload, list):
                    raise GitHubError("GitHub API returned unexpected files payload")

                for entry in payload:
                    if not isinstance(entry, dict) or not isinstance(entry.get("filename"), str):
                        raise GitHubError("GitHub API returned malformed file entry")
                    raw_files.append(entry)

                url = _extract_next_url(response.headers.get("Link"))

        changed_files: list[str] = []
        skipped_files: list[str] = []
        truncated_files: list[str] = []
        diff_parts: list[str] = []
        total_chars = 0
        truncated = False

        for entry in raw_files:
            filename = str(entry["filename"])
            patch = entry.get("patch")
            if not isinstance(patch, str) or not patch:
                skipped_files.append(filename)
                continue

            block = _format_patch_block(filename, patch)
            if truncated:
                truncated_files.append(filename)
                continue

            remaining = self._max_diff_chars - total_chars
            if len(block) > remaining:
                truncated = True
                truncated_files.append(filename)
                if remaining > 0:
                    diff_parts.append(block[:remaining])
                    changed_files.append(filename)
                    total_chars += remaining
                continue

            diff_parts.append(block)
            changed_files.append(filename)
            total_chars += len(block)

        return PullRequestDiff(
            repo=clean_repo,
            pr_number=clean_number,
            changed_files=changed_files,
            diff="".join(diff_parts),
            skipped_files=skipped_files,
            truncated=truncated,
            truncated_files=truncated_files,
        )

    def _get_json(self, url: str, repo: str, pr_number: int = 0) -> object:
        headers = self._headers()
        with httpx.Client(timeout=self._timeout_seconds, transport=self._transport) as client:
            try:
                response = client.get(url, headers=headers)
            except httpx.TimeoutException as exc:
                logger.warning("GitHub API timeout for %s", repo)
                raise GitHubTimeoutError(f"GitHub API request timed out for {repo}") from exc
            except httpx.RequestError as exc:
                logger.warning(
                    "GitHub API request error for %s (error=%s)",
                    repo,
                    type(exc).__name__,
                )
                raise GitHubError(
                    f"GitHub API request failed ({type(exc).__name__}) for {repo}"
                ) from exc

            _raise_for_status(response, repo, pr_number)
            try:
                return response.json()
            except ValueError as exc:
                raise GitHubError("GitHub API returned invalid JSON") from exc

    def fetch_pr_shas(self, repo: str, pr_number: int) -> tuple[str, str]:
        clean_repo, clean_number = validate_repo_and_number(repo, pr_number)
        url = f"{GITHUB_API_BASE}/repos/{clean_repo}/pulls/{clean_number}"
        payload = self._get_json(url, clean_repo, clean_number)
        if not isinstance(payload, dict):
            raise GitHubError("GitHub API returned unexpected pull request payload")
        base = payload.get("base")
        head = payload.get("head")
        base_sha = base.get("sha") if isinstance(base, dict) else None
        head_sha = head.get("sha") if isinstance(head, dict) else None
        if not isinstance(base_sha, str) or not base_sha.strip():
            raise GitHubError("GitHub PR payload is missing base.sha")
        if not isinstance(head_sha, str) or not head_sha.strip():
            raise GitHubError("GitHub PR payload is missing head.sha")
        return base_sha.strip(), head_sha.strip()

    def fetch_pr_base_sha(self, repo: str, pr_number: int) -> str:
        clean_repo, clean_number = validate_repo_and_number(repo, pr_number)
        url = f"{GITHUB_API_BASE}/repos/{clean_repo}/pulls/{clean_number}"
        payload = self._get_json(url, clean_repo, clean_number)
        if not isinstance(payload, dict):
            raise GitHubError("GitHub API returned unexpected pull request payload")
        base = payload.get("base")
        sha = base.get("sha") if isinstance(base, dict) else None
        if not isinstance(sha, str) or not sha.strip():
            raise GitHubError("GitHub PR payload is missing base.sha")
        return sha.strip()

    def list_python_files(self, repo: str, sha: str) -> list[str]:
        clean_repo = _validate_repo(repo)
        clean_sha = _validate_sha(sha)
        url = f"{GITHUB_API_BASE}/repos/{clean_repo}/git/trees/{quote(clean_sha, safe='')}?recursive=1"
        payload = self._get_json(url, clean_repo)
        if not isinstance(payload, dict) or not isinstance(payload.get("tree"), list):
            raise GitHubError("GitHub API returned unexpected git tree payload")
        paths: list[str] = []
        for entry in payload["tree"]:
            if not isinstance(entry, dict):
                continue
            if entry.get("type") != "blob":
                continue
            path = entry.get("path")
            if isinstance(path, str) and path.endswith(".py"):
                paths.append(path)
        return sorted(paths)

    def fetch_file_content(self, repo: str, path: str, sha: str) -> str:
        clean_repo = _validate_repo(repo)
        clean_path = _validate_file_path(path)
        clean_sha = _validate_sha(sha)
        encoded_path = quote(clean_path, safe="/")
        url = f"{GITHUB_API_BASE}/repos/{clean_repo}/contents/{encoded_path}?ref={quote(clean_sha, safe='')}"
        payload = self._get_json(url, clean_repo)
        if not isinstance(payload, dict):
            raise GitHubError(f"GitHub API returned unexpected content payload for {clean_path}")
        encoding = payload.get("encoding")
        content = payload.get("content")
        if encoding != "base64" or not isinstance(content, str):
            raise GitHubError(f"GitHub file content unavailable for {clean_path}")
        try:
            raw = base64.b64decode(content)
        except ValueError as exc:
            raise GitHubError(f"Invalid base64 content for {clean_path}") from exc
        return raw.decode("utf-8", errors="replace")
